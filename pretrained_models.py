"""
Pretrained audio model backends.

Each backend exposes:
  - reconstruct(wav)          → wav
  - encode(wav)               → latent tensor
  - decode(latent)            → wav
  - generate(n_patches)       → wav
  - interpolate(wav1, wav2)   → list[wav]

Install dependencies:
  EnCodec  : pip install encodec
  AudioLDM : pip install diffusers transformers accelerate
"""

import io, math, os, struct, tempfile, wave
import torch
import torch.nn.functional as F
import numpy as np

DEVICE = (
    torch.device("mps")  if torch.backends.mps.is_available() else
    torch.device("cuda") if torch.cuda.is_available() else
    torch.device("cpu")
)


# ── Latent-space helpers ──────────────────────────────────────────────────── #

def slerp(z1: torch.Tensor, z2: torch.Tensor, alpha: float) -> torch.Tensor:
    """Spherical linear interpolation between two latent tensors (any shape)."""
    shape = z1.shape
    z1_f = z1.flatten().float()
    z2_f = z2.flatten().float()
    z1_n = z1_f / (z1_f.norm() + 1e-8)
    z2_n = z2_f / (z2_f.norm() + 1e-8)
    dot  = (z1_n * z2_n).sum().clamp(-1, 1)
    omega     = torch.acos(dot)
    sin_omega = torch.sin(omega)
    if sin_omega.abs() < 1e-6:
        return ((1 - alpha) * z1_f + alpha * z2_f).reshape(shape)
    return (torch.sin((1 - alpha) * omega) / sin_omega * z1_f +
            torch.sin(      alpha  * omega) / sin_omega * z2_f).reshape(shape)


# ── Audio I/O helpers ─────────────────────────────────────────────────────── #

def wav_bytes_to_tensor(audio_bytes: bytes, target_sr: int | None = None):
    """WAV bytes → (tensor (T,) float32, sample_rate).  Resamples if needed."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(audio_bytes)
        tmp = f.name
    try:
        with wave.open(tmp, "rb") as wf:
            sr   = wf.getframerate()
            n_ch = wf.getnchannels()
            sw   = wf.getsampwidth()
            raw  = wf.readframes(wf.getnframes())
    finally:
        os.unlink(tmp)

    n   = len(raw) // (sw * n_ch)
    fmt = {1: "b", 2: "h", 4: "i"}[sw]
    smp = list(struct.unpack(f"<{n * n_ch}{fmt}", raw))
    if n_ch > 1:
        smp = [sum(smp[i::n_ch]) / n_ch for i in range(n)]
    max_v = 2 ** (8 * sw - 1)
    wav = torch.tensor([s / max_v for s in smp], dtype=torch.float32)

    if target_sr and sr != target_sr:
        wav = _resample(wav, sr, target_sr)
        sr = target_sr
    return wav, sr


def _resample(wav: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    """High-quality resampling using torchaudio if available, sinc otherwise."""
    if orig_sr == target_sr:
        return wav
    try:
        import torchaudio.functional as TAF
        return TAF.resample(wav, orig_sr, target_sr)
    except Exception:
        # Fallback: linear interpolation (3D tensor, mode="linear")
        ratio   = target_sr / orig_sr
        new_len = int(len(wav) * ratio)
        return F.interpolate(wav.view(1, 1, -1), size=new_len,
                             mode="linear", align_corners=False).view(-1)


def tensor_to_wav_bytes(wav: torch.Tensor, sr: int) -> bytes:
    """wav tensor (T,) float32 → raw WAV bytes."""
    pcm = (wav.cpu().float().clamp(-1, 1).numpy() * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    buf.seek(0)
    return buf.read()


def _mel_filterbank(n_fft: int, n_mels: int, sr: int,
                    f_min: float = 0.0, f_max: float | None = None) -> torch.Tensor:
    """Build a mel filterbank matrix (n_mels, n_fft//2+1)."""
    if f_max is None:
        f_max = sr / 2.0

    def hz2mel(f): return 2595.0 * math.log10(1.0 + f / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mel_lo, mel_hi = hz2mel(f_min), hz2mel(f_max)
    mel_pts = [mel_lo + i * (mel_hi - mel_lo) / (n_mels + 1)
               for i in range(n_mels + 2)]
    hz_pts  = [mel2hz(m) for m in mel_pts]
    bins    = [int(math.floor((n_fft + 1) * h / sr)) for h in hz_pts]

    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for m in range(1, n_mels + 1):
        lo, mid, hi = bins[m - 1], bins[m], bins[m + 1]
        for k in range(lo, mid):
            if mid != lo: fb[m - 1, k] = (k - lo) / (mid - lo)
        for k in range(mid, hi):
            if hi != mid: fb[m - 1, k] = (hi - k) / (hi - mid)
    return fb


def compute_display_mel(wav: torch.Tensor, sr: int,
                        n_fft: int = 1024, hop: int = 256,
                        n_mels: int = 80) -> np.ndarray:
    """Normalised log-mel for display. Returns (n_mels, T) float array."""
    window = torch.hann_window(n_fft)
    stft = torch.stft(wav, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                      window=window, return_complex=True)
    power = stft.abs() ** 2
    fb    = _mel_filterbank(n_fft, n_mels, sr)
    mel   = torch.matmul(fb, power).clamp(min=1e-9).log().numpy()
    mn, mx = mel.min(), mel.max()
    return (mel - mn) / (mx - mn + 1e-8)


# ── EnCodec (Meta via HuggingFace Transformers) ───────────────────────────── #

class EnCodecBackend:
    """
    Meta's EnCodec neural audio codec via HuggingFace Transformers.
    (Already installed — no extra pip install needed.)

    Uses the full VQ codec roundtrip for reconstruction (best quality).
    Uses continuous encoder embeddings (before quantisation) for
    interpolation; generation samples random embeddings for exploration.
    """
    name        = "encodec"
    label       = "EnCodec (Meta)"
    description = "Neural audio codec — best reconstruction quality, 24 kHz"
    sample_rate = 24000
    _MODEL_ID   = "facebook/encodec_24khz"
    _FRAME_RATE = 75     # frames/s in the encoder output (24000/320)
    _D          = 128    # encoder output channels

    def __init__(self):
        from transformers import EncodecModel, AutoProcessor
        self._model     = EncodecModel.from_pretrained(self._MODEL_ID).eval().to(DEVICE)
        self._processor = AutoProcessor.from_pretrained(self._MODEL_ID)

    def _process(self, wav: torch.Tensor):
        """Prepare a waveform for the HF EnCodec model."""
        inputs = self._processor(
            raw_audio=wav.numpy(),
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        )
        return {k: v.to(DEVICE) for k, v in inputs.items()}

    def _encoder_features(self, wav: torch.Tensor) -> torch.Tensor:
        """Raw continuous encoder output (1, D, T') — before VQ."""
        inp = self._process(wav)
        with torch.no_grad():
            emb = self._model.encoder(inp["input_values"])
        return emb  # (1, D, T')

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (T,) → continuous encoder features (D, T')."""
        return self._encoder_features(wav).squeeze(0).cpu()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Continuous features (D, T') → wav (T,)."""
        z_in = z.unsqueeze(0).to(DEVICE) if z.dim() == 2 else z.to(DEVICE)
        with torch.no_grad():
            wav = self._model.decoder(z_in)
        return wav.squeeze().cpu()

    def reconstruct(self, wav: torch.Tensor) -> torch.Tensor:
        """Full VQ codec roundtrip — highest quality."""
        inp = self._process(wav)
        with torch.no_grad():
            out = self._model(**inp)
        # output.audio_values: (batch, channels, T)
        return out.audio_values.squeeze().cpu()

    def generate(self, n_patches: int = 4) -> torch.Tensor:
        """Decode random continuous features (exploratory — not a VAE prior)."""
        n_frames = n_patches * self._FRAME_RATE * 2   # 2 s per patch
        z = torch.randn(self._D, n_frames)
        return self.decode(z)

    def interpolate(self, wav1: torch.Tensor, wav2: torch.Tensor,
                    steps: int = 8) -> list:
        """Linear interpolation in continuous encoder space."""
        z1 = self.encode(wav1)
        z2 = self.encode(wav2)
        T  = min(z1.shape[1], z2.shape[1])
        z1, z2 = z1[:, :T], z2[:, :T]
        chunks = []
        for i in range(steps):
            a = i / max(steps - 1, 1)
            chunks.append(self.decode((1 - a) * z1 + a * z2))
        return chunks


# ── AudioLDM VAE (HuggingFace / diffusers) ───────────────────────────────── #

class AudioLDMVAEBackend:
    """
    Pretrained AutoencoderKL VAE + HiFi-GAN vocoder from AudioLDM.
    pip install diffusers transformers accelerate
    Downloads ~2.7 GB on first use (cvssp/audioldm-s-full).

    This is a true continuous VAE: latent space is regularised so random
    samples decode into plausible audio (generation works properly).
    """
    name        = "audioldm_vae"
    label       = "AudioLDM VAE"
    description = "Pretrained continuous VAE — true generation & interpolation in latent space"
    sample_rate = 16000
    N_FFT  = 1024
    HOP    = 160
    N_MELS = 64
    F_MAX  = 8000
    TOP_DB = 80.0

    # Try model IDs in order until one loads
    _MODEL_IDS = [
        "cvssp/audioldm-s-full-v2",
        "cvssp/audioldm-s-full",
        "cvssp/audioldm-l-full",
    ]

    def __init__(self):
        from diffusers import AudioLDMPipeline
        last_err = None
        for model_id in self._MODEL_IDS:
            try:
                pipe = AudioLDMPipeline.from_pretrained(
                    model_id, torch_dtype=torch.float32)
                self.vae     = pipe.vae.eval().to(DEVICE)
                self.vocoder = pipe.vocoder.eval().to(DEVICE)
                del pipe
                return
            except Exception as e:
                last_err = e
        raise RuntimeError(
            f"Could not load any AudioLDM model. Last error: {last_err}\n"
            "Make sure you have an internet connection on first use."
        )
        # Cache latent shape (computed on first generate call)
        self._z_shape: tuple | None = None

    # ── mel helpers ──────────────────────────────────────────────────────── #

    def _wav_to_mel(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (T,) → mel (1,1,64,T') normalised to [-1, 1]."""
        window = torch.hann_window(self.N_FFT)
        stft = torch.stft(wav, n_fft=self.N_FFT, hop_length=self.HOP,
                          win_length=self.N_FFT, window=window, return_complex=True)
        fb  = _mel_filterbank(self.N_FFT, self.N_MELS, self.sample_rate,
                              f_max=self.F_MAX)
        mel = torch.matmul(fb, stft.abs() ** 2).clamp(min=1e-5)
        mel_db = 10.0 * torch.log10(mel).clamp(min=-self.TOP_DB)
        mel_n  = (mel_db + self.TOP_DB) / self.TOP_DB * 2 - 1   # [-1, 1]
        return mel_n.unsqueeze(0).unsqueeze(0).to(DEVICE)         # (1,1,64,T')

    def _mel_to_wav(self, mel_n: torch.Tensor) -> torch.Tensor:
        """Any shape ending in (n_mels, T) in [-1,1] → wav (T,)."""
        # Strip all leading batch/channel dims → exactly (n_mels, T)
        while mel_n.dim() > 2:
            mel_n = mel_n.squeeze(0)
        mel_db = (mel_n + 1) / 2 * self.TOP_DB - self.TOP_DB
        # SpeechT5HifiGan (transformers 5.x) expects (batch, time, n_mels)
        with torch.no_grad():
            wav = self.vocoder(mel_db.T.unsqueeze(0).to(DEVICE))
        return wav.squeeze().cpu()

    # ── backend interface ─────────────────────────────────────────────────── #

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (T,) → latent (C, H, W)."""
        mel = self._wav_to_mel(wav)
        with torch.no_grad():
            z = self.vae.encode(mel).latent_dist.mean
        return z.squeeze(0).cpu()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """latent (C, H, W) or (1, C, H, W) → wav (T,)."""
        z_in = (z.unsqueeze(0) if z.dim() == 3 else z).to(DEVICE)
        with torch.no_grad():
            mel_out = self.vae.decode(z_in).sample
        return self._mel_to_wav(mel_out)

    def reconstruct(self, wav: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(wav))

    def generate(self, n_patches: int = 4) -> torch.Tensor:
        """Sample from the VAE prior and decode."""
        if self._z_shape is None:
            dummy = torch.zeros(self.sample_rate * 2)
            self._z_shape = self.encode(dummy).shape   # (C, H, W)
        chunks = []
        for _ in range(n_patches):
            z = torch.randn(1, *self._z_shape).to(DEVICE)
            with torch.no_grad():
                mel_out = self.vae.decode(z).sample
            chunks.append(self._mel_to_wav(mel_out.squeeze(0)))
        return torch.cat(chunks)

    def interpolate(self, wav1: torch.Tensor, wav2: torch.Tensor,
                    steps: int = 8) -> list:
        """Spherical interpolation in VAE latent space."""
        mel1 = self._wav_to_mel(wav1)
        mel2 = self._wav_to_mel(wav2)
        T    = min(mel1.shape[-1], mel2.shape[-1])
        mel1, mel2 = mel1[..., :T], mel2[..., :T]
        with torch.no_grad():
            z1 = self.vae.encode(mel1).latent_dist.mean.cpu()
            z2 = self.vae.encode(mel2).latent_dist.mean.cpu()
        chunks = []
        for i in range(steps):
            a  = i / max(steps - 1, 1)
            z  = slerp(z1, z2, a).to(DEVICE)
            with torch.no_grad():
                mel_out = self.vae.decode(z).sample
            chunks.append(self._mel_to_wav(mel_out.squeeze(0)))
        return chunks


# ── RAVE (Caillon & Esling 2021) ──────────────────────────────────────────── #

class RAVEBackend:
    """
    RAVE: Realtime Audio Variational autoEncoder.
    Downloads a pretrained TorchScript model (~50 MB) from HuggingFace on first use.

    True VAE on raw waveforms — fast, proper generation & interpolation.
    Place your own model at  rave_models/speech.ts  to skip the download.
    """
    name        = "rave"
    label       = "RAVE"
    description = "Realtime Audio VAE — fast waveform VAE, true generation & interpolation (~50 MB)"

    _LOCAL_PATH = os.path.join(os.path.dirname(__file__), "rave_models", "speech.ts")

    # HuggingFace candidates tried in order
    _HF_CANDIDATES = [
        ("Intelligent-Instruments-Lab/rave-models", "voice_vctk_b2048_r44100_z22.ts"),
        ("Intelligent-Instruments-Lab/rave-models", "voice_hifitts_b2048_r48000_z16.ts"),
    ]

    def __init__(self):
        path = self._get_model_path()
        self._m = torch.jit.load(path, map_location="cpu").eval().to(DEVICE)
        try:
            self.sample_rate = int(self._m.sr)
        except Exception:
            self.sample_rate = 44100
        self._z_shape: tuple | None = None

    def _get_model_path(self) -> str:
        if os.path.exists(self._LOCAL_PATH):
            return self._LOCAL_PATH
        from huggingface_hub import hf_hub_download
        last_err = None
        for repo_id, filename in self._HF_CANDIDATES:
            try:
                return hf_hub_download(repo_id=repo_id, filename=filename)
            except Exception as e:
                last_err = e
        raise RuntimeError(
            f"Could not download RAVE model (last error: {last_err}).\n"
            "Download a .ts model from https://github.com/acids-icmc/RAVE/releases\n"
            f"and save it as:  {self._LOCAL_PATH}"
        )

    def _b(self, wav: torch.Tensor) -> torch.Tensor:
        return wav.unsqueeze(0).unsqueeze(0).to(DEVICE)   # (1, 1, T)

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (T,) → latent (latent_size, T')."""
        with torch.no_grad():
            z = self._m.encode(self._b(wav))
        return z.squeeze(0).cpu()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """latent (latent_size, T') → wav (T,)."""
        z_in = z.unsqueeze(0).to(DEVICE) if z.dim() == 2 else z.to(DEVICE)
        with torch.no_grad():
            out = self._m.decode(z_in)
        return out.squeeze().cpu()

    def reconstruct(self, wav: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = self._m(self._b(wav))
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.squeeze().cpu()

    def generate(self, n_patches: int = 4) -> torch.Tensor:
        if self._z_shape is None:
            dummy = torch.zeros(1, 1, self.sample_rate).to(DEVICE)
            with torch.no_grad():
                z = self._m.encode(dummy)
            self._z_shape = z.shape[1:]   # (latent_size, T')
        chunks = []
        for _ in range(n_patches):
            z = torch.randn(1, *self._z_shape).to(DEVICE)
            chunks.append(self.decode(z))
        return torch.cat(chunks)

    def interpolate(self, wav1: torch.Tensor, wav2: torch.Tensor,
                    steps: int = 8) -> list:
        z1 = self.encode(wav1)
        z2 = self.encode(wav2)
        T  = min(z1.shape[-1], z2.shape[-1])
        z1, z2 = z1[..., :T], z2[..., :T]
        chunks = []
        for i in range(steps):
            a = i / max(steps - 1, 1)
            chunks.append(self.decode((1 - a) * z1 + a * z2))
        return chunks


# ── Registry ─────────────────────────────────────────────────────────────── #

BACKENDS = {
    "encodec":      (EnCodecBackend,     {}),
    "audioldm_vae": (AudioLDMVAEBackend, {}),
    "rave":         (RAVEBackend,        {}),
}

_cache: dict = {}


def get_backend(name: str):
    """Lazy-load and cache a pretrained backend by name."""
    if name not in _cache:
        if name not in BACKENDS:
            raise ValueError(f"Unknown model: {name!r}")
        cls, kwargs = BACKENDS[name]
        _cache[name] = cls(**kwargs)
    return _cache[name]


def list_backends() -> list[dict]:
    return [
        {"name": "custom_vae",    "label": "Custom VAE",       "description": "Your trained model (mel patches)"},
        {"name": "encodec",       "label": "EnCodec (Meta)",   "description": "Neural codec — best reconstruction, 24 kHz"},
        {"name": "audioldm_vae",  "label": "AudioLDM VAE",     "description": "Pretrained continuous VAE — true generation & interpolation"},
        {"name": "rave",          "label": "RAVE",             "description": "Realtime Audio VAE — fast waveform VAE, true generation & interpolation (~50 MB)"},
    ]
