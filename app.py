"""
Flask web frontend for the Audio VAE.
Run with:  python app.py
Then open  http://localhost:5050  in your browser.
"""

import io
import base64
import os
import sys
import math
import struct
import wave
import tempfile

import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, request, jsonify, render_template

sys.path.insert(0, os.path.dirname(__file__))
from model import AudioVAE
from dataset import (load_wav, audio_to_melspec, normalize_melspec,
                     _build_mel_filterbank)
from infer import griffin_lim, melspec_to_audio, slerp
from pretrained_models import (
    get_backend, list_backends,
    wav_bytes_to_tensor, tensor_to_wav_bytes, compute_display_mel,
)

app = Flask(__name__)

CHECKPOINT = os.path.join(os.path.dirname(__file__), "checkpoints", "best.pt")
DEVICE = (
    torch.device("mps")  if torch.backends.mps.is_available() else
    torch.device("cuda") if torch.cuda.is_available() else
    torch.device("cpu")
)

_model_cache = {}


def get_model():
    if "model" not in _model_cache:
        ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
        cfg  = ckpt["config"]
        model = AudioVAE(
            latent_dim    = cfg["latent_dim"],
            base_channels = cfg["base_channels"],
            n_mels        = cfg["n_mels"],
            mel_frames    = cfg["mel_frames"],
        ).to(DEVICE)
        model.load_state_dict(ckpt["model"])
        model.eval()
        _model_cache["model"] = model
        _model_cache["cfg"]   = cfg
    return _model_cache["model"], _model_cache["cfg"]


# ------------------------------------------------------------------ #
# Helpers                                                              #
# ------------------------------------------------------------------ #

def spec_to_png_b64(spec_2d: np.ndarray, title: str) -> str:
    """Render a 2-D spectrogram array as a base64 PNG string."""
    fig, ax = plt.subplots(figsize=(6, 3))
    img = ax.imshow(
        spec_2d,
        origin="lower",
        aspect="auto",
        cmap="magma",
        interpolation="nearest",
    )
    ax.set_title(title, fontsize=11, pad=6)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Mel bin")
    fig.colorbar(img, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def wav_tensor_to_b64(wav: torch.Tensor, sample_rate: int) -> str:
    """Convert a float32 waveform tensor to a base64 WAV string."""
    samples = wav.cpu().float().clamp(-1, 1).numpy()
    max_val = 32767
    pcm     = (samples * max_val).astype(np.int16)
    buf     = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def bytes_to_patches(audio_bytes: bytes, cfg: dict):
    """WAV bytes → list of normalised mel patches and sample rate."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(audio_bytes)
        tmp = f.name
    try:
        samples, sr = load_wav(tmp)
    finally:
        os.unlink(tmp)

    spec = audio_to_melspec(samples, sr,
                            n_fft=cfg["n_fft"],
                            hop_length=cfg["hop_length"],
                            n_mels=cfg["n_mels"])
    T = spec.shape[2]
    patches, raw_patches = [], []
    for start in range(0, T - cfg["mel_frames"] + 1, cfg["mel_frames"]):
        patch_raw  = spec[:, :, start:start + cfg["mel_frames"]]
        patch_norm = normalize_melspec(patch_raw)
        raw_patches.append(patch_raw)
        patches.append(patch_norm)
    return patches, raw_patches, sr


def reconstruct_patches(patches, model, cfg):
    """Run VAE on a list of patches; return reconstructed normalised patches."""
    recon_patches = []
    with torch.no_grad():
        for patch in patches:
            x = patch.unsqueeze(0).to(DEVICE)
            recon_logits, _, _ = model(x)
            recon_patches.append(torch.sigmoid(recon_logits).squeeze(0).cpu())
    return recon_patches


def patches_to_spectrogram_img(patches, title):
    """Concatenate patches along time axis and render as PNG b64."""
    cat = torch.cat([p.squeeze(0) for p in patches], dim=1).numpy()
    return spec_to_png_b64(cat, title)


def patches_to_wav_b64(patches, cfg, sr):
    wav_chunks = [
        melspec_to_audio(p, sample_rate=sr,
                         n_fft=cfg["n_fft"],
                         hop_length=cfg["hop_length"],
                         n_mels=cfg["n_mels"])
        for p in patches
    ]
    wav = torch.cat(wav_chunks)
    return wav_tensor_to_b64(wav, sr)


# ------------------------------------------------------------------ #
# Pretrained-model helpers                                             #
# ------------------------------------------------------------------ #

def pretrained_mel_b64(wav: torch.Tensor, sr: int, title: str) -> str:
    mel = compute_display_mel(wav, sr)
    return spec_to_png_b64(mel, title)


def _run_pretrained_reconstruct(model_type: str, audio_bytes: bytes) -> dict:
    backend = get_backend(model_type)
    wav, sr = wav_bytes_to_tensor(audio_bytes, target_sr=backend.sample_rate)
    recon   = backend.reconstruct(wav)
    return dict(
        input_spec  = pretrained_mel_b64(wav,   sr,                   "Input Mel-Spectrogram"),
        output_spec = pretrained_mel_b64(recon, backend.sample_rate,  "Reconstructed Mel-Spectrogram"),
        output_wav  = base64.b64encode(tensor_to_wav_bytes(recon, backend.sample_rate)).decode(),
        sample_rate = backend.sample_rate,
        n_patches   = 1,
    )


def _run_pretrained_generate(model_type: str, n_patches: int) -> dict:
    backend = get_backend(model_type)
    wav     = backend.generate(n_patches=n_patches)
    return dict(
        output_spec = pretrained_mel_b64(wav, backend.sample_rate, "Generated Mel-Spectrogram"),
        output_wav  = base64.b64encode(tensor_to_wav_bytes(wav, backend.sample_rate)).decode(),
        sample_rate = backend.sample_rate,
    )


def _run_pretrained_interpolate(model_type: str,
                                audio1: bytes, audio2: bytes,
                                steps: int) -> dict:
    backend = get_backend(model_type)
    wav1, _ = wav_bytes_to_tensor(audio1, target_sr=backend.sample_rate)
    wav2, _ = wav_bytes_to_tensor(audio2, target_sr=backend.sample_rate)
    chunks  = backend.interpolate(wav1, wav2, steps=steps)
    full    = torch.cat(chunks)
    return dict(
        output_spec = pretrained_mel_b64(full, backend.sample_rate,
                                         f"Interpolated ({steps} steps)"),
        output_wav  = base64.b64encode(tensor_to_wav_bytes(full, backend.sample_rate)).decode(),
        sample_rate = backend.sample_rate,
    )


# ------------------------------------------------------------------ #
# Routes                                                               #
# ------------------------------------------------------------------ #

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/models")
def api_models():
    return jsonify(list_backends())


@app.route("/api/reconstruct", methods=["POST"])
def api_reconstruct():
    if "audio" not in request.files:
        return jsonify(error="No audio file"), 400

    model_type  = request.form.get("model_type", "custom_vae")
    audio_bytes = request.files["audio"].read()

    if model_type != "custom_vae":
        try:
            return jsonify(_run_pretrained_reconstruct(model_type, audio_bytes))
        except ImportError as e:
            return jsonify(error=f"Missing package — {e}"), 400
        except Exception as e:
            return jsonify(error=str(e)), 500

    model, cfg = get_model()
    try:
        patches, raw_patches, sr = bytes_to_patches(audio_bytes, cfg)
    except Exception as e:
        return jsonify(error=f"Failed to load audio: {e}"), 400

    if not patches:
        return jsonify(error="Audio too short — need at least one patch."), 400

    recon_patches = reconstruct_patches(patches, model, cfg)

    input_cat = torch.cat([p.squeeze(0) for p in raw_patches], dim=1).numpy()
    recon_cat = torch.cat([p.squeeze(0) for p in recon_patches], dim=1).numpy()
    mn, mx = input_cat.min(), input_cat.max()
    input_norm = (input_cat - mn) / (mx - mn + 1e-8)

    return jsonify(
        input_spec  = spec_to_png_b64(input_norm, "Input Mel-Spectrogram"),
        output_spec = spec_to_png_b64(recon_cat,  "Reconstructed Mel-Spectrogram"),
        output_wav  = patches_to_wav_b64(recon_patches, cfg, sr),
        sample_rate = sr,
        n_patches   = len(patches),
    )


@app.route("/api/generate", methods=["POST"])
def api_generate():
    data       = request.get_json(silent=True) or {}
    n_patches  = int(data.get("n_patches", 4))
    model_type = data.get("model_type", "custom_vae")

    if model_type != "custom_vae":
        try:
            return jsonify(_run_pretrained_generate(model_type, n_patches))
        except ImportError as e:
            return jsonify(error=f"Missing package — {e}"), 400
        except Exception as e:
            return jsonify(error=str(e)), 500

    sr         = 22050
    model, cfg = get_model()

    wav_chunks, spec_patches = [], []
    with torch.no_grad():
        for _ in range(n_patches):
            z     = torch.randn(1, cfg["latent_dim"]).to(DEVICE)
            recon = torch.sigmoid(model.decode(z)).squeeze(0).cpu()
            spec_patches.append(recon)
            wav_chunks.append(
                melspec_to_audio(recon, sample_rate=sr,
                                 n_fft=cfg["n_fft"],
                                 hop_length=cfg["hop_length"],
                                 n_mels=cfg["n_mels"])
            )

    cat = torch.cat([p.squeeze(0) for p in spec_patches], dim=1).numpy()
    wav = torch.cat(wav_chunks)
    return jsonify(
        output_spec = spec_to_png_b64(cat, "Generated Mel-Spectrogram"),
        output_wav  = wav_tensor_to_b64(wav, sr),
        sample_rate = sr,
    )


@app.route("/api/interpolate", methods=["POST"])
def api_interpolate():
    if "audio1" not in request.files or "audio2" not in request.files:
        return jsonify(error="Need audio1 and audio2 files"), 400

    steps      = int(request.form.get("steps", 8))
    model_type = request.form.get("model_type", "custom_vae")

    if model_type != "custom_vae":
        try:
            return jsonify(_run_pretrained_interpolate(
                model_type,
                request.files["audio1"].read(),
                request.files["audio2"].read(),
                steps,
            ))
        except ImportError as e:
            return jsonify(error=f"Missing package — {e}"), 400
        except Exception as e:
            return jsonify(error=str(e)), 500

    model, cfg = get_model()

    def first_patch(audio_bytes):
        patches, _, sr = bytes_to_patches(audio_bytes, cfg)
        assert patches, "Audio too short"
        return patches[0].unsqueeze(0).to(DEVICE), sr

    try:
        x1, sr = first_patch(request.files["audio1"].read())
        x2, _  = first_patch(request.files["audio2"].read())
    except Exception as e:
        return jsonify(error=str(e)), 400

    spec_patches, wav_chunks = [], []
    with torch.no_grad():
        mu1, _ = model.encode(x1)
        mu2, _ = model.encode(x2)
        for i in range(steps):
            alpha = i / max(steps - 1, 1)
            z     = slerp(mu1, mu2, alpha)
            recon = torch.sigmoid(model.decode(z)).squeeze(0).cpu()
            spec_patches.append(recon)
            wav_chunks.append(
                melspec_to_audio(recon, sample_rate=sr,
                                 n_fft=cfg["n_fft"],
                                 hop_length=cfg["hop_length"],
                                 n_mels=cfg["n_mels"])
            )

    cat = torch.cat([p.squeeze(0) for p in spec_patches], dim=1).numpy()
    wav = torch.cat(wav_chunks)
    return jsonify(
        output_spec = spec_to_png_b64(cat, f"Interpolated Mel-Spectrogram ({steps} steps)"),
        output_wav  = wav_tensor_to_b64(wav, sr),
        sample_rate = sr,
    )


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {CHECKPOINT}")
    app.run(debug=True, port=5050)
