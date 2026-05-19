"""
infer.py  –  Reconstruct audio through the trained VAE.

Usage
-----
    # Reconstruct a single file:
    python infer.py --input path/to/your.wav --output reconstructed.wav

    # Generate from random latent:
    python infer.py --generate --output generated.wav

    # Interpolate between two audio files:
    python infer.py --interpolate --input1 a.wav --input2 b.wav --output interp.wav

Options
-------
    --checkpoint   path to checkpoint  (default: checkpoints/best.pt)
    --steps        interpolation steps (default: 8)
"""

import os
import sys
import wave
import struct
import math
import argparse
import torch
import torch.nn.functional as F

from model   import AudioVAE
from dataset import (load_wav, audio_to_melspec, normalize_melspec,
                     _build_mel_filterbank)


# ------------------------------------------------------------------ #
# Griffin-Lim phase reconstruction (pure PyTorch)                     #
# ------------------------------------------------------------------ #

def griffin_lim(magnitude, n_fft=1024, hop_length=256, n_iter=60):
    """
    Approximate waveform from a magnitude spectrogram using Griffin-Lim.
    magnitude : (n_fft//2+1, T) tensor
    """
    window = torch.hann_window(n_fft).to(magnitude.device)
    # Initialise with random phase
    angles = torch.exp(2j * math.pi * torch.rand_like(magnitude))
    stft   = magnitude * angles

    for _ in range(n_iter):
        wav   = torch.istft(stft, n_fft=n_fft, hop_length=hop_length,
                            win_length=n_fft, window=window)
        stft  = torch.stft(wav, n_fft=n_fft, hop_length=hop_length,
                           win_length=n_fft, window=window,
                           return_complex=True)
        # Replace magnitude, keep phase
        stft  = magnitude * (stft / (stft.abs() + 1e-8))

    wav = torch.istft(stft, n_fft=n_fft, hop_length=hop_length,
                      win_length=n_fft, window=window)
    return wav


def melspec_to_audio(log_mel_norm, sample_rate,
                     n_fft=1024, hop_length=256, n_mels=128, n_iter=200):
    """
    Convert a normalised log-mel patch back to a waveform.
    log_mel_norm : (1, n_mels, T) tensor in [0, 1]
    """
    log_mel = log_mel_norm.squeeze(0)           # (n_mels, T)

    # Forward used torch.log (natural log) + per-sample min/max normalisation.
    # Approximate the inverse: map [0,1] → natural-log mel range for speech.
    # ln(1e-9) ≈ -20.7 (silence floor); loud speech peaks around +3.
    log_mel = log_mel * 25.0 - 20.0            # [0,1] → [-20, 5]
    mel_power = torch.exp(log_mel)              # natural log inverse

    # Invert mel filterbank with Moore-Penrose pseudo-inverse (much better than fb.T)
    fb = _build_mel_filterbank(n_fft, n_mels, sample_rate).to(log_mel.device)
    fb_pinv = torch.linalg.pinv(fb)            # (n_fft//2+1, n_mels)
    magnitude = torch.matmul(fb_pinv, mel_power).clamp(min=0).sqrt()

    wav = griffin_lim(magnitude, n_fft=n_fft,
                      hop_length=hop_length, n_iter=n_iter)
    return wav


def save_wav(wav_tensor, path, sample_rate=22050, bit_depth=16):
    """Save a float32 waveform tensor to a WAV file."""
    samples = wav_tensor.cpu().float().clamp(-1, 1).numpy()
    max_val = 2 ** (bit_depth - 1) - 1
    pcm     = [int(s * max_val) for s in samples]
    fmt     = 'h' if bit_depth == 16 else 'i'
    with wave.open(path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(bit_depth // 8)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f'<{len(pcm)}{fmt}', *pcm))
    print(f"Saved: {path}")


# ------------------------------------------------------------------ #
# Helpers                                                              #
# ------------------------------------------------------------------ #

def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg  = ckpt["config"]
    model = AudioVAE(
        latent_dim    = cfg["latent_dim"],
        base_channels = cfg["base_channels"],
        n_mels        = cfg["n_mels"],
        mel_frames    = cfg["mel_frames"],
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def wav_to_patches(path, cfg):
    """Load WAV → list of normalised mel patches (1, n_mels, mel_frames)."""
    samples, sr = load_wav(path)
    spec = audio_to_melspec(samples, sr,
                            n_fft=cfg["n_fft"],
                            hop_length=cfg["hop_length"],
                            n_mels=cfg["n_mels"])
    T = spec.shape[2]
    patches = []
    for start in range(0, T - cfg["mel_frames"] + 1, cfg["mel_frames"]):
        patch = spec[:, :, start:start + cfg["mel_frames"]]
        patches.append(normalize_melspec(patch))
    return patches, sr


# ------------------------------------------------------------------ #
# Reconstruct                                                          #
# ------------------------------------------------------------------ #

def reconstruct(input_path, output_path, checkpoint, device):
    model, cfg = load_model(checkpoint, device)
    patches, sr = wav_to_patches(input_path, cfg)

    if not patches:
        print("ERROR: audio too short to extract even one patch.")
        return

    print(f"Reconstructing {len(patches)} patch(es) from '{input_path}' …")

    wav_chunks = []
    with torch.no_grad():
        for patch in patches:
            x = patch.unsqueeze(0).to(device)           # (1,1,n_mels,T)
            recon, mu, logvar = model(x)
            recon_sig = torch.sigmoid(recon)             # [0,1]
            wav_chunk = melspec_to_audio(
                recon_sig.squeeze(0).cpu(),
                sample_rate=sr,
                n_fft=cfg["n_fft"],
                hop_length=cfg["hop_length"],
                n_mels=cfg["n_mels"],
            )
            wav_chunks.append(wav_chunk)

    wav = torch.cat(wav_chunks)
    save_wav(wav, output_path, sample_rate=sr)


# ------------------------------------------------------------------ #
# Generate from random latent                                          #
# ------------------------------------------------------------------ #

def generate(output_path, checkpoint, device, n_patches=4):
    model, cfg = load_model(checkpoint, device)
    sample_rate = 22050   # default; we don't know original sr here

    print(f"Generating {n_patches} patch(es) from random latent …")

    wav_chunks = []
    with torch.no_grad():
        for _ in range(n_patches):
            z    = torch.randn(1, cfg["latent_dim"]).to(device)
            recon = model.decode(z)
            recon_sig = torch.sigmoid(recon)
            wav_chunk = melspec_to_audio(
                recon_sig.squeeze(0).cpu(),
                sample_rate=sample_rate,
                n_fft=cfg["n_fft"],
                hop_length=cfg["hop_length"],
                n_mels=cfg["n_mels"],
            )
            wav_chunks.append(wav_chunk)

    wav = torch.cat(wav_chunks)
    save_wav(wav, output_path, sample_rate=sample_rate)


# ------------------------------------------------------------------ #
# Interpolate between two audio files                                  #
# ------------------------------------------------------------------ #

def slerp(z1, z2, alpha):
    """Spherical linear interpolation — preserves latent vector magnitude."""
    z1_n = z1 / (z1.norm(dim=-1, keepdim=True) + 1e-8)
    z2_n = z2 / (z2.norm(dim=-1, keepdim=True) + 1e-8)
    dot  = (z1_n * z2_n).sum(dim=-1, keepdim=True).clamp(-1, 1)
    omega     = torch.acos(dot)
    sin_omega = torch.sin(omega)
    near_zero = sin_omega.abs() < 1e-6
    return torch.where(
        near_zero,
        (1 - alpha) * z1 + alpha * z2,
        torch.sin((1 - alpha) * omega) / (sin_omega + 1e-8) * z1 +
        torch.sin(      alpha  * omega) / (sin_omega + 1e-8) * z2,
    )


def interpolate(input1, input2, output_path, checkpoint, device, steps=8):
    model, cfg = load_model(checkpoint, device)

    def first_patch(path):
        patches, sr = wav_to_patches(path, cfg)
        assert patches, f"No patches from {path}"
        return patches[0].unsqueeze(0).to(device), sr

    x1, sr = first_patch(input1)
    x2, _  = first_patch(input2)

    with torch.no_grad():
        mu1, _ = model.encode(x1)
        mu2, _ = model.encode(x2)

        wav_chunks = []
        for i in range(steps):
            alpha = i / max(steps - 1, 1)
            z     = slerp(mu1, mu2, alpha)
            recon = model.decode(z)
            recon_sig = torch.sigmoid(recon)
            wav_chunk = melspec_to_audio(
                recon_sig.squeeze(0).cpu(),
                sample_rate=sr,
                n_fft=cfg["n_fft"],
                hop_length=cfg["hop_length"],
                n_mels=cfg["n_mels"],
            )
            wav_chunks.append(wav_chunk)

    wav = torch.cat(wav_chunks)
    save_wav(wav, output_path, sample_rate=sr)
    print(f"Interpolation from '{input1}' → '{input2}' in {steps} steps.")


# ------------------------------------------------------------------ #
# CLI                                                                   #
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(description="Audio VAE Inference")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--output",     default="output.wav")
    parser.add_argument("--input",      default=None)
    parser.add_argument("--input1",     default=None)
    parser.add_argument("--input2",     default=None)
    parser.add_argument("--generate",   action="store_true")
    parser.add_argument("--interpolate",action="store_true")
    parser.add_argument("--steps",      type=int, default=8)
    parser.add_argument("--n_patches",  type=int, default=4,
                        help="Number of patches to generate (--generate mode)")
    args = parser.parse_args()

    device = (
        torch.device("cuda") if torch.cuda.is_available() else
        torch.device("mps")  if torch.backends.mps.is_available() else
        torch.device("cpu")
    )
    print(f"Device: {device}")

    if args.generate:
        generate(args.output, args.checkpoint, device, n_patches=args.n_patches)
    elif args.interpolate:
        assert args.input1 and args.input2, "--input1 and --input2 required"
        interpolate(args.input1, args.input2, args.output,
                    args.checkpoint, device, steps=args.steps)
    else:
        assert args.input, "--input required for reconstruction"
        reconstruct(args.input, args.output, args.checkpoint, device)


if __name__ == "__main__":
    main()
