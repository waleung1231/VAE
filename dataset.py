"""
Dataset utilities for loading WAV files and converting them to mel-spectrograms.
Place all your .wav recordings inside the  audio_data/  folder.
"""

import os
import wave
import struct
import math
import random

import torch
from torch.utils.data import Dataset, DataLoader


# ------------------------------------------------------------------ #
# Pure-Python WAV → float32 samples  (no librosa / soundfile needed) #
# ------------------------------------------------------------------ #

def load_wav(path):
    """Load a mono WAV file; returns (samples: list[float], sample_rate: int)."""
    with wave.open(path, 'rb') as wf:
        n_channels  = wf.getnchannels()
        sample_rate = wf.getframerate()
        sw          = wf.getsampwidth()
        n_frames    = wf.getnframes()
        raw         = wf.readframes(n_frames)

    fmt = {1: 'b', 2: 'h', 4: 'i'}[sw]
    samples_all = list(struct.unpack(f'<{n_frames * n_channels}{fmt}', raw))

    # Downmix to mono
    if n_channels > 1:
        samples_mono = [
            sum(samples_all[i::n_channels]) / n_channels
            for i in range(n_frames)
        ]
    else:
        samples_mono = samples_all

    # Normalise to [-1, 1]
    max_val = 2 ** (8 * sw - 1)
    samples = [s / max_val for s in samples_mono]
    return samples, sample_rate


# ------------------------------------------------------------------ #
# Minimal mel-spectrogram (pure Python / PyTorch, no librosa)        #
# ------------------------------------------------------------------ #

def _hz_to_mel(hz):
    return 2595.0 * math.log10(1.0 + hz / 700.0)

def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def _build_mel_filterbank(n_fft, n_mels, sample_rate, f_min=0.0, f_max=None):
    if f_max is None:
        f_max = sample_rate / 2.0
    mel_min = _hz_to_mel(f_min)
    mel_max = _hz_to_mel(f_max)
    mel_pts = [mel_min + i * (mel_max - mel_min) / (n_mels + 1)
               for i in range(n_mels + 2)]
    hz_pts  = [_mel_to_hz(m) for m in mel_pts]
    # Map to FFT bin indices
    fft_pts = [int(math.floor((n_fft + 1) * h / sample_rate)) for h in hz_pts]

    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for m in range(1, n_mels + 1):
        f_m_minus = fft_pts[m - 1]
        f_m       = fft_pts[m]
        f_m_plus  = fft_pts[m + 1]
        for k in range(f_m_minus, f_m):
            if f_m != f_m_minus:
                fb[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            if f_m_plus != f_m:
                fb[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)
    return fb  # (n_mels, n_fft//2+1)


def audio_to_melspec(samples, sample_rate,
                     n_fft=1024, hop_length=256, n_mels=128,
                     f_min=0.0, f_max=None):
    """
    Convert a list of float samples to a log-mel spectrogram tensor.
    Returns shape: (1, n_mels, T)
    """
    wav = torch.tensor(samples, dtype=torch.float32)
    # Hann window
    window = torch.hann_window(n_fft)

    # STFT
    stft = torch.stft(wav, n_fft=n_fft, hop_length=hop_length,
                      win_length=n_fft, window=window,
                      return_complex=True)          # (n_fft//2+1, T)
    power = stft.abs() ** 2                         # (n_fft//2+1, T)

    fb = _build_mel_filterbank(n_fft, n_mels, sample_rate, f_min, f_max)
    mel = torch.matmul(fb, power)                   # (n_mels, T)

    # Log scale
    log_mel = torch.log(mel + 1e-9)
    return log_mel.unsqueeze(0)                     # (1, n_mels, T)


def normalize_melspec(spec):
    """Normalise to [0, 1] using per-sample min/max."""
    mn = spec.min()
    mx = spec.max()
    if mx == mn:
        return torch.zeros_like(spec)
    return (spec - mn) / (mx - mn)


# ------------------------------------------------------------------ #
# Dataset                                                              #
# ------------------------------------------------------------------ #

class SpeechDataset(Dataset):
    """
    Loads all .wav files from `audio_dir`, slices them into fixed-length
    mel-spectrogram patches of shape (1, n_mels, mel_frames).

    Parameters
    ----------
    audio_dir   : path to folder containing .wav files
    n_mels      : number of mel bins            (default 128)
    mel_frames  : width of each spectrogram patch (default 128 frames)
    n_fft       : FFT size                      (default 1024)
    hop_length  : hop between frames            (default 256)
    """
    def __init__(self, audio_dir, n_mels=128, mel_frames=128,
                 n_fft=1024, hop_length=256):
        self.n_mels     = n_mels
        self.mel_frames = mel_frames
        self.n_fft      = n_fft
        self.hop_length = hop_length

        self.patches = []   # list of (1, n_mels, mel_frames) tensors

        wav_files = sorted([
            os.path.join(audio_dir, f)
            for f in os.listdir(audio_dir)
            if f.lower().endswith('.wav')
        ])

        if not wav_files:
            raise RuntimeError(f"No .wav files found in '{audio_dir}'")

        print(f"Found {len(wav_files)} WAV file(s) in '{audio_dir}'")

        for path in wav_files:
            print(f"  Processing {os.path.basename(path)} …")
            try:
                samples, sr = load_wav(path)
                spec = audio_to_melspec(samples, sr, n_fft=n_fft,
                                        hop_length=hop_length, n_mels=n_mels)
                # (1, n_mels, T)  → slice into patches
                T = spec.shape[2]
                for start in range(0, T - mel_frames + 1, mel_frames):
                    patch = spec[:, :, start:start + mel_frames]
                    patch = normalize_melspec(patch)
                    self.patches.append(patch)
            except Exception as e:
                print(f"    WARNING: skipped {path}: {e}")

        if not self.patches:
            raise RuntimeError("No valid audio patches extracted. "
                               "Check your audio files.")
        print(f"Total patches: {len(self.patches)}")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        return self.patches[idx]


def get_dataloader(audio_dir, batch_size=32, n_mels=128, mel_frames=128,
                   n_fft=1024, hop_length=256, num_workers=0):
    dataset = SpeechDataset(audio_dir, n_mels=n_mels, mel_frames=mel_frames,
                             n_fft=n_fft, hop_length=hop_length)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                         num_workers=num_workers, pin_memory=True,
                         drop_last=True)
    return loader, dataset
