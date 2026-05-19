# Audio VAE – Speech Variational Autoencoder

A convolutional Variational Autoencoder (VAE) that learns to encode and reconstruct
speech audio through a compact latent representation. Operates on mel-spectrograms
and uses Griffin-Lim for waveform resynthesis.

## Project Structure

```
audio_vae/
├── model.py          – Encoder, Decoder, AudioVAE, loss function
├── dataset.py        – WAV loading, mel-spectrogram, SpeechDataset
├── train.py          – Training loop with checkpointing
├── infer.py          – Reconstruct / generate / interpolate
├── plot_results.py   – Loss curves & spectrogram comparison
├── audio_data/       – ← PUT YOUR .wav FILES HERE
└── checkpoints/      – Auto-created during training
```

## Quick Start

### 1. Install dependencies

```bash
pip install torch torchaudio matplotlib
```

> No librosa or soundfile required – all audio I/O is pure Python + PyTorch.

### 2. Prepare your data

```
audio_data/
  audio1.wav
  audio2.wav
  ...
```

Any mono or stereo WAV files work. Longer files are automatically sliced into
128-frame mel-spectrogram patches.

### 3. Train

```bash
python train.py
```

Edit the `CONFIG` dict at the top of `train.py` to change hyperparameters.

Training prints per-epoch:
```
Epoch   1/100 | Loss 0.6823 | Recon 0.6814 | KL 0.0082 | KL-w 0.0001 | LR 3.00e-04 | 12.3s
```

Checkpoints are saved to `checkpoints/`:
- `latest.pt`           – always the most recent epoch (for resuming)
- `best.pt`             – lowest total loss so far
- `epoch_0010.pt` etc.  – periodic snapshots

Training automatically resumes if `checkpoints/latest.pt` exists.

### 4. Reconstruct audio

```bash
python infer.py --input audio_data/audio1.wav --output reconstructed.wav
```

### 5. Generate from random latent

```bash
python infer.py --generate --output generated.wav --n_patches 8
```

### 6. Interpolate between two recordings

```bash
python infer.py --interpolate \
    --input1 audio_data/audio1.wav \
    --input2 audio_data/audio2.wav \
    --output interpolated.wav \
    --steps 10
```

### 7. Plot results

```bash
python plot_results.py                              # loss curves
python plot_results.py --compare audio_data/audio1.wav  # spectrogram compare
```

---

## Architecture

```
Input WAV
    │
    ▼
Mel-Spectrogram  (128 mel bins × 128 time frames)
    │
    ▼ Encoder (4× strided conv + ResBlocks)
    │
  μ, σ  ──►  z ~ N(μ, σ²)   (128-dim latent)
    │
    ▼ Decoder (4× transposed conv + ResBlocks)
    │
Reconstructed Mel-Spectrogram
    │
    ▼ Griffin-Lim phase reconstruction
    │
Output WAV
```

### Loss

```
L = Recon (BCE on normalised mel) + β × KL(q(z|x) ‖ N(0,I))
```

KL weight β is linearly annealed from 0 → `kl_weight` over `kl_anneal_epochs`
epochs to prevent posterior collapse.

---

## Tips for Better Results

| Goal | Suggestion |
|---|---|
| More data | Record 30+ minutes of yourself speaking |
| Cleaner audio | Record in a quiet room, 22 kHz mono WAV |
| Faster training | Use a GPU; increase `batch_size` to 32–64 |
| Richer latent | Increase `latent_dim` to 256 or 512 |
| Less blurry recon | Reduce `kl_weight` (e.g. 0.0001) |
| More diverse samples | Increase `kl_weight` (e.g. 0.01) |
| Longer context | Increase `mel_frames` to 256 |

---

## Hardware Notes

- **CPU**: Works fine for small datasets; ~30–120s per epoch
- **GPU (CUDA)**: Detected automatically; 10–20× faster
- **Apple Silicon (MPS)**: Detected automatically

---

## Requirements

```
torch >= 2.0
matplotlib (optional, for plots)
```
