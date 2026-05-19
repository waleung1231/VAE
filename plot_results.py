"""
plot_results.py  –  Visualise training loss curve and spectrogram reconstructions.

Requires: matplotlib

Usage:
    python plot_results.py                          # plot training_log.json
    python plot_results.py --compare a.wav b.wav   # plot input vs reconstruction
"""

import json
import os
import argparse
import torch


def plot_loss(log_file="training_log.json"):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. Run: pip install matplotlib")
        return

    if not os.path.exists(log_file):
        print(f"Log file '{log_file}' not found. Train first.")
        return

    with open(log_file) as f:
        log = json.load(f)

    epochs = [e["epoch"] for e in log]
    losses = [e["loss"]  for e in log]
    recons = [e["recon"] for e in log]
    kls    = [e["kl"]    for e in log]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, losses); axes[0].set_title("Total Loss");        axes[0].set_xlabel("Epoch")
    axes[1].plot(epochs, recons); axes[1].set_title("Reconstruction Loss"); axes[1].set_xlabel("Epoch")
    axes[2].plot(epochs, kls);    axes[2].set_title("KL Divergence");      axes[2].set_xlabel("Epoch")
    for ax in axes:
        ax.grid(True)
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    print("Saved training_curves.png")
    plt.show()


def plot_spectrogram_comparison(input_wav, checkpoint="checkpoints/best.pt"):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. Run: pip install matplotlib")
        return

    from dataset import load_wav, audio_to_melspec, normalize_melspec
    from model   import AudioVAE

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt  = torch.load(checkpoint, map_location=device)
    cfg   = ckpt["config"]
    model = AudioVAE(latent_dim=cfg["latent_dim"],
                     base_channels=cfg["base_channels"],
                     n_mels=cfg["n_mels"],
                     mel_frames=cfg["mel_frames"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    samples, sr = load_wav(input_wav)
    spec = audio_to_melspec(samples, sr,
                            n_fft=cfg["n_fft"],
                            hop_length=cfg["hop_length"],
                            n_mels=cfg["n_mels"])

    if spec.shape[2] < cfg["mel_frames"]:
        print("Audio too short for one patch."); return

    patch = normalize_melspec(spec[:, :, :cfg["mel_frames"]])
    x     = patch.unsqueeze(0).to(device)

    with torch.no_grad():
        recon, mu, logvar = model(x)
        recon_sig = torch.sigmoid(recon)

    original = patch.squeeze().cpu().numpy()
    reconstructed = recon_sig.squeeze().cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].imshow(original, origin="lower", aspect="auto",
                   cmap="magma"); axes[0].set_title("Original Mel-Spectrogram")
    axes[1].imshow(reconstructed, origin="lower", aspect="auto",
                   cmap="magma"); axes[1].set_title("VAE Reconstruction")
    for ax in axes:
        ax.set_xlabel("Time frames"); ax.set_ylabel("Mel bins")
    plt.tight_layout()
    plt.savefig("spectrogram_comparison.png", dpi=150)
    print("Saved spectrogram_comparison.png")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log",     default="training_log.json")
    parser.add_argument("--compare", default=None,
                        help="WAV file to compare input vs reconstruction")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    args = parser.parse_args()

    plot_loss(args.log)
    if args.compare:
        plot_spectrogram_comparison(args.compare, args.checkpoint)
