"""
train.py  –  Train the Audio VAE on your speech recordings.

Usage
-----
    python train.py

All settings are in the CONFIG dict below; adjust as needed.
Put your .wav files in  audio_data/  (same folder as this script).
"""

import os
import time
import json
import math
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from model   import AudioVAE
from dataset import get_dataloader

# ================================================================== #
#  CONFIG  – edit these values to suit your hardware / dataset       #
# ================================================================== #
CONFIG = {
    # Paths
    "audio_dir"   : "audio_data",       # folder containing your .wav files
    "checkpoint_dir": "checkpoints",
    "log_file"    : "training_log.json",

    # Audio / spectrogram
    "n_mels"      : 128,
    "mel_frames"  : 128,                # spectrogram patch width (time axis)
    "n_fft"       : 1024,
    "hop_length"  : 256,

    # Model
    "latent_dim"  : 128,
    "base_channels": 32,

    # Training
    "epochs"      : 100,
    "batch_size"  : 16,
    "lr"          : 3e-4,
    "kl_weight"   : 0.001,             # β in β-VAE; increase gradually
    "kl_anneal_epochs": 20,            # ramp kl_weight up over this many epochs
    "save_every"  : 10,                # save checkpoint every N epochs
    "num_workers" : 0,                 # set >0 if not on Windows
}
# ================================================================== #


def kl_weight_schedule(epoch, max_weight, anneal_epochs):
    """Linear warm-up of the KL weight."""
    if epoch >= anneal_epochs:
        return max_weight
    return max_weight * epoch / anneal_epochs


def train():
    cfg = CONFIG
    device = (
        torch.device("cuda")  if torch.cuda.is_available()  else
        torch.device("mps")   if torch.backends.mps.is_available() else
        torch.device("cpu")
    )
    print(f"Using device: {device}")

    os.makedirs(cfg["checkpoint_dir"], exist_ok=True)

    # ---- data --------------------------------------------------------
    print("\nLoading dataset …")
    loader, dataset = get_dataloader(
        audio_dir   = cfg["audio_dir"],
        batch_size  = cfg["batch_size"],
        n_mels      = cfg["n_mels"],
        mel_frames  = cfg["mel_frames"],
        n_fft       = cfg["n_fft"],
        hop_length  = cfg["hop_length"],
        num_workers = cfg["num_workers"],
    )
    print(f"Batches per epoch: {len(loader)}\n")

    # ---- model -------------------------------------------------------
    model = AudioVAE(
        latent_dim    = cfg["latent_dim"],
        base_channels = cfg["base_channels"],
        n_mels        = cfg["n_mels"],
        mel_frames    = cfg["mel_frames"],
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=1e-6)

    # ---- resume if checkpoint exists ---------------------------------
    start_epoch = 1
    best_loss   = float("inf")
    latest_ckpt = os.path.join(cfg["checkpoint_dir"], "latest.pt")
    if os.path.exists(latest_ckpt):
        ckpt = torch.load(latest_ckpt, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_loss   = ckpt.get("best_loss", float("inf"))
        print(f"Resumed from epoch {ckpt['epoch']}")

    log = []

    # ---- training loop -----------------------------------------------
    for epoch in range(start_epoch, cfg["epochs"] + 1):
        model.train()
        kl_w = kl_weight_schedule(epoch, cfg["kl_weight"], cfg["kl_anneal_epochs"])

        total_loss  = 0.0
        total_recon = 0.0
        total_kl    = 0.0
        t0 = time.time()

        for batch in loader:
            x = batch.to(device)           # (B, 1, n_mels, mel_frames)

            recon, mu, logvar = model(x)
            loss, recon_l, kl_l = model.loss(x, recon, mu, logvar, kl_w)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss  += loss.item()
            total_recon += recon_l
            total_kl    += kl_l

        scheduler.step()

        n_batches  = len(loader)
        avg_loss   = total_loss  / n_batches
        avg_recon  = total_recon / n_batches
        avg_kl     = total_kl    / n_batches
        elapsed    = time.time() - t0

        print(f"Epoch {epoch:4d}/{cfg['epochs']} | "
              f"Loss {avg_loss:.4f} | "
              f"Recon {avg_recon:.4f} | "
              f"KL {avg_kl:.4f} | "
              f"KL-w {kl_w:.4f} | "
              f"LR {scheduler.get_last_lr()[0]:.2e} | "
              f"{elapsed:.1f}s")

        log.append({"epoch": epoch, "loss": avg_loss,
                    "recon": avg_recon, "kl": avg_kl})

        # Save latest checkpoint every epoch
        torch.save({
            "epoch"     : epoch,
            "model"     : model.state_dict(),
            "optimizer" : optimizer.state_dict(),
            "best_loss" : best_loss,
            "config"    : cfg,
        }, latest_ckpt)

        # Save periodic + best checkpoints
        if epoch % cfg["save_every"] == 0:
            torch.save({"epoch": epoch, "model": model.state_dict(), "config": cfg},
                       os.path.join(cfg["checkpoint_dir"], f"epoch_{epoch:04d}.pt"))

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({"epoch": epoch, "model": model.state_dict(), "config": cfg},
                       os.path.join(cfg["checkpoint_dir"], "best.pt"))

    with open(cfg["log_file"], "w") as f:
        json.dump(log, f, indent=2)

    print(f"\nTraining complete. Best loss: {best_loss:.4f}")
    print(f"Best model saved to: {cfg['checkpoint_dir']}/best.pt")


if __name__ == "__main__":
    train()
