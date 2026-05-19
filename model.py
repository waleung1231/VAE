"""
Audio Variational Autoencoder (VAE)
Operates on mel-spectrograms of speech audio.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Residual block for the encoder/decoder."""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2   = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class Encoder(nn.Module):
    def __init__(self, in_channels=1, base_channels=32, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            # (B, 1, 128, T)
            nn.Conv2d(in_channels, base_channels, 4, stride=2, padding=1),   # → /2
            nn.BatchNorm2d(base_channels),
            nn.ReLU(),
            ResBlock(base_channels),

            nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1),  # → /4
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(),
            ResBlock(base_channels * 2),

            nn.Conv2d(base_channels * 2, base_channels * 4, 4, stride=2, padding=1),  # → /8
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(),
            ResBlock(base_channels * 4),

            nn.Conv2d(base_channels * 4, base_channels * 8, 4, stride=2, padding=1),  # → /16
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(),
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        flat_dim = base_channels * 8 * 4 * 4
        self.fc_mu     = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)

    def forward(self, x):
        h = self.net(x)
        h = self.adaptive_pool(h)
        h = h.flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    def __init__(self, out_channels=1, base_channels=32, latent_dim=128,
                 target_h=128, target_w=128):
        super().__init__()
        self.target_h = target_h
        self.target_w = target_w
        self.base_channels = base_channels
        ch = base_channels * 8

        self.fc = nn.Linear(latent_dim, ch * 4 * 4)

        self.net = nn.Sequential(
            ResBlock(ch),
            nn.ConvTranspose2d(ch, ch // 2, 4, stride=2, padding=1),   # ×2
            nn.BatchNorm2d(ch // 2),
            nn.ReLU(),
            ResBlock(ch // 2),

            nn.ConvTranspose2d(ch // 2, ch // 4, 4, stride=2, padding=1),  # ×4
            nn.BatchNorm2d(ch // 4),
            nn.ReLU(),
            ResBlock(ch // 4),

            nn.ConvTranspose2d(ch // 4, ch // 8, 4, stride=2, padding=1),  # ×8
            nn.BatchNorm2d(ch // 8),
            nn.ReLU(),

            nn.ConvTranspose2d(ch // 8, out_channels, 4, stride=2, padding=1),  # ×16
        )

    def forward(self, z):
        ch = self.base_channels * 8
        h = self.fc(z).view(-1, ch, 4, 4)
        h = self.net(h)
        # Resize to target mel shape
        h = F.interpolate(h, size=(self.target_h, self.target_w),
                          mode='bilinear', align_corners=False)
        return h  # raw logits; sigmoid applied in loss


class AudioVAE(nn.Module):
    def __init__(self, latent_dim=128, base_channels=32,
                 n_mels=128, mel_frames=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_mels     = n_mels
        self.mel_frames = mel_frames

        self.encoder = Encoder(1, base_channels, latent_dim)
        self.decoder = Decoder(1, base_channels, latent_dim, n_mels, mel_frames)

    # ------------------------------------------------------------------ #
    def reparameterize(self, mu, logvar):
        if self.training:
            std = (0.5 * logvar).exp()
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu   # deterministic at inference

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z          = self.reparameterize(mu, logvar)
        recon      = self.decode(z)
        return recon, mu, logvar

    # ------------------------------------------------------------------ #
    def loss(self, x, recon_logits, mu, logvar, kl_weight=1.0):
        """
        x             : (B, 1, n_mels, T)  – normalised to [0, 1]
        recon_logits  : same shape, raw decoder output
        """
        recon_prob = torch.sigmoid(recon_logits)
        recon_loss = F.l1_loss(recon_prob, x)
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + kl_weight * kl_loss, recon_loss.item(), kl_loss.item()
