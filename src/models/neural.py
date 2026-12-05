"""Lightweight PyTorch sequence models for dual-target TCP/UDP ratio forecasting."""

import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):
    """Multi-output LSTM sequence forecaster."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.25,
        output_dim: int = 2,
    ):
        super().__init__()
        eff_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class GRUForecaster(nn.Module):
    """Lightweight multi-output GRU sequence forecaster."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.25,
        output_dim: int = 2,
    ):
        super().__init__()
        eff_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


class CNNLSTMForecaster(nn.Module):
    """Hybrid 1D-CNN + LSTM forecaster capturing local motifs and temporal dynamics."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.25,
        output_dim: int = 2,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=input_dim, out_channels=hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        eff_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, F) -> (B, F, L) for Conv1d
        c = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(c)
        return self.head(out[:, -1, :])


class AegisNetForecaster(nn.Module):
    """Hybrid Conv1D + BiLSTM + Multi-Head Self-Attention forecaster (paper Table 3)."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.25,
        output_dim: int = 2,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.bilstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        num_heads = 4 if hidden_size % 4 == 0 else 2
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.conv(x.transpose(1, 2)).transpose(1, 2)
        seq, _ = self.bilstm(c)
        attn_out, _ = self.attn(seq, seq, seq)
        fused = self.norm(seq + attn_out)
        # Combine last state and global average pooling
        pooled = 0.5 * fused[:, -1, :] + 0.5 * fused.mean(dim=1)
        return self.head(pooled)


def build_neural_model(
    model_name: str,
    input_dim: int,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.25,
    output_dim: int = 2,
) -> nn.Module:
    """Factory returning the requested PyTorch sequence architecture."""
    key = model_name.strip().lower()
    if key == "lstm":
        return LSTMForecaster(input_dim, hidden_size, num_layers, dropout, output_dim)
    if key == "gru":
        return GRUForecaster(input_dim, hidden_size, num_layers, dropout, output_dim)
    if key in {"cnn-lstm", "cnn_lstm", "cnnlstm"}:
        return CNNLSTMForecaster(input_dim, hidden_size, max(1, num_layers - 1), dropout, output_dim)
    if key == "aegisnet":
        return AegisNetForecaster(input_dim, hidden_size, 1, dropout, output_dim)
    raise ValueError(f"Unsupported neural model architecture: '{model_name}'")
