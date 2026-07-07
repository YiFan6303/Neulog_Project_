#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np


def ensure_torch() -> None:
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is not installed in this environment. Install `torch` first, "
            "then rerun tune_cnn_lstm.py."
        ) from exc


ensure_torch()

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "ml_dataset"
OUTPUT_DIR = ROOT / "ml_runs" / "tuning"


def load_split(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    data = np.load(path, allow_pickle=False)
    x = torch.from_numpy(np.asarray(data["X"], dtype=np.float32)).permute(0, 2, 1)
    y = torch.from_numpy(np.asarray(data["y"], dtype=np.float32))
    return x, y


class AttentionPool(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(x).squeeze(-1), dim=1)
        return torch.sum(x * weights.unsqueeze(-1), dim=1)


class TunedRespirationModel(nn.Module):
    def __init__(self, input_channels: int, cfg: dict[str, object]) -> None:
        super().__init__()
        cnn_channels = int(cfg["cnn_channels"])
        lstm_hidden = int(cfg["lstm_hidden"])
        kernel1, kernel2 = cfg["kernels"]
        dropout = float(cfg["dropout"])
        lstm_layers = int(cfg["lstm_layers"])
        pooling = str(cfg["pooling"])

        self.features = nn.Sequential(
            nn.Conv1d(input_channels, cnn_channels, kernel_size=kernel1, padding=kernel1 // 2),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=kernel1, padding=kernel1 // 2),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
            nn.Conv1d(cnn_channels, cnn_channels * 2, kernel_size=kernel2, padding=kernel2 // 2),
            nn.BatchNorm1d(cnn_channels * 2),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=cnn_channels * 2,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        seq_dim = lstm_hidden * 2
        self.pooling = pooling
        if pooling == "attention":
            self.seq_pool = AttentionPool(seq_dim)
            head_in = seq_dim
        elif pooling == "meanmax":
            self.seq_pool = None
            head_in = seq_dim * 2
        else:
            self.seq_pool = None
            head_in = seq_dim

        self.head = nn.Sequential(
            nn.Linear(head_in, max(64, lstm_hidden)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(64, lstm_hidden), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.transpose(1, 2)
        x, _ = self.lstm(x)
        if self.pooling == "attention":
            x = self.seq_pool(x)
        elif self.pooling == "meanmax":
            x = torch.cat([x.mean(dim=1), x.max(dim=1).values], dim=1)
        else:
            x = x[:, -1, :]
        return self.head(x).squeeze(-1)


def build_loader(x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    y_mean: float,
    y_std: float,
) -> dict[str, float]:
    model.eval()
    preds = []
    refs = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            pred = model(xb).cpu().numpy() * y_std + y_mean
            preds.append(pred)
            refs.append(yb.numpy() * y_std + y_mean)
    y_pred = np.concatenate(preds) if preds else np.array([], dtype=np.float32)
    y_true = np.concatenate(refs) if refs else np.array([], dtype=np.float32)
    mae = float(np.mean(np.abs(y_pred - y_true))) if len(y_true) else float("nan")
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2))) if len(y_true) else float("nan")
    return {"mae": mae, "rmse": rmse}


def fit_config(
    cfg: dict[str, object],
    train_x: torch.Tensor,
    train_y_raw: torch.Tensor,
    val_x: torch.Tensor,
    val_y_raw: torch.Tensor,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_mean = float(train_y_raw.mean().item())
    y_std = float(train_y_raw.std().item())
    if y_std < 1e-6:
        y_std = 1.0

    train_y = (train_y_raw - y_mean) / y_std
    val_y = (val_y_raw - y_mean) / y_std
    batch_size = int(cfg["batch_size"])
    train_loader = build_loader(train_x, train_y, batch_size, True)
    val_loader = build_loader(val_x, val_y, batch_size, False)

    model = TunedRespirationModel(train_x.shape[1], cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=int(cfg["lr_patience"])
    )
    loss_fn = nn.SmoothL1Loss(beta=float(cfg["huber_beta"]))
    max_epochs = int(cfg["epochs"])
    early_patience = int(cfg["early_patience"])
    grad_clip = float(cfg["grad_clip"])

    best_val_mae = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            running_loss += float(loss.item()) * len(xb)

        train_loss = running_loss / max(1, len(train_y))
        val_metrics = evaluate(model, val_loader, device, y_mean, y_std)
        scheduler.step(val_metrics["mae"])
        current_lr = float(optimizer.param_groups[0]["lr"])

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "lr": current_lr,
        }
        history.append(record)
        print(cfg["name"], record, flush=True)

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    val_metrics = evaluate(model, val_loader, device, y_mean, y_std)

    return {
        "config": cfg,
        "best_epoch": best_epoch,
        "best_val_mae": val_metrics["mae"],
        "best_val_rmse": val_metrics["rmse"],
        "history": history,
        "state_dict": best_state,
        "y_mean": y_mean,
        "y_std": y_std,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_x, train_y = load_split(DATASET_DIR / "train.npz")
    val_x, val_y = load_split(DATASET_DIR / "val.npz")

    configs = [
        {
            "name": "lstm_last_small",
            "cnn_channels": 48,
            "lstm_hidden": 64,
            "lstm_layers": 1,
            "kernels": (7, 5),
            "dropout": 0.20,
            "pooling": "last",
            "batch_size": 32,
            "lr": 8e-4,
            "weight_decay": 1e-4,
            "epochs": 35,
            "early_patience": 8,
            "lr_patience": 3,
            "grad_clip": 1.0,
            "huber_beta": 0.7,
        },
        {
            "name": "lstm_attention_small",
            "cnn_channels": 48,
            "lstm_hidden": 64,
            "lstm_layers": 1,
            "kernels": (7, 5),
            "dropout": 0.20,
            "pooling": "attention",
            "batch_size": 32,
            "lr": 8e-4,
            "weight_decay": 1e-4,
            "epochs": 35,
            "early_patience": 8,
            "lr_patience": 3,
            "grad_clip": 1.0,
            "huber_beta": 0.7,
        },
        {
            "name": "lstm_attention_medium",
            "cnn_channels": 64,
            "lstm_hidden": 96,
            "lstm_layers": 2,
            "kernels": (9, 5),
            "dropout": 0.25,
            "pooling": "attention",
            "batch_size": 24,
            "lr": 6e-4,
            "weight_decay": 2e-4,
            "epochs": 40,
            "early_patience": 10,
            "lr_patience": 3,
            "grad_clip": 1.0,
            "huber_beta": 0.7,
        },
        {
            "name": "lstm_meanmax_medium",
            "cnn_channels": 64,
            "lstm_hidden": 96,
            "lstm_layers": 2,
            "kernels": (9, 5),
            "dropout": 0.25,
            "pooling": "meanmax",
            "batch_size": 24,
            "lr": 6e-4,
            "weight_decay": 2e-4,
            "epochs": 40,
            "early_patience": 10,
            "lr_patience": 3,
            "grad_clip": 1.0,
            "huber_beta": 0.7,
        },
    ]

    results = []
    best_result = None
    best_score = float("inf")

    for cfg in configs:
        result = fit_config(cfg, train_x, train_y, val_x, val_y)
        results.append(
            {
                "config": result["config"],
                "best_epoch": result["best_epoch"],
                "best_val_mae": result["best_val_mae"],
                "best_val_rmse": result["best_val_rmse"],
            }
        )
        if result["best_val_mae"] < best_score:
            best_score = result["best_val_mae"]
            best_result = result

    assert best_result is not None
    checkpoint_path = OUTPUT_DIR / "best_tuned_cnn_lstm.pt"
    torch.save(best_result["state_dict"], checkpoint_path)

    summary = {
        "selected_config": best_result["config"],
        "selected_best_epoch": best_result["best_epoch"],
        "selected_best_val_mae": best_result["best_val_mae"],
        "selected_best_val_rmse": best_result["best_val_rmse"],
        "checkpoint_file": str(checkpoint_path),
        "all_results": results,
    }
    summary_path = OUTPUT_DIR / "tuning_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
