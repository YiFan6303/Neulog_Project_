#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np


def ensure_torch() -> None:
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is not installed in this environment. Install `torch` first, "
            "then rerun train_cnn_lstm.py."
        ) from exc


ensure_torch()

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = ROOT / "ml_dataset"
DEFAULT_OUTPUT_DIR = ROOT / "ml_runs" / "cnn_lstm"


class RespirationCnnLstm(nn.Module):
    def __init__(self, input_channels: int) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(input_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)
        x = x.transpose(1, 2)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        return self.head(x).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CNN+LSTM for respiration BPM regression.")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-test", action="store_true")
    return parser.parse_args()


def load_split(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    data = np.load(path, allow_pickle=False)
    x = torch.from_numpy(np.asarray(data["X"], dtype=np.float32)).permute(0, 2, 1)
    y = torch.from_numpy(np.asarray(data["y"], dtype=np.float32))
    return x, y


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    preds = []
    refs = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            pred = model(xb).cpu().numpy()
            preds.append(pred)
            refs.append(yb.numpy())

    y_pred = np.concatenate(preds) if preds else np.array([], dtype=np.float32)
    y_true = np.concatenate(refs) if refs else np.array([], dtype=np.float32)
    mae = float(np.mean(np.abs(y_pred - y_true))) if len(y_true) else float("nan")
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2))) if len(y_true) else float("nan")
    return {"mae": mae, "rmse": rmse}


def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds = []
    refs = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            pred = model(xb).cpu().numpy()
            preds.append(pred)
            refs.append(yb.numpy())
    y_pred = np.concatenate(preds) if preds else np.array([], dtype=np.float32)
    y_true = np.concatenate(refs) if refs else np.array([], dtype=np.float32)
    return y_true, y_pred


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    dataset_dir = Path(args.dataset_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_x, train_y = load_split(dataset_dir / "train.npz")
    val_x, val_y = load_split(dataset_dir / "val.npz")
    test_x, test_y = load_split(dataset_dir / "test.npz")

    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RespirationCnnLstm(input_channels=train_x.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.SmoothL1Loss()

    best_val_mae = float("inf")
    best_path = output_dir / "best_cnn_lstm.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)

        train_loss = total_loss / max(1, len(train_y))
        val_metrics = evaluate(model, val_loader, device)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
        }
        history.append(record)
        print(record)

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device))
    test_metrics = None
    predictions_path = None
    if not args.skip_test:
        test_metrics = evaluate(model, test_loader, device)
        y_true, y_pred = predict(model, test_loader, device)
        predictions_path = output_dir / "test_predictions.npz"
        np.savez_compressed(predictions_path, y_true=y_true, y_pred=y_pred)

    summary = {
        "model": "cnn_lstm",
        "seed": args.seed,
        "best_checkpoint": str(best_path),
        "best_val_mae": best_val_mae,
        "test_metrics": test_metrics,
        "test_predictions_file": str(predictions_path) if predictions_path is not None else None,
        "history": history,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
