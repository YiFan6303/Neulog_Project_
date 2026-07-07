#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from train_cnn_lstm import RespirationCnnLstm, ensure_torch, load_split, set_seed


ensure_torch()

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "ml_dataset"
OUTPUT_DIR = ROOT / "ml_runs" / "cnn_lstm_final"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finalize the selected original CNN+LSTM on train+val.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=3)
    return parser.parse_args()


def evaluate_and_predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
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
    return {"mae": mae, "rmse": rmse}, y_true, y_pred


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_x, train_y = load_split(DATASET_DIR / "train.npz")
    val_x, val_y = load_split(DATASET_DIR / "val.npz")
    test_x, test_y = load_split(DATASET_DIR / "test.npz")

    trainval_x = torch.cat([train_x, val_x], dim=0)
    trainval_y = torch.cat([train_y, val_y], dim=0)

    train_loader = DataLoader(
        TensorDataset(trainval_x, trainval_y),
        batch_size=args.batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(test_x, test_y),
        batch_size=args.batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RespirationCnnLstm(input_channels=trainval_x.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.SmoothL1Loss()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(xb)
        record = {"epoch": epoch, "train_loss": running_loss / max(1, len(trainval_y))}
        history.append(record)
        print(record, flush=True)

    test_metrics, y_true, y_pred = evaluate_and_predict(model, test_loader, device)
    checkpoint_path = OUTPUT_DIR / "best_cnn_lstm_final.pt"
    torch.save(model.state_dict(), checkpoint_path)
    predictions_path = OUTPUT_DIR / "test_predictions.npz"
    np.savez_compressed(predictions_path, y_true=y_true, y_pred=y_pred)

    summary = {
        "model": "cnn_lstm_final",
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "checkpoint_file": str(checkpoint_path),
        "test_predictions_file": str(predictions_path),
        "test_metrics": test_metrics,
        "history": history,
    }
    summary_path = OUTPUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
