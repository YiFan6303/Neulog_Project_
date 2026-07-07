#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tune_cnn_lstm import ROOT, DATASET_DIR, OUTPUT_DIR, TunedRespirationModel, ensure_torch, load_split


ensure_torch()

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402


FINAL_DIR = ROOT / "ml_runs" / "cnn_lstm_tuned"


def build_loader(x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


def evaluate_and_predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    y_mean: float,
    y_std: float,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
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
    return {"mae": mae, "rmse": rmse}, y_true, y_pred


def main() -> None:
    summary_path = OUTPUT_DIR / "tuning_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Tuning summary not found: {summary_path}")
    tuning_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cfg = tuning_summary["selected_config"]
    epochs = int(tuning_summary["selected_best_epoch"])

    train_x, train_y = load_split(DATASET_DIR / "train.npz")
    val_x, val_y = load_split(DATASET_DIR / "val.npz")
    test_x, test_y = load_split(DATASET_DIR / "test.npz")

    trainval_x = torch.cat([train_x, val_x], dim=0)
    trainval_y_raw = torch.cat([train_y, val_y], dim=0)
    y_mean = float(trainval_y_raw.mean().item())
    y_std = float(trainval_y_raw.std().item())
    if y_std < 1e-6:
        y_std = 1.0

    trainval_y = (trainval_y_raw - y_mean) / y_std
    test_y = (test_y - y_mean) / y_std

    batch_size = int(cfg["batch_size"])
    train_loader = build_loader(trainval_x, trainval_y, batch_size, True)
    test_loader = build_loader(test_x, test_y, batch_size, False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TunedRespirationModel(trainval_x.shape[1], cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    loss_fn = nn.SmoothL1Loss(beta=float(cfg["huber_beta"]))
    grad_clip = float(cfg["grad_clip"])

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, epochs + 1):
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
        scheduler.step()
        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, len(trainval_y)),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        print(record, flush=True)

    test_metrics, y_true, y_pred = evaluate_and_predict(model, test_loader, device, y_mean, y_std)
    checkpoint_path = FINAL_DIR / "best_cnn_lstm_tuned.pt"
    torch.save(model.state_dict(), checkpoint_path)
    predictions_path = FINAL_DIR / "test_predictions.npz"
    np.savez_compressed(predictions_path, y_true=y_true, y_pred=y_pred)

    summary = {
        "model": "cnn_lstm_tuned",
        "selected_config": cfg,
        "trainval_epochs": epochs,
        "checkpoint_file": str(checkpoint_path),
        "test_predictions_file": str(predictions_path),
        "test_metrics": test_metrics,
        "history": history,
    }
    out_path = FINAL_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"summary={out_path}")


if __name__ == "__main__":
    main()
