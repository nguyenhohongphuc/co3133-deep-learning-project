"""Đánh giá checkpoint text-only trên MỘT split chọn tường minh (--split validation|test).

Chạy từ thư mục gốc repo:
    python -m scripts.a3_evaluate_text results/a3/text_only_seed42/best.pt --split test

Ghi vào <thư mục checkpoint>/evaluation_<tên checkpoint>_<split>/ (đổi bằng --output-dir):
    metrics.json, per_class.csv, predictions.csv (có item_id), errors.csv,
    confusion_matrix.csv, confusion_matrix.png, text_logits_<split>.npy, ids_<split>.csv,
    và text_emb_<split>.npy nếu có --export-features.

Checkpoint mới (do scripts/a3_train_text.py lưu) chứa config, labels và fingerprint của split, nên
script kiểm tra checkpoint khớp với split hiện tại. Checkpoint cũ (chỉ có state_dict) thì đọc
config từ --config, mặc định config.yaml nằm cạnh checkpoint, và không kiểm tra được fingerprint.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import ConfusionMatrixDisplay
from transformers import AutoTokenizer

from scripts.a3_train_text import make_loader, predict
from src.a3.data import NUM_CLASSES, TextCollator, load_labels, load_split, split_fingerprint
from src.a3.engine import (choose_device, classification_metrics, confusion_matrix, seed_all, write_csv,
                           write_json)
from src.a3.models.text_only import TextClassifier


def load_text_checkpoint(path, config_path=None):
    """Trả về (state_dict, cfg, ck). ck là None với checkpoint cũ chỉ chứa state_dict."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(ck, dict) and "model" in ck and "config" in ck:
        return ck["model"], ck["config"], ck
    config_path = Path(config_path) if config_path else Path(path).parent / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Checkpoint cũ không kèm config; truyền --config (không thấy {config_path})")
    with config_path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    print(f"Checkpoint cũ (chỉ có state_dict): dùng config {config_path}, không kiểm tra được fingerprint split.")
    return ck, cfg, None


def evaluate(checkpoint, *, split, config_path=None, data_dir=None, output_dir=None,
             device_name="auto", export_features=False):
    checkpoint = Path(checkpoint)
    state, cfg, ck = load_text_checkpoint(checkpoint, config_path)
    data_dir = data_dir or cfg["data"]["dir"]
    labels = load_labels(data_dir)
    if ck is not None:
        if ck["fingerprint"] != split_fingerprint(data_dir):
            raise ValueError("Checkpoint và file split/labels.json hiện tại không khớp")
        if ck["labels"] != labels:
            raise ValueError("Mapping nhãn trong checkpoint khác labels.json")
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    seed_all(cfg["seed"])
    device = choose_device(device_name)
    rows = load_split(data_dir)[split]
    model_name, revision = cfg["model"]["name"], cfg["model"]["revision"]
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    loader = make_loader(rows, TextCollator(tok, max_length=cfg["data"]["max_length"]))
    model = TextClassifier(model_name, num_classes=NUM_CLASSES, dropout=cfg["model"]["dropout"],
                           revision=revision)
    model.load_state_dict(state, strict=True)
    model.to(device)

    start = time.perf_counter()
    out = predict(model, loader, device, with_embeddings=export_features)
    seconds = time.perf_counter() - start
    probability, predicted = out["logits"].softmax(1).max(1)
    y = out["labels"]

    metrics = classification_metrics(confusion_matrix(y, predicted, NUM_CLASSES))
    metrics.update(split=split, loss=torch.nn.functional.cross_entropy(out["logits"], y).item(),
                   seconds=seconds, checkpoint=str(checkpoint),
                   checkpoint_epoch=ck["epoch"] if ck is not None else None, classes=names)
    for row in metrics["per_class"]:
        row["class_name"] = names[row["label"]]
    predictions = [{"item_id": item, "label": int(label), "prediction": int(pred), "confidence": float(prob),
                    "product_type": names[int(label)], "predicted_type": names[int(pred)],
                    "correct": int(label) == int(pred)}
                   for item, label, pred, prob in zip(out["ids"], y, predicted, probability)]

    out_dir = Path(output_dir) if output_dir else checkpoint.parent / f"evaluation_{checkpoint.stem}_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "metrics.json", metrics)
    write_csv(out_dir / "per_class.csv", metrics["per_class"])
    write_csv(out_dir / "predictions.csv", predictions)
    write_csv(out_dir / "errors.csv", [p for p in predictions if not p["correct"]], fieldnames=predictions[0])
    write_csv(out_dir / "confusion_matrix.csv", [
        {"true_class": name, **dict(zip(names, values))}
        for name, values in zip(names, metrics["confusion_matrix"])])
    fig, ax = plt.subplots(figsize=(13, 10))
    ConfusionMatrixDisplay(np.array(metrics["confusion_matrix"]), display_labels=names).plot(
        ax=ax, xticks_rotation=90, values_format="d", colorbar=False)
    ax.set_title(f"Text-only, {split}: accuracy {metrics['accuracy']:.4f}, macro-F1 {metrics['macro_f1']:.4f}")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    np.save(out_dir / f"text_logits_{split}.npy", out["logits"].numpy())
    write_csv(out_dir / f"ids_{split}.csv", [{"item_id": i, "label": int(l)} for i, l in zip(out["ids"], y)])
    if export_features:
        np.save(out_dir / f"text_emb_{split}.npy", out["emb"].numpy())

    print(f"{split}: accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f} -> {out_dir}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--config", help="Chỉ cần với checkpoint cũ không kèm config")
    parser.add_argument("--data-dir", help="Thư mục split khác (cùng nội dung) trên máy này")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--export-features", action="store_true", help="Xuất thêm embedding 768 chiều")
    args = parser.parse_args()
    evaluate(args.checkpoint, split=args.split, config_path=args.config, data_dir=args.data_dir,
             output_dir=args.output_dir, device_name=args.device, export_features=args.export_features)


if __name__ == "__main__":
    main()
