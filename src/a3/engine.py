"""Hàm tiện ích dùng chung khi train/evaluate A3 (image-only, text-only, fusion).

Chỉ gồm phần không phụ thuộc model: seed, chọn device, ghi file, lưu checkpoint, tính metric.
Vòng train (run_epoch) của mỗi model vẫn nằm riêng vì mỗi model có cách train khác nhau.
Import module này không chạy gì.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def read_config(path):
    """Đọc file YAML (utf-8) thành dict. Kiểm tra giá trị là việc của từng model (vd. read_image_config)."""
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(_):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def choose_device(value="auto"):
    if value != "auto":
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_device(batch, device):
    return {k: v.to(device, non_blocking=device.type == "cuda") if torch.is_tensor(v) else v
            for k, v in batch.items()}


def _temporary(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def write_json(path, value):
    """Ghi JSON (indent 2, giữ nguyên tiếng Việt) qua file tạm rồi đổi tên, nên không để lại file ghi dở."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = _temporary(path)
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows, fieldnames=None):
    """Ghi list[dict] ra CSV (atomic). Cột mặc định lấy theo dòng đầu; rows rỗng thì không ghi gì."""
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = _temporary(path)
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames or rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def save_checkpoint(path, state):
    """torch.save(state) qua file tạm rồi đổi tên (atomic)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = _temporary(path)
    torch.save(state, temp)
    temp.replace(path)


def confusion_matrix(y_true, y_pred, num_classes):
    """Ma trận nhầm lẫn [num_classes, num_classes] (hàng = nhãn thật, cột = dự đoán), kiểu long."""
    y_true = torch.as_tensor(y_true, dtype=torch.long).reshape(-1)
    y_pred = torch.as_tensor(y_pred, dtype=torch.long).reshape(-1)
    return torch.bincount(y_true * num_classes + y_pred,
                          minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def classification_metrics(confusion):
    """accuracy, macro-F1 (trung bình đủ mọi lớp, lớp vắng tính F1 = 0), precision/recall/F1 từng lớp.

    Ra đúng từng bit như sklearn (accuracy_score, precision_recall_fscore_support và
    f1_score(labels=range(K), average="macro", zero_division=0)). Macro-F1 lấy trung bình bằng numpy
    giống sklearn; torch.mean cộng theo thứ tự khác nên có thể lệch 1 bit cuối (~1e-16).
    """
    cm = confusion.double()
    tp = cm.diag()
    support, predicted = cm.sum(1), cm.sum(0)
    precision = tp / predicted.clamp_min(1)
    recall = tp / support.clamp_min(1)
    f1 = 2 * tp / (support + predicted).clamp_min(1)
    return {"accuracy": float(tp.sum() / cm.sum().clamp_min(1)),
            "macro_f1": float(np.mean(f1.numpy())), "samples": int(cm.sum()),
            "per_class": [{"label": i, "precision": float(precision[i]),
                           "recall": float(recall[i]), "f1": float(f1[i]),
                           "support": int(support[i])} for i in range(len(cm))],
            "confusion_matrix": confusion.tolist()}


def accuracy_macro_f1(y_true, y_pred, num_classes):
    """Chỉ accuracy và macro_f1 (lấy từ classification_metrics).

    Image-only dùng cho từng epoch: mỗi khoá trả về thành một cột train_*/val_* trong history.csv,
    nên chỉ trả đúng hai khoá này.
    """
    m = classification_metrics(confusion_matrix(y_true, y_pred, num_classes))
    return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
