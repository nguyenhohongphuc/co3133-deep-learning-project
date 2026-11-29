"""File trung gian: mọi thứ nay nằm ở src/a3/data.py, file này chỉ giữ các tên cũ cho code đang import.

Đang dùng bởi scripts/a3_train_fusion.py, scripts/a3_evaluate_fusion.py, src/a3/fusion_engine.py và
tests/test_a3_fusion.py. Khi các chỗ đó import thẳng từ src.a3.data thì xoá file này.
"""
from __future__ import annotations

from .data import (REPO, ABODataset, Letterbox, TextCollator, image_transform,  # noqa: F401
                   load_labels, load_split, repo_path, split_fingerprint)


def load_fusion_splits(cfg, *, check_images=True):
    """Đọc split theo config fusion; mọi kiểm tra nằm trong load_split. Trả về (splits, labels) như cũ."""
    folder = repo_path(cfg["data"]["dir"])
    splits = load_split(folder, image_root=repo_path(cfg["data"]["image_root"]), check_images=check_images)
    return splits, load_labels(folder)


def make_dataset(cfg, rows, *, train=False):
    return ABODataset(rows, image_root=repo_path(cfg["data"]["image_root"]),
                      load_images=True, transform=image_transform(train))


def make_collator(cfg, tokenizer):
    return TextCollator(tokenizer, max_length=cfg["data"]["max_length"])
