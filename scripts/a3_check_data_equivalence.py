"""Kiểm tra loader A3 trong src/a3 cho ra đúng dữ liệu như bản image-only tham chiếu.

Dùng làm lưới an toàn khi refactor src/a3/data.py: src/a3_image_only/ không bị sửa, nên nó là mốc cố định.
So sánh, cho từng split:
  - thứ tự item_id, label, title, đường dẫn ảnh (load_split, load_fusion_splits, bản image-only);
  - tensor ảnh không augment (transform của fusion so với bản image-only), mặc định toàn bộ split;
  - tensor ảnh có augment với cùng seed torch trước mỗi mẫu (mặc định 200 mẫu train).
Tính thêm một digest sha256 của tất cả những thứ trên. --baseline FILE: chưa có file thì ghi, có rồi thì so.

Chạy từ gốc repo (cần ảnh trong data/raw/abo/images/small):
    python -m scripts.a3_check_data_equivalence --baseline <file ngoài repo>
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
IMAGE_ONLY = REPO / "src" / "a3_image_only"
SPLITS = ("train", "validation", "test")


def load_reference(split_dir: Path, images_dir: Path):
    """Nạp bản image-only (import phẳng: config, dataset, utils) mà không sửa gì trong thư mục đó."""
    sys.path.insert(0, str(IMAGE_ONLY))
    try:
        config = importlib.import_module("config")
        dataset = importlib.import_module("dataset")
    finally:
        sys.path.remove(str(IMAGE_ONLY))
    cfg = config.Config(image_root=images_dir, split_dir=split_dir)
    frames, labels = dataset.load_splits(cfg, check_files=True)
    return dataset, cfg, frames, labels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split-dir", type=Path, default=Path("data/processed/abo"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/raw/abo/images/small"),
                        help="Thư mục images/small, dùng cho bản image-only tham chiếu")
    parser.add_argument("--limit", type=int, default=0, help="Số mẫu mỗi split khi so tensor (0 = tất cả)")
    parser.add_argument("--augment-samples", type=int, default=200)
    parser.add_argument("--baseline", type=Path, help="File JSON chứa digest mốc")
    args = parser.parse_args()
    split_dir = (REPO / args.split_dir).resolve()
    images_dir = (REPO / args.images_dir).resolve()
    if not images_dir.is_dir():
        print(f"Không thấy thư mục ảnh {images_dir}. Tải ảnh trước khi chạy.")
        return 2

    from src.a3.data import ABODataset, load_split
    from src.a3.fusion_data import load_fusion_splits, make_dataset

    ref, ref_cfg, frames, ref_labels = load_reference(split_dir, images_dir)
    text_splits = load_split(split_dir)
    cfg = {"data": {"dir": str(split_dir), "image_root": str(REPO)}}
    fusion_splits, labels = load_fusion_splits(cfg, check_images=True)

    failures, digest = [], hashlib.sha256()

    def check(ok: bool, message: str) -> None:
        print(("OK   " if ok else "FAIL ") + message)
        if not ok:
            failures.append(message)

    check(labels == ref_labels, "labels.json giống bản image-only")
    digest.update(json.dumps(labels, sort_keys=True).encode())

    for name in SPLITS:
        frame = frames[name]
        rows_text, rows_fusion = text_splits[name], fusion_splits[name]
        for key, ref_values in (("item_id", list(frame.item_id)), ("label", [int(v) for v in frame.label]),
                                ("title", list(frame.title))):
            text_values = [r[key] for r in rows_text]
            fusion_values = [r[key] for r in rows_fusion]
            check(text_values == fusion_values == ref_values, f"{name}: {key} và thứ tự dòng giống nhau ({len(ref_values)} dòng)")
            digest.update(json.dumps(ref_values, ensure_ascii=False).encode())

        eval_ds = make_dataset(cfg, rows_fusion, train=False)
        paths_ok = all(eval_ds.image_path(i).resolve() == Path(p).resolve() for i, p in enumerate(frame.local_path))
        check(paths_ok, f"{name}: đường dẫn ảnh trỏ cùng file với bản image-only")
        alt_ds = ABODataset(rows_fusion, images_dir=images_dir, load_images=False)
        alt_ok = all(alt_ds.image_path(i).resolve() == Path(p).resolve() for i, p in enumerate(frame.local_path))
        check(alt_ok, f"{name}: ABODataset(images_dir=...) cũng trỏ đúng các file đó")

        ref_eval = ref.ABODataset(frame, ref.transform(ref_cfg, train=False))
        n = len(eval_ds) if args.limit <= 0 else min(args.limit, len(eval_ds))
        max_diff = 0.0
        for i in range(n):
            new, old = eval_ds[i]["image"], ref_eval[i][0]
            max_diff = max(max_diff, (new - old).abs().max().item())
            digest.update(new.numpy().tobytes())
        check(max_diff == 0.0, f"{name}: tensor không augment, {n} mẫu, max|diff| = {max_diff}")

    train_ds = make_dataset(cfg, fusion_splits["train"], train=True)
    ref_train = ref.ABODataset(frames["train"], ref.transform(ref_cfg, train=True))
    n = min(args.augment_samples, len(train_ds))
    max_diff = 0.0
    for i in range(n):
        torch.manual_seed(1000 + i)
        new = train_ds[i]["image"]
        torch.manual_seed(1000 + i)
        old = ref_train[i][0]
        max_diff = max(max_diff, (new - old).abs().max().item())
        digest.update(new.numpy().tobytes())
    check(max_diff == 0.0, f"train: tensor có augment (cùng seed), {n} mẫu, max|diff| = {max_diff}")

    value = digest.hexdigest()
    print(f"digest = {value}")
    if args.baseline:
        settings = {"limit": args.limit, "augment_samples": args.augment_samples}
        if args.baseline.exists():
            saved = json.loads(args.baseline.read_text(encoding="utf-8"))
            if saved["settings"] != settings:
                check(False, f"baseline được tạo với cấu hình khác: {saved['settings']}")
            else:
                check(saved["digest"] == value, f"digest giống baseline {args.baseline}")
        else:
            args.baseline.write_text(json.dumps({"digest": value, "settings": settings}, indent=2), encoding="utf-8")
            print(f"Đã ghi baseline: {args.baseline}")

    print("KẾT QUẢ:", "GIỐNG HỆT" if not failures else f"{len(failures)} chỗ khác")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
