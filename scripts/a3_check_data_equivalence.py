"""Kiểm tra loader A3 trong src/a3 cho ra đúng dữ liệu như bản image-only tham chiếu.

Dùng làm lưới an toàn khi refactor src/a3/data.py. Bản tham chiếu là loader image-only gốc
(src/a3_image_only/{config,dataset,utils}.py) lấy thẳng từ git tại --ref-rev (mặc định tag a3-draft,
code nộp Draft A3), nên vẫn là mốc cố định dù thư mục src/a3_image_only/ hiện tại đã bị sửa.
So sánh, cho từng split:
  - thứ tự item_id, label, title, đường dẫn ảnh (load_split, load_fusion_splits, bản image-only);
  - tensor ảnh không augment (transform của fusion so với bản image-only), mặc định toàn bộ split;
  - tensor ảnh có augment với cùng seed torch trước mỗi mẫu (mặc định 200 mẫu train);
  - image-only hiện tại: DataFrame, toàn bộ batch test và các batch train đầu (shuffle + augment, cùng seed
    như train.py) so với DataLoader của bản gốc.
Tính thêm một digest sha256 của tất cả những thứ trên. --baseline FILE: chưa có file thì ghi, có rồi thì so.

Chạy từ gốc repo (cần git và ảnh trong data/raw/abo/images/small):
    python -m scripts.a3_check_data_equivalence --baseline <file ngoài repo>
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
REFERENCE_FILES = ("config.py", "dataset.py", "utils.py")
SPLITS = ("train", "validation", "test")


def load_reference(rev: str, workdir: Path, split_dir: Path, images_dir: Path):
    """Lấy loader image-only gốc tại git rev vào workdir rồi nạp nó (import phẳng: config, dataset, utils)."""
    for name in REFERENCE_FILES:
        source = subprocess.run(["git", "show", f"{rev}:src/a3_image_only/{name}"], cwd=REPO,
                                capture_output=True, check=True).stdout
        (workdir / name).write_bytes(source)
    sys.path.insert(0, str(workdir))
    try:
        config = importlib.import_module("config")
        dataset = importlib.import_module("dataset")
    finally:
        sys.path.remove(str(workdir))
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
    parser.add_argument("--loader-batches", type=int, default=20,
                        help="Số batch train (shuffle + augment) khi so DataLoader của image-only")
    parser.add_argument("--baseline", type=Path, help="File JSON chứa digest mốc")
    parser.add_argument("--ref-rev", default="a3-draft", help="git rev chứa loader image-only gốc")
    args = parser.parse_args()
    split_dir = (REPO / args.split_dir).resolve()
    images_dir = (REPO / args.images_dir).resolve()
    if not images_dir.is_dir():
        print(f"Không thấy thư mục ảnh {images_dir}. Tải ảnh trước khi chạy.")
        return 2

    from src.a3.data import ABODataset, load_split
    from src.a3.fusion_engine import load_fusion_splits, make_dataset

    with tempfile.TemporaryDirectory(prefix="a3-ref-") as workdir:
        ref, ref_cfg, frames, ref_labels = load_reference(args.ref_rev, Path(workdir), split_dir, images_dir)
    print(f"Bản tham chiếu: src/a3_image_only tại {args.ref_rev}")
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

    # Image-only hiện tại (src/a3/image_engine.py + configs/a3_image_only.yaml) so với loader image-only gốc.
    # Không đưa vào digest để digest vẫn so được với mốc tạo trước khi có phần này.
    from src.a3 import image_engine as image_only

    io_cfg = image_only.read_image_config(REPO / "configs/a3_image_only.yaml",
                                          image_root=str(images_dir), split_dir=str(split_dir))
    io_frames, io_labels = image_only.load_splits(io_cfg, check_files=True)
    check(io_labels == ref_labels, "image-only: labels giống bản gốc")
    for name in SPLITS:
        check(io_frames[name].equals(frames[name]), f"image-only {name}: DataFrame (kể cả local_path) giống bản gốc")

    def compare_loaders(name: str, train: bool, batches: int) -> None:
        def collect(make, df, unpack):
            torch.manual_seed(io_cfg["seed"])
            generator = torch.Generator().manual_seed(io_cfg["seed"]) if train else None
            loader = make(df, train, generator)
            out = []
            for k, batch in enumerate(loader):
                if batches and k >= batches:
                    break
                out.append(unpack(batch))
            return out
        new = collect(lambda df, tr, g: image_only.make_loader(io_cfg, df, tr, None, g), io_frames[name],
                      lambda b: (b["images"], b["labels"], list(b["item_id"])))
        ids = list(frames[name].item_id)
        old = collect(lambda df, tr, g: ref.make_loader(ref_cfg, df, tr, None, g), frames[name],
                      lambda b: (b[0], b[1], [ids[i] for i in b[2].tolist()]))
        same_ids = [n[2] for n in new] == [o[2] for o in old]
        same_labels = all(torch.equal(n[1], o[1]) for n, o in zip(new, old))
        diff = max((n[0] - o[0]).abs().max().item() for n, o in zip(new, old))
        check(len(new) == len(old) and same_ids and same_labels and diff == 0.0,
              f"image-only {name} loader ({'shuffle+augment' if train else 'không augment'}), {len(new)} batch: "
              f"item_id {'giống' if same_ids else 'KHÁC'}, labels {'giống' if same_labels else 'KHÁC'}, max|diff| = {diff}")

    compare_loaders("test", train=False, batches=0)
    compare_loaders("train", train=True, batches=args.loader_batches)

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
