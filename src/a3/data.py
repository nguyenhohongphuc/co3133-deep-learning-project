"""ABO image/title dataset dùng chung cho A3.

Image-only, text-only và fusion đều đọc split qua file này (train.csv / validation.csv / test.csv do
scripts/a3_prepare_abo.py tạo) và dùng chung ABODataset + TextCollator (image-only: tokenizer=None).

Ảnh đi qua image_transform: Letterbox (giữ tỉ lệ, pad trắng 224x224) rồi normalize ImageNet; lúc train
thêm lật ngang và RandomAffine nhẹ. Đây đúng là transform image-only và fusion đã dùng để train;
scripts/a3_check_data_equivalence.py kiểm tra tensor ra giống hệt bản image-only.

Hợp đồng:
    load_split(split_dir, *, image_root=".", images_dir=None, check_images=False)
        -> {"train": rows, "validation": rows, "test": rows}, rows là list[dict]
    load_labels(split_dir) -> {product_type: label} từ labels.json
    ABODataset[i] -> {"image": Tensor[3,224,224] | None, "title": str, "label": int, "item_id": str}
    TextCollator(batch) -> {"input_ids": [B,L], "attention_mask": [B,L], "labels": [B],
                            "item_id": list[str], "images": [B,3,224,224] (chỉ khi có ảnh)}

Chạy trực tiếp để kiểm tra nhanh:
    python -m src.a3.data --split-dir data/processed/abo --image-root .
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import pathlib

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T

SPLITS = ("train", "validation", "test")
# Số dòng của split cố định (results/a3/data/summary.json, seed 42). Khác số này nghĩa là file split đã bị đổi.
EXPECTED_SIZES = {"train": 8501, "validation": 1063, "test": 1063}
REQUIRED_COLUMNS = ("item_id", "title", "product_type", "image_id", "image_path", "group_id", "label", "split")
# Giữa hai split không được có giá trị trùng ở các cột này (title so sánh không phân biệt hoa thường).
LEAKAGE_COLUMNS = ("item_id", "group_id", "image_id", "image_path", "image_sha256", "pixel_sha256", "phash", "title")
NUM_CLASSES = 12

# Thông số ảnh. image_transform bên dưới viết thẳng các giá trị này (chép nguyên văn từ fusion_data.py cũ).
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

REPO = pathlib.Path(__file__).resolve().parents[2]


def repo_path(value) -> pathlib.Path:
    """Đường dẫn tương đối tính từ gốc repo (không theo thư mục đang chạy); tuyệt đối thì giữ nguyên."""
    path = pathlib.Path(value).expanduser()
    return path if path.is_absolute() else REPO / path


def split_fingerprint(folder) -> dict[str, str]:
    """sha256 của 3 file split và labels.json; lưu vào checkpoint để biết nó train trên split nào."""
    folder = repo_path(folder)
    return {n: hashlib.sha256((folder / n).read_bytes()).hexdigest()
            for n in ("train.csv", "validation.csv", "test.csv", "labels.json")}


def resolve_image(root, value) -> pathlib.Path:
    """Ghép phần đường dẫn sau 'images/small/' vào root, với root là thư mục images/small ở bất kỳ đâu.

    Lấy từ src/a3_image_only/dataset.py. Chặn đường dẫn tuyệt đối và '..'.
    """
    value = str(value).replace("\\", "/")
    marker = "images/small/"
    if marker not in value:
        raise ValueError(f"Unexpected path: {value}")
    relative = pathlib.Path(value.split(marker, 1)[1])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(value)
    return pathlib.Path(root) / relative


def _read_csv(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_labels(split_dir) -> dict[str, int]:
    """Đọc labels.json (product_type -> label) và kiểm tra có đúng 12 nhãn liên tục 0..11."""
    path = pathlib.Path(split_dir) / "labels.json"
    if not path.exists():
        raise FileNotFoundError(f"Không thấy {path}. Lấy file split chung của nhóm.")
    labels = json.loads(path.read_text(encoding="utf-8"))
    if len(labels) != NUM_CLASSES or sorted(labels.values()) != list(range(NUM_CLASSES)):
        raise ValueError(f"{path}: phải có đúng {NUM_CLASSES} nhãn liên tục 0..{NUM_CLASSES - 1}")
    return labels


def load_split(split_dir, *, image_root=".", images_dir=None, check_images=False) -> dict[str, list[dict]]:
    """Đọc 3 file split và kiểm tra trước khi dùng. Sai ở đâu thì raise ở đó, không bỏ qua.

    Kiểm tra từng split: đủ cột, các cột bắt buộc không rỗng, đúng số dòng, cột split khớp tên file,
    không trùng item_id trong cùng split, có đủ 12 lớp.
    Kiểm tra nhãn: nằm trong [0, 12), mỗi product_type chỉ ứng với một label, khớp labels.json.
    Chống leakage giữa các split theo LEAKAGE_COLUMNS (cột nào có trong CSV thì kiểm tra cột đó).
    image_id trùng trong CÙNG một split là được phép (nhóm cố ý giữ).
    check_images=True: kiểm tra thêm đường dẫn ảnh không trỏ ra ngoài thư mục ảnh và file có tồn tại.
        Đường dẫn ảnh tính giống ABODataset: images_dir nếu có, không thì image_root / image_path.
        Mặc định tắt để text-only chạy được khi chưa tải ảnh.
    """
    split_dir = pathlib.Path(split_dir)
    labels = load_labels(split_dir)
    splits = {}
    for name in SPLITS:
        path = split_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Không thấy {path}. Chạy scripts/a3_prepare_abo.py hoặc lấy file split chung của nhóm.")
        rows = _read_csv(path)
        missing = [c for c in REQUIRED_COLUMNS if rows and c not in rows[0]]
        if not rows or missing:
            raise ValueError(f"{path}: thiếu cột {missing or list(REQUIRED_COLUMNS)}")
        for column in REQUIRED_COLUMNS:
            empty = [r["item_id"] or f"dòng {i + 2}" for i, r in enumerate(rows) if not (r[column] or "").strip()]
            if empty:
                raise ValueError(f"{path}: cột {column} rỗng ở {len(empty)} dòng, ví dụ {empty[:3]}")
        if len(rows) != EXPECTED_SIZES[name]:
            raise ValueError(f"{path}: {len(rows)} dòng, split cố định phải có {EXPECTED_SIZES[name]}")
        wrong = {r["split"] for r in rows} - {name}
        if wrong:
            raise ValueError(f"{path}: cột split chứa {sorted(wrong)}, phải toàn là '{name}'")
        if len({r["item_id"] for r in rows}) != len(rows):
            raise ValueError(f"{path}: có item_id bị trùng trong cùng split")
        for r in rows:
            r["label"] = int(r["label"])
        splits[name] = rows

    # Nhãn: dùng nguyên cột label, chỉ kiểm tra là nó nhất quán chứ không map lại.
    label_of_type = {}
    for name, rows in splits.items():
        for r in rows:
            if not 0 <= r["label"] < NUM_CLASSES:
                raise ValueError(f"{name}.csv: item {r['item_id']} có label {r['label']} ngoài [0, {NUM_CLASSES})")
            previous = label_of_type.setdefault(r["product_type"], r["label"])
            if previous != r["label"]:
                raise ValueError(f"product_type {r['product_type']} ứng với 2 label: {previous} và {r['label']}")
            if labels.get(r["product_type"]) != r["label"]:
                raise ValueError(f"{name}.csv: item {r['item_id']} ({r['product_type']}) có label {r['label']}, "
                                 f"labels.json ghi {labels.get(r['product_type'])}")
        present = {r["label"] for r in rows}
        if present != set(range(NUM_CLASSES)):
            raise ValueError(f"{name}.csv: thiếu lớp {sorted(set(range(NUM_CLASSES)) - present)}")
    if len(label_of_type) != NUM_CLASSES:
        raise ValueError(f"Có {len(label_of_type)} class, cần {NUM_CLASSES}")

    # Chống leakage: một item, group (các bản gần trùng), ảnh hay title chỉ được nằm ở một split.
    for column in LEAKAGE_COLUMNS:
        if not all(column in rows[0] for rows in splits.values()):
            continue

        def values(rows):
            cleaned = ((r[column] or "").strip() for r in rows)
            return {v.casefold() if column == "title" else v for v in cleaned if v}

        for a, b in itertools.combinations(SPLITS, 2):
            overlap = values(splits[a]) & values(splits[b])
            if overlap:
                raise ValueError(f"Leakage giữa {a} và {b}: {len(overlap)} giá trị {column} trùng, "
                                 f"ví dụ {sorted(overlap)[:3]}")

    if check_images:
        base = pathlib.Path(images_dir if images_dir is not None else image_root).resolve()
        missing = set()
        for name, rows in splits.items():
            for r in rows:
                if images_dir is not None:
                    path = resolve_image(base, r["image_path"]).resolve()
                else:
                    path = (base / r["image_path"]).resolve()
                if not path.is_relative_to(base):
                    raise ValueError(f"{name}.csv: image_path trỏ ra ngoài {base}: {r['image_path']}")
                if not path.is_file():
                    missing.add(str(path))
        if missing:
            raise FileNotFoundError(f"Thiếu {len(missing)} file ảnh, ví dụ {sorted(missing)[:3]}. "
                                    f"Tải ảnh ABO hoặc đặt lại image_root / images_dir.")
    return splits


def class_names(splits: dict[str, list[dict]]) -> list[str]:
    """Tên class theo thứ tự label (dùng cho confusion matrix, per-class F1)."""
    names = {r["label"]: r["product_type"] for rows in splits.values() for r in rows}
    return [names[i] for i in range(NUM_CLASSES)]


class Letterbox:
    def __init__(self, size=224):
        self.size = size

    def __call__(self, image):
        image = ImageOps.exif_transpose(image)
        image = ImageOps.contain(image, (self.size, self.size), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), "white")
        canvas.paste(image, ((self.size - image.width) // 2, (self.size - image.height) // 2))
        return canvas


def image_transform(train=False, size=224):
    # Mirrors origin/sonphan:68e9f7e, src/a3_image_only/dataset.py.
    # size: image-only truyền cfg.image_size (mặc định 224); fusion dùng mặc định.
    steps = [Letterbox(size)]
    if train:
        steps += [T.RandomHorizontalFlip(p=0.5),
                  T.RandomAffine(5, translate=(0.03, 0.03), scale=(0.95, 1.05), fill=255)]
    return T.Compose(steps + [T.ToTensor(), T.Normalize(
        (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


class ABODataset(Dataset):
    """Một split của ABO. Mỗi mẫu là dict để model nào cần gì tự lấy.

    rows: list dòng của một split (load_split(...)["train"]).
    image_root: thư mục gốc để ghép với image_path trong CSV (đường dẫn tương đối dạng
        data/raw/abo/images/...). Mặc định là thư mục repo; trên Colab đổi thành nơi chứa thư mục data/.
    images_dir: nếu ảnh nằm chỗ khác, trỏ thẳng vào thư mục images/small; khi đó bỏ qua image_root
        và ghép phần sau 'images/small/' của image_path vào đây (resolve_image).
    load_images=False: không mở file ảnh (text-only chạy nhanh hơn, không cần tải ảnh về).
    transform: mặc định là image_transform(train=False) (không augment). Train thì truyền image_transform(train=True).
    """

    def __init__(self, rows: list[dict], image_root=".", load_images: bool = True, transform=None,
                 images_dir=None):
        self.rows = rows
        self.image_root = pathlib.Path(image_root)
        self.images_dir = None if images_dir is None else pathlib.Path(images_dir)
        self.load_images = load_images
        self.transform = transform if transform is not None else image_transform(train=False)

    def __len__(self) -> int:
        return len(self.rows)

    def image_path(self, idx: int) -> pathlib.Path:
        value = self.rows[idx]["image_path"]
        if self.images_dir is not None:
            return resolve_image(self.images_dir, value)
        return self.image_root / value

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        image = None
        if self.load_images:
            with Image.open(self.image_path(idx)) as img:
                image = self.transform(img.convert("RGB"))
        return {"image": image, "title": row["title"], "label": row["label"], "item_id": row["item_id"]}


class TextCollator:
    """Gộp list mẫu thành batch. Tokenize ở đây (theo batch) thay vì trong __getitem__:

    - padding theo câu dài nhất trong batch: title trung vị chỉ 12 từ, nên batch thường ngắn
      hơn nhiều so với max_length, tính nhanh hơn so với pad cố định lên 64;
    - tokenizer "fast" xử lý cả batch một lần nhanh hơn gọi từng câu.
    tokenizer=None: bỏ qua phần text (dùng cho image-only).
    """

    def __init__(self, tokenizer=None, max_length: int = 64):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: list[dict]) -> dict:
        out = {"labels": torch.tensor([b["label"] for b in batch], dtype=torch.long),
               "item_id": [b["item_id"] for b in batch]}
        if self.tokenizer is not None:
            encoded = self.tokenizer([b["title"] for b in batch], padding="longest", truncation=True,
                                     max_length=self.max_length, return_tensors="pt")
            out["input_ids"] = encoded["input_ids"]
            out["attention_mask"] = encoded["attention_mask"]
        if batch[0]["image"] is not None:
            out["images"] = torch.stack([b["image"] for b in batch])
        return out


if __name__ == "__main__":
    import argparse

    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", default="data/processed/abo")
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--tokenizer", default="distilbert/distilbert-base-uncased")
    args = parser.parse_args()

    splits = load_split(args.split_dir)
    for name, rows in splits.items():
        print(f"{name}: {len(rows)} mẫu")
    print("classes:", class_names(splits))

    collate = TextCollator(AutoTokenizer.from_pretrained(args.tokenizer), max_length=64)
    text_only = ABODataset(splits["train"], args.image_root, load_images=False)
    batch = next(iter(DataLoader(text_only, batch_size=8, collate_fn=collate)))
    print("text-only:", {k: tuple(v.shape) for k, v in batch.items() if torch.is_tensor(v)})

    with_images = ABODataset(splits["train"], args.image_root, transform=image_transform(train=True))
    batch = next(iter(DataLoader(with_images, batch_size=8, collate_fn=collate)))
    print("có ảnh:", {k: tuple(v.shape) for k, v in batch.items() if torch.is_tensor(v)})
