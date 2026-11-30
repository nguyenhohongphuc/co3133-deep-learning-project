"""Image-only: đọc split và tạo DataLoader bằng loader chung src/a3/data.py.

Mọi kiểm tra split (cột, nhãn, labels.json, leakage, file ảnh) nằm trong src.a3.data.load_split.
File này chỉ giữ phần riêng của image-only:
  - frames: DataFrame của từng split (đọc bằng pandas như trước, thêm cột local_path) cho evaluate
    và notebook; thứ tự dòng được kiểm tra khớp với load_split;
  - make_loader: ABODataset + image_transform + TextCollator(tokenizer=None), batch là dict
    {"images", "labels", "item_id"}.
"""
import pandas as pd
from torch.utils.data import DataLoader

from src.a3.data import ABODataset, TextCollator, image_transform, load_labels, load_split, resolve_image
from src.a3_image_only.utils import seed_worker

# Đọc các cột id dạng chuỗi để pandas không đổi '0123' thành số.
FRAME_DTYPES = {'item_id': str, 'image_id': str, 'group_id': str, 'phash': str}


def load_splits(cfg, check_files=True):
    folder = cfg.splits()
    rows = load_split(folder, images_dir=cfg.image_root, check_images=check_files)
    labels = load_labels(folder)
    frames = {}
    for name, split_rows in rows.items():
        df = pd.read_csv(folder / f'{name}.csv', dtype=FRAME_DTYPES)
        if list(df.item_id) != [r['item_id'] for r in split_rows]:
            raise RuntimeError(f'{name}: pandas và load_split đọc ra thứ tự item_id khác nhau')
        df['local_path'] = [str(resolve_image(cfg.image_root, p)) for p in df.image_path]
        frames[name] = df
    return frames, labels


def make_loader(cfg, df, train=False, device=None, generator=None):
    dataset = ABODataset(df.to_dict('records'), images_dir=cfg.image_root,
                         transform=image_transform(train, size=cfg.image_size))
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=train, num_workers=cfg.workers,
                      collate_fn=TextCollator(), pin_memory=(device is not None and device.type == 'cuda'),
                      worker_init_fn=seed_worker, generator=generator)
