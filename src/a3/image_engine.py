"""Phần riêng của image-only: đọc config, đọc split, tạo DataLoader, vòng train/evaluate một epoch.

Dời từ src/a3_image_only/{config,dataset,engine}.py; thân hàm giữ nguyên, chỉ đổi cfg.x (dataclass Config)
thành cfg[...] (dict đọc từ configs/a3_image_only.yaml). Cách train của image-only không đổi.
Import module này không chạy gì.
"""
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.a3.data import (ABODataset, TextCollator, image_transform, load_labels, load_split, repo_path,
                         resolve_image)
from src.a3.engine import accuracy_macro_f1 as metrics
from src.a3.engine import read_config, seed_worker
from src.a3.models.image_only import BACKBONES

# Đọc các cột id dạng chuỗi để pandas không đổi '0123' thành số.
FRAME_DTYPES = {'item_id': str, 'image_id': str, 'group_id': str, 'phash': str}


def read_image_config(path, *, image_root=None, split_dir=None, output_dir=None, workers=None):
    """Đọc configs/a3_image_only.yaml, ghi đè đường dẫn / workers nếu truyền vào, rồi kiểm tra giá trị."""
    cfg = read_config(path)
    d, m, t = cfg['data'], cfg['model'], cfg['train']
    for key, value in (('image_root', image_root), ('split_dir', split_dir), ('workers', workers)):
        if value is not None:
            d[key] = value
    if output_dir is not None:
        cfg['output_dir'] = output_dir
    for key in ('batch_size', 'epochs'):
        if not isinstance(t[key], int) or t[key] < 1:
            raise ValueError(f'train.{key} phải là số nguyên dương')
    if not isinstance(d['image_size'], int) or d['image_size'] < 1 or d['workers'] < 0:
        raise ValueError('data.image_size phải dương, data.workers không âm')
    if m['backbone'] not in BACKBONES or not 0 <= m['dropout'] < 1:
        raise ValueError(f'model.backbone phải thuộc {sorted(BACKBONES)}, model.dropout trong [0, 1)')
    if float(t['lr']) <= 0 or float(t['weight_decay']) < 0:
        raise ValueError('train.lr phải dương, train.weight_decay không âm')
    return cfg


def image_root(cfg):
    return repo_path(cfg['data']['image_root'])


def split_dir(cfg):
    return repo_path(cfg['data']['split_dir'])


def output_dir(cfg):
    return repo_path(cfg['output_dir'])


def settings(cfg):
    """Config dạng phẳng, đúng khoá và thứ tự của dataclass Config cũ (đường dẫn ghi bằng str).

    Lưu vào run_config.json và checkpoint; evaluate so backbone/dropout/image_size với checkpoint,
    resume so toàn bộ. Giữ dạng này để checkpoint image-only cũ vẫn đọc được.
    """
    d, m, t = cfg['data'], cfg['model'], cfg['train']
    return {'image_root': str(image_root(cfg)), 'split_dir': str(split_dir(cfg)), 'output_dir': str(output_dir(cfg)),
            'backbone': m['backbone'], 'image_size': d['image_size'], 'batch_size': t['batch_size'],
            'workers': d['workers'], 'epochs': t['epochs'], 'lr': float(t['lr']),
            'weight_decay': float(t['weight_decay']), 'dropout': m['dropout'], 'seed': cfg['seed'],
            'amp': t['amp']}


def load_splits(cfg, check_files=True):
    """Kiểm tra split bằng src.a3.data.load_split, trả về (frames, labels).

    frames: DataFrame từng split (đọc bằng pandas để file kết quả giữ đúng định dạng cũ, thêm cột local_path)
    cho evaluate và notebook; thứ tự dòng được kiểm tra khớp với load_split.
    """
    folder, root = split_dir(cfg), image_root(cfg)
    rows = load_split(folder, images_dir=root, check_images=check_files)
    labels = load_labels(folder)
    frames = {}
    for name, split_rows in rows.items():
        df = pd.read_csv(folder / f'{name}.csv', dtype=FRAME_DTYPES)
        if list(df.item_id) != [r['item_id'] for r in split_rows]:
            raise RuntimeError(f'{name}: pandas và load_split đọc ra thứ tự item_id khác nhau')
        df['local_path'] = [str(resolve_image(root, p)) for p in df.image_path]
        frames[name] = df
    return frames, labels


def make_loader(cfg, df, train=False, device=None, generator=None):
    """ABODataset + image_transform + TextCollator(tokenizer=None): batch là dict {images, labels, item_id}."""
    dataset = ABODataset(df.to_dict('records'), images_dir=image_root(cfg),
                         transform=image_transform(train, size=cfg['data']['image_size']))
    return DataLoader(dataset, batch_size=cfg['train']['batch_size'], shuffle=train,
                      num_workers=cfg['data']['workers'], collate_fn=TextCollator(),
                      pin_memory=(device is not None and device.type == 'cuda'),
                      worker_init_fn=seed_worker, generator=generator)


def run_epoch(model, loader, device, criterion, n_classes, optimizer=None, scaler=None, amp=True):
    training=optimizer is not None
    model.train(training)
    enabled=amp and device.type=='cuda'
    ys=[]; ps=[]; ids=[]; conf=[]; loss_sum=0.; count=0
    if device.type=='cuda': torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.set_grad_enabled(training):
        for batch in tqdm(loader,desc='Train' if training else 'Evaluate',leave=False):
            x,y=batch['images'].to(device,non_blocking=True),batch['labels'].to(device,non_blocking=True)
            if training: optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=enabled):
                logits=model(x); loss=criterion(logits,y)
            if training:
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            prob,p=logits.detach().float().softmax(1).max(1)
            loss_sum+=loss.item()*len(y); count+=len(y)
            ys.extend(y.cpu().tolist()); ps.extend(p.cpu().tolist()); ids.extend(batch['item_id']); conf.extend(prob.cpu().tolist())
    if device.type=='cuda': torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    return {'loss':loss_sum/count,**metrics(ys,ps,n_classes),'seconds':seconds,'ms_per_sample':1000*seconds/count}, {'item_id':ids,'true':ys,'pred':ps,'confidence':conf}
