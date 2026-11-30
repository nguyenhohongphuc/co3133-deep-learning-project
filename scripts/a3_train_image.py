"""Train model IMAGE-ONLY cho A3 (ResNet, fine-tune toàn bộ, AdamW + cosine theo epoch, AMP trên CUDA).

Chạy từ thư mục gốc repo:
    python -m scripts.a3_train_image configs/a3_image_only.yaml --workers 4
    python -m scripts.a3_train_image configs/a3_image_only.yaml --workers 4 --resume
Chạy đủ train.epochs (không dừng sớm); best.pt chọn theo val macro-F1, last.pt để resume.
Test chạy riêng: python -m scripts.a3_evaluate_image configs/a3_image_only.yaml
"""
import argparse
import platform
import random
import subprocess

import numpy as np
import pandas as pd
import torch
import torchvision
from torch import nn

from src.a3.data import split_fingerprint as fingerprint
from src.a3.engine import save_checkpoint, seed_all, write_json
from src.a3.image_engine import load_splits, make_loader, output_dir, read_image_config, run_epoch, settings, split_dir
from src.a3.models.image_only import build_image_model


def train(cfg, resume=False):
    seed_all(cfg['seed'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    frames,labels=load_splits(cfg); n=len(labels)
    out=output_dir(cfg); out.mkdir(parents=True,exist_ok=True)
    fp=fingerprint(split_dir(cfg)); generator=torch.Generator().manual_seed(cfg['seed'])
    train_loader=make_loader(cfg,frames['train'],True,device,generator)
    val_loader=make_loader(cfg,frames['validation'],False,device)
    t=cfg['train']; amp=t['amp']; epochs=t['epochs']
    model=build_image_model(cfg['model']['backbone'],n,cfg['model']['dropout'],pretrained=not resume).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=float(t['lr']),weight_decay=float(t['weight_decay']))
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
    scaler=torch.amp.GradScaler('cuda',enabled=amp and device.type=='cuda')
    criterion=nn.CrossEntropyLoss(); history=[]; best=-1.; start=0
    config=settings(cfg)
    if resume:
        ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        if ck['fingerprint']!=fp or ck['config']!=config: raise ValueError('Resume requires identical config and split files')
        model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler'])
        start=ck['epoch']+1; best=ck['best']; history=ck['history']; generator.set_state(ck['generator'])
        torch.set_rng_state(ck['torch_rng']); random.setstate(ck['python_rng']); np.random.set_state(ck['numpy_rng'])
        if device.type=='cuda' and ck['cuda_rng'] is not None: torch.cuda.set_rng_state_all(ck['cuda_rng'])
    elif (out/'last.pt').exists(): raise FileExistsError('Existing run: use resume=True or change output_dir')
    try: commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    except Exception: commit=None
    write_json(out/'run_config.json',{'config':config,'fingerprint':fp,'labels':labels,'torch':torch.__version__,'torchvision':torchvision.__version__,'python':platform.python_version(),'device':str(device),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None,'git_commit':commit,'parameters':sum(p.numel() for p in model.parameters())})
    for epoch in range(start,epochs):
        lr=optimizer.param_groups[0]['lr']
        tr,_=run_epoch(model,train_loader,device,criterion,n,optimizer,scaler,amp)
        va,_=run_epoch(model,val_loader,device,criterion,n,amp=amp)
        scheduler.step()
        history.append({'epoch':epoch+1,'lr':lr,**{'train_'+k:v for k,v in tr.items()},**{'val_'+k:v for k,v in va.items()}})
        improved=va['macro_f1']>best
        if improved: best=va['macro_f1']
        state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch,'best':best,'history':history,'config':config,'fingerprint':fp,'labels':labels,'generator':generator.get_state(),'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None}
        if improved: save_checkpoint(out/'best.pt',state)
        save_checkpoint(out/'last.pt',state)
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        print(f'Epoch {epoch+1}/{epochs}: train loss {tr["loss"]:.4f}, val acc {va["accuracy"]:.4f}, val F1 {va["macro_f1"]:.4f}, best {best:.4f}')
    return pd.DataFrame(history)


def add_path_args(parser):
    """Đổi đường dẫn mà không sửa YAML (bỏ trống thì dùng giá trị trong config)."""
    parser.add_argument('config', nargs='?', default='configs/a3_image_only.yaml')
    parser.add_argument('--image-root', help='Thư mục images/small')
    parser.add_argument('--split-dir', help='Thư mục chứa train/validation/test.csv và labels.json')
    parser.add_argument('--output-dir', help='Thư mục kết quả')


def main():
    p=argparse.ArgumentParser(description='Train image-only cho A3')
    add_path_args(p); p.add_argument('--resume',action='store_true'); p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    cfg=read_image_config(a.config,image_root=a.image_root,split_dir=a.split_dir,output_dir=a.output_dir,workers=a.workers)
    train(cfg,a.resume)


if __name__=='__main__':
    main()
