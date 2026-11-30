"""Đánh giá best.pt của image-only trên tập test (chỉ chạy khi cấu hình đã chốt).

Chạy từ thư mục gốc repo:
    python -m scripts.a3_evaluate_image configs/a3_image_only.yaml
    python -m scripts.a3_evaluate_image configs/a3_image_only.yaml --output-dir <thư mục chứa best.pt>
Ghi vào output_dir: test_metrics.json, classification_report.csv, test_predictions.csv, errors.csv,
confusion_matrix.csv/.png và đường cong loss/accuracy/macro_f1 (nếu có history.csv).
Đọc được cả best.pt do code image-only cũ (src/a3_image_only, tag a3-draft) lưu.
"""
import argparse
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch import nn

from scripts.a3_train_image import add_path_args
from src.a3.data import split_fingerprint as fingerprint
from src.a3.engine import seed_all, write_json
from src.a3.image_engine import load_splits, make_loader, output_dir, read_image_config, run_epoch, settings, split_dir
from src.a3.models.image_only import build_image_model


def evaluate(cfg):
    seed_all(cfg['seed'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    frames,labels=load_splits(cfg); names=[k for k,v in sorted(labels.items(),key=lambda kv:kv[1])]; n=len(names)
    out=output_dir(cfg); ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    if ck['fingerprint']!=fingerprint(split_dir(cfg)) or ck['labels']!=labels: raise ValueError('Checkpoint/split mismatch')
    config=settings(cfg); amp=cfg['train']['amp']
    for k in ['backbone','dropout','image_size']:
        if ck['config'][k]!=config[k]: raise ValueError(f'Checkpoint config mismatch: {k}')
    model=build_image_model(cfg['model']['backbone'],n,cfg['model']['dropout'],pretrained=False).to(device); model.load_state_dict(ck['model'],strict=True)
    loader=make_loader(cfg,frames['test'],False,device)
    scores,p=run_epoch(model,loader,device,nn.CrossEntropyLoss(),n,amp=amp)
    scores['checkpoint_epoch']=ck['epoch']+1; scores['parameters']=sum(x.numel() for x in model.parameters()); scores['training_seconds']=sum(r['train_seconds'] for r in ck['history']); scores['through_best_only']=True
    history_path=out/'history.csv'
    if history_path.exists(): scores['training_seconds']=float(pd.read_csv(history_path).train_seconds.sum()); scores['through_best_only']=False
    # Isolated forward latency: fixed batch, excluding disk and preprocessing.
    x=next(iter(loader))['images'].to(device); model.eval(); enabled=amp and device.type=='cuda'
    sync=lambda: torch.cuda.synchronize() if device.type=='cuda' else None
    with torch.inference_mode(),torch.autocast(device_type=device.type,dtype=torch.float16,enabled=enabled):
        for _ in range(5): model(x)
        sync(); t=time.perf_counter()
        for _ in range(20): model(x)
        sync(); scores['forward_ms_per_image']=1000*(time.perf_counter()-t)/(20*len(x)); scores['latency_batch_size']=len(x)
    write_json(out/'test_metrics.json',scores)
    report=classification_report(p['true'],p['pred'],labels=list(range(n)),target_names=names,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(out/'classification_report.csv')
    pred=frames['test'].copy()
    if list(pred.item_id)!=p['item_id']: raise ValueError('Prediction order does not match the test split')
    pred['prediction']=p['pred']; pred['predicted_type']=[names[i] for i in p['pred']]; pred['confidence']=p['confidence']; pred['correct']=pred.label==pred.prediction
    pred.drop(columns=['local_path']).to_csv(out/'test_predictions.csv',index=False)
    pred.loc[~pred.correct].drop(columns=['local_path']).to_csv(out/'errors.csv',index=False)
    cm=confusion_matrix(p['true'],p['pred'],labels=list(range(n))); pd.DataFrame(cm,index=names,columns=names).to_csv(out/'confusion_matrix.csv')
    fig,ax=plt.subplots(figsize=(13,10)); ConfusionMatrixDisplay(cm,display_labels=names).plot(ax=ax,xticks_rotation=90,values_format='d',colorbar=False); fig.tight_layout(); fig.savefig(out/'confusion_matrix.png',dpi=160); plt.close(fig)
    if history_path.exists():
        h=pd.read_csv(history_path)
        for metric in ['loss','accuracy','macro_f1']:
            fig,ax=plt.subplots(); ax.plot(h.epoch,h['train_'+metric],label='train'); ax.plot(h.epoch,h['val_'+metric],label='validation'); ax.set(xlabel='Epoch',ylabel=metric); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{metric}_curve.png',dpi=160); plt.close(fig)
    print(scores); return scores,pred


def main():
    p=argparse.ArgumentParser(description='Evaluate image-only (test) cho A3'); add_path_args(p); a=p.parse_args()
    evaluate(read_image_config(a.config,image_root=a.image_root,split_dir=a.split_dir,output_dir=a.output_dir))


if __name__=='__main__':
    main()
