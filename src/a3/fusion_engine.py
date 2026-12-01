"""Training/evaluation helpers; importing this module never starts a run.

Generic utilities (seed, device, metrics, file writing) live in src/a3/engine.py and are re-exported
here so existing imports (scripts, tests) keep working.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from .data import (ABODataset, TextCollator, image_transform, load_labels, load_split, repo_path,
                   split_fingerprint)
from .engine import (choose_device, classification_metrics, seed_all, seed_worker,  # noqa: F401
                     to_device, write_csv, write_json)
from .engine import save_checkpoint as save_state


def load_fusion_splits(cfg, *, check_images=True):
    """Đọc split theo config fusion; mọi kiểm tra nằm trong src.a3.data.load_split. Trả về (splits, labels)."""
    folder = repo_path(cfg["data"]["dir"])
    splits = load_split(folder, image_root=repo_path(cfg["data"]["image_root"]), check_images=check_images)
    return splits, load_labels(folder)


def make_dataset(cfg, rows, *, train=False):
    return ABODataset(rows, image_root=repo_path(cfg["data"]["image_root"]),
                      load_images=True, transform=image_transform(train))


def make_collator(cfg, tokenizer):
    return TextCollator(tokenizer, max_length=cfg["data"]["max_length"])


def apply_overrides(cfg, overrides):
    """Ghi đè config bằng các chuỗi 'a.b=giá_trị' (giá trị đọc như YAML), vd. 'train.aux_weight=0.3', 'seed=43'."""
    for item in overrides or ():
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"Override phải có dạng khoá=giá_trị: {item!r}")
        node, *path = key.strip().split(".")
        target, name = (cfg, node) if not path else (cfg, None)
        if path:
            target = cfg[node]
            for part in path[:-1]:
                target = target[part]
            name = path[-1]
        if name not in target:
            raise KeyError(f"Không có khoá {key!r} trong config")
        target[name] = yaml.safe_load(raw)
    return cfg


def read_config(path, overrides=None):
    with Path(path).open(encoding="utf-8") as stream:
        cfg = apply_overrides(yaml.safe_load(stream), overrides)
    d, m, t = cfg["data"], cfg["model"], cfg["train"]
    if m.get("fusion", "concat") not in ("concat", "gated"):
        raise ValueError("model.fusion must be concat or gated")
    if m.get("fusion") == "gated":
        if m.get("gate") not in ("scalar", "vector", "fixed"):
            raise ValueError("model.gate must be scalar, vector or fixed")
        if float(t.get("aux_weight", -1)) < 0:
            raise ValueError("train.aux_weight must be set and non-negative for gated fusion")
    for name in ("batch_size", "epochs", "patience"):
        if not isinstance(t[name], int) or t[name] < 1:
            raise ValueError(f"train.{name} must be a positive integer")
    if not 0 <= t["freeze_epochs"] <= t["epochs"] or not 0 <= t["unfreeze_last"] <= 6:
        raise ValueError("Invalid freeze_epochs or unfreeze_last")
    if not 1 <= d["max_length"] <= 512 or d["workers"] < 0:
        raise ValueError("Invalid max_length or workers")
    if m["hidden_dim"] < 1 or not 0 <= m["dropout"] < 1:
        raise ValueError("Invalid fusion head dimensions/dropout")
    for name in ("lr_head", "lr_encoder", "grad_clip"):
        if float(t[name]) <= 0:
            raise ValueError(f"train.{name} must be positive")
    if float(t["weight_decay"]) < 0:
        raise ValueError("weight_decay must be non-negative")
    return cfg


def make_loader(cfg, rows, tokenizer, device, *, train=False):
    return DataLoader(
        make_dataset(cfg, rows, train=train), batch_size=cfg["train"]["batch_size"],
        shuffle=train, num_workers=cfg["data"]["workers"],
        collate_fn=make_collator(cfg, tokenizer), pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(cfg["seed"]),
    )


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def run_epoch(model, loader, device, *, optimizer=None, scaler=None,
              scheduler=None, amp=False, grad_clip=1.0, progress_every=0, aux_weight=0.0):
    """Một epoch train hoặc evaluate.

    Model trả tensor logits (simple fusion): loss = CE(logits), đúng như trước.
    Model trả dict (gated fusion): loss tối ưu = CE(logits) + aux_weight * (CE(aux_image) + CE(aux_text));
    metric "loss" vẫn là CE của đầu ra fusion để so được với simple fusion, "objective" là loss tối ưu;
    predictions có thêm cột gate (trung bình g theo chiều, g là trọng số dành cho ảnh).
    """
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    confusion = torch.zeros(12, 12, dtype=torch.long)
    predictions, loss_sum, count = [], 0.0, 0
    objective_sum, gated = 0.0, False
    enabled = amp and device.type == "cuda"
    if training and scaler is None:
        raise ValueError("Training requires a GradScaler (it may be disabled on CPU)")
    synchronize(device)
    start = time.perf_counter()
    with torch.set_grad_enabled(training):
        for step, raw_batch in enumerate(loader, 1):
            batch = to_device(raw_batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            gate = None
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled):
                output = model(batch)
                if isinstance(output, dict):   # gated fusion
                    gated, logits, gate = True, output["logits"], output["gate"]
                    fusion_loss = criterion(logits, batch["labels"])
                    loss = fusion_loss + aux_weight * (criterion(output["aux_image"], batch["labels"])
                                                       + criterion(output["aux_text"], batch["labels"]))
                else:                          # simple fusion: đúng như trước
                    logits = output
                    loss = criterion(logits, batch["labels"])
                    fusion_loss = loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite fusion loss")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                # With AMP, GradScaler must be allowed to skip/back off on overflow.
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=not enabled)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scheduler is not None and scaler.get_scale() >= previous_scale:
                    scheduler.step()
            probability, predicted = logits.detach().float().softmax(1).max(1)
            y, p = batch["labels"].detach().cpu(), predicted.cpu()
            confusion += torch.bincount(y * 12 + p, minlength=144).reshape(12, 12)
            count += len(y)
            loss_sum += float(fusion_loss.detach()) * len(y)
            if gated:
                objective_sum += float(loss.detach()) * len(y)
            if not training:
                rows = [{"item_id": item, "label": int(label), "prediction": int(pred),
                         "confidence": float(prob)} for item, label, pred, prob in
                        zip(raw_batch["item_id"], y, p, probability.cpu())]
                if gate is not None:
                    for row, g in zip(rows, gate.detach().float().mean(-1).cpu()):
                        row["gate"] = float(g)
                predictions += rows
            if progress_every and (step % progress_every == 0 or step == len(loader)):
                elapsed = time.perf_counter() - start
                print(f"{'Train' if training else 'Validate'} {step}/{len(loader)} | "
                      f"loss {loss_sum / count:.4f} | {count / max(elapsed, 1e-6):.1f} pairs/s", flush=True)
    if not count:
        raise ValueError("Empty data loader")
    synchronize(device)
    metrics = classification_metrics(confusion)
    metrics.update(loss=loss_sum / count, seconds=time.perf_counter() - start)
    if gated:
        metrics["objective"] = objective_sum / count
    return metrics, predictions


def save_checkpoint(path, model, cfg, labels, fingerprint, *, epoch, best_val_f1):
    save_state(path, {"model": model.state_dict(), "config": cfg, "labels": labels,
                      "fingerprint": fingerprint, "text_config": model.text_encoder.bert.config.to_dict(),
                      "epoch": epoch, "best_val_f1": best_val_f1})


def load_checkpoint(path, *, data_dir=None):
    from .models.fusion import build_fusion

    ck = torch.load(path, map_location="cpu", weights_only=True)
    folder = data_dir if data_dir is not None else ck["config"]["data"]["dir"]
    if ck["fingerprint"] != split_fingerprint(folder):
        raise ValueError("Checkpoint and split manifests/labels.json do not match")
    labels = json.loads((repo_path(folder) / "labels.json").read_text(encoding="utf-8"))
    if ck["labels"] != labels:
        raise ValueError("Checkpoint label mapping does not match labels.json")
    model = build_fusion(ck["config"], pretrained=False, text_config=ck["text_config"])
    model.load_state_dict(ck["model"], strict=True)
    return model, ck
