"""A3 report: parameter counts per training stage and peak GPU memory.

Fills two gaps of the saved runs: no run recorded trainable-parameter counts per stage or peak GPU memory.
Nothing here is trained or selected. For each model family the script rebuilds the model exactly as the
training script does, puts it in the fine-tuning stage (epoch >= 3) and runs a few optimizer steps on real
training batches with the training recipe (AdamW groups, AMP for image/fusion, fp32 for text-only), then a few
evaluation batches. Weights are the pretrained initialisation; memory does not depend on their values.

    python -m scripts.a3_report_compute [--steps 20] [--out results/a3/report/compute.json]
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from torch import nn
from transformers import AutoTokenizer

from src.a3.data import repo_path
from src.a3.engine import seed_all, to_device, write_json
from src.a3.fusion_engine import load_fusion_splits, make_loader, read_config
from src.a3.models.fusion import build_fusion
from src.a3.models.image_only import build_image_model, configure_finetuning, set_train_mode
from src.a3.models.text_only import TextClassifier

TEXT = "distilbert/distilbert-base-uncased"


def count(params):
    return sum(p.numel() for p in params)


def trainable(model):
    return count(p for p in model.parameters() if p.requires_grad)


def image_family():
    model = build_image_model("resnet50", 12, 0.2, pretrained=True)
    configure_finetuning(model, False)
    head_stage = trainable(model)
    configure_finetuning(model, True)
    finetune_stage = trainable(model)
    head_ids = {id(p) for p in model.fc.parameters()}
    groups = [{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": 2e-5},
              {"params": list(model.fc.parameters()), "lr": 1e-3}]
    modules = {"resnet50_backbone": count(p for p in model.parameters() if id(p) not in head_ids),
               "layer4": count(model.layer4.parameters()), "head_fc": count(model.fc.parameters())}
    forward = lambda m, b: m(b["images"])  # noqa: E731
    train_mode = lambda m: set_train_mode(m, True)  # noqa: E731
    return model, head_stage, finetune_stage, groups, modules, forward, train_mode, True


def text_family():
    model = TextClassifier(TEXT, num_classes=12, dropout=0.1)
    model.freeze_encoder()
    head_stage = trainable(model)
    model.unfreeze_last(2)
    finetune_stage = trainable(model)
    last = model.encoder.bert.transformer.layer[-2:]
    groups = [{"params": list(last.parameters()), "lr": 2e-5}, {"params": list(model.head.parameters()), "lr": 1e-3}]
    modules = {"distilbert": count(model.encoder.parameters()),
               "distilbert_last2_blocks": count(last.parameters()), "head": count(model.head.parameters())}
    forward = lambda m, b: m(b)  # noqa: E731
    train_mode = lambda m: m.train()  # noqa: E731  (as scripts/a3_train_text.py: whole model in train mode)
    return model, head_stage, finetune_stage, groups, modules, forward, train_mode, False


def fusion_family(cfg):
    model = build_fusion(cfg)
    model.configure_finetuning(False, 0)
    head_stage = trainable(model)
    model.configure_finetuning(True, 2)
    finetune_stage = trainable(model)
    groups = [{"params": list(model.image_encoder.parameters()), "lr": 2e-5},
              {"params": list(model.text_encoder.parameters()), "lr": 2e-5},
              {"params": list(model.head_parameters()), "lr": 1e-3}]
    modules = {"resnet50_backbone": count(model.image_encoder.parameters()),
               "layer4": count(model.image_encoder.layer4.parameters()),
               "distilbert": count(model.text_encoder.parameters()),
               "distilbert_last2_blocks": count(model.text_encoder.bert.transformer.layer[-2:].parameters()),
               "fusion_head": count(model.head_parameters())}
    gated = cfg["model"].get("fusion") == "gated"
    if gated:
        modules["gate_mlp"] = count(model.gate.parameters()) if model.gate is not None else 0
        modules["aux_heads"] = count(model.aux_image.parameters()) + count(model.aux_text.parameters())

    def forward(m, b):
        out = m(b)
        return out["logits"] if isinstance(out, dict) else out

    def loss_fn(m, b, criterion):
        out = m(b)
        if isinstance(out, dict):
            lam = float(cfg["train"]["aux_weight"])
            return criterion(out["logits"], b["labels"]) + lam * (
                criterion(out["aux_image"], b["labels"]) + criterion(out["aux_text"], b["labels"]))
        return criterion(out, b["labels"])

    train_mode = lambda m: m.train(True)  # noqa: E731
    return model, head_stage, finetune_stage, groups, modules, forward, train_mode, True, loss_fn


def measure(name, built, loaders, device, steps):
    model, head_stage, finetune_stage, groups, modules, forward, train_mode, amp, *rest = built
    loss_fn = rest[0] if rest else None
    total = count(model.parameters())
    model.to(device)
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = nn.CrossEntropyLoss()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    train_mode(model)
    for step, batch in enumerate(loaders["train"]):
        if step >= steps:
            break
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = loss_fn(model, batch, criterion) if loss_fn else criterion(forward(model, batch), batch["labels"])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()
    train_peak = torch.cuda.max_memory_allocated()
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    with torch.no_grad():
        for step, batch in enumerate(loaders["test"]):
            if step >= steps:
                break
            batch = to_device(batch, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                forward(model, batch)
    torch.cuda.synchronize()
    eval_peak = torch.cuda.max_memory_allocated()
    model.cpu()
    del model
    torch.cuda.empty_cache()
    gib = 1024 ** 3
    row = {"model": name, "total_params": total, "trainable_params_epochs_1_2": head_stage,
           "trainable_params_epoch_3_on": finetune_stage, "modules": modules, "amp_fp16": amp,
           "train_peak_allocated_gib": round(train_peak / gib, 3),
           "eval_peak_allocated_gib": round(eval_peak / gib, 3)}
    print(row, flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--out", default="results/a3/report/compute.json")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the memory measurement")
    device = torch.device("cuda")
    concat = read_config("configs/a3_fusion.yaml")
    gated = read_config("configs/a3_fusion_gated.yaml", ["model.gate=vector", "train.aux_weight=0.3"])
    fixed = read_config("configs/a3_fusion_gated.yaml", ["model.gate=fixed", "train.aux_weight=0.3"])
    splits, _ = load_fusion_splits(concat)
    tokenizer = AutoTokenizer.from_pretrained(TEXT)
    seed_all(42)
    loaders = {"train": make_loader(concat, splits["train"], tokenizer, device, train=True),
               "test": make_loader(concat, splits["test"], tokenizer, device)}
    rows = []
    for name, factory in [("image_only_matched", image_family), ("text_only", text_family),
                          ("simple_fusion", lambda: fusion_family(concat)),
                          ("fixed_gate", lambda: fusion_family(fixed)),
                          ("gated_vector", lambda: fusion_family(gated))]:
        seed_all(42)
        rows.append(measure(name, factory(), loaders, device, args.steps))
    out = repo_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, {
        "protocol": (f"Fine-tuning stage (layer4 and/or last 2 DistilBERT blocks open). {args.steps} AdamW steps on "
                     "real training batches (batch 32, seed-42 shuffle) and the first test batches (batch 32) in eval "
                     "mode; torch.cuda.max_memory_allocated after reset. AMP fp16 for image-only and fusion, fp32 for "
                     "text-only, as in the training recipes. Pretrained initial weights, no checkpoint loaded."),
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": rows})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
