# Train model TEXT-ONLY (DistilBERT + mean pooling + head) cho A3
# Chạy từ thư mục gốc repo:
#   python -m scripts.a3_train_text configs/a3_text_only.yaml
# Script này chỉ train và chọn checkpoint theo val macro-F1. Đánh giá (kể cả test) chạy riêng:
#   python -m scripts.a3_evaluate_text results/a3/text_only_seed42/best.pt --split test

import argparse
import shutil
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from src.a3.data import (NUM_CLASSES, ABODataset, TextCollator, class_names, load_labels, load_split,
                         split_fingerprint)
from src.a3.engine import (choose_device, classification_metrics, confusion_matrix, save_checkpoint,
                           seed_all, seed_worker, to_device, write_csv, write_json)
from src.a3.models.text_only import TextClassifier

EVAL_BATCH_SIZE = 128   # batch khi chạy validation/test (không ảnh hưởng kết quả, chỉ tốc độ)


def read_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_loader(rows, collate, *, shuffle=False, batch_size=EVAL_BATCH_SIZE):
    # text-only: load_images=False để không mở file ảnh.
    # Không truyền generator: train vẫn xáo trộn bằng RNG chung của torch như trước refactor.
    ds = ABODataset(rows, load_images=False)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, worker_init_fn=seed_worker)


@torch.no_grad()
def predict(model, loader, device, *, with_embeddings=False):
    """Chạy model ở chế độ eval. Trả về logits [N,12], labels [N], ids, và embedding [N,768] nếu cần."""
    model.eval()
    embs, logits_all, labels, ids = [], [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        h = model.encoder(batch["input_ids"], batch["attention_mask"])   # [B, 768]
        logits = model.head(h)                                           # [B, 12]
        if with_embeddings:
            embs.append(h.cpu())
        logits_all.append(logits.cpu())
        labels.append(batch["labels"].cpu())
        ids += batch["item_id"]
    out = {"logits": torch.cat(logits_all), "labels": torch.cat(labels), "ids": ids}
    if with_embeddings:
        out["emb"] = torch.cat(embs)
    return out


def train(config_path, *, output_dir=None, device_name="auto"):
    cfg = read_config(config_path)
    seed = cfg["seed"]
    tr = cfg["train"]
    model_name, revision = cfg["model"]["name"], cfg["model"]["revision"]

    out_dir = Path(output_dir or f"{cfg['output_dir']}/text_only_seed{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, out_dir / "config.yaml")   # lưu kèm config để biết kết quả này chạy bằng cấu hình nào
    ckpt = out_dir / "best.pt"

    seed_all(seed)
    device = choose_device(device_name)

    # ===== Dữ liệu: dùng data.py chung của nhóm =====
    splits = load_split(cfg["data"]["dir"])          # tự kiểm tra số dòng, nhãn, leakage
    labels = load_labels(cfg["data"]["dir"])
    fingerprint = split_fingerprint(cfg["data"]["dir"])
    print({k: len(v) for k, v in splits.items()}, "| classes:", class_names(splits))

    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    collate = TextCollator(tok, max_length=cfg["data"]["max_length"])
    train_loader = make_loader(splits["train"], collate, shuffle=True, batch_size=tr["batch_size"])
    val_loader = make_loader(splits["validation"], collate)

    # ===== Model, optimizer =====
    model = TextClassifier(model_name, num_classes=NUM_CLASSES,
                           dropout=cfg["model"]["dropout"], revision=revision).to(device)
    model.freeze_encoder()

    # 2 nhóm lr: các layer cuối của encoder và head.
    # Lúc encoder còn freeze thì không có gradient, AdamW tự bỏ qua nhóm đó.
    last_layers = model.encoder.bert.transformer.layer[-tr["unfreeze_last"]:]
    optimizer = torch.optim.AdamW([
        {"params": last_layers.parameters(), "lr": float(tr["lr_encoder"])},
        {"params": model.head.parameters(), "lr": float(tr["lr_head"])},
    ], weight_decay=tr["weight_decay"])
    scheduler = get_cosine_schedule_with_warmup(optimizer, 0, tr["epochs"] * len(train_loader))
    loss_fn = torch.nn.CrossEntropyLoss()

    # ===== Train =====
    best_f1, best_epoch, bad = -1, 0, 0
    log = []
    start = time.time()

    for epoch in range(1, tr["epochs"] + 1):
        if epoch == tr["freeze_epochs"] + 1:
            model.unfreeze_last(tr["unfreeze_last"])
            print(f"-> Mở {tr['unfreeze_last']} layer cuối của encoder")

        model.train()
        total_loss = 0
        for batch in train_loader:
            batch = to_device(batch, device)
            loss = loss_fn(model(batch), batch["labels"])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        val = predict(model, val_loader, device)
        metrics = classification_metrics(confusion_matrix(val["labels"], val["logits"].argmax(1), NUM_CLASSES))
        val_loss = loss_fn(val["logits"], val["labels"]).item()
        train_loss = total_loss / len(train_loader)
        log.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                    "val_acc": metrics["accuracy"], "val_f1": metrics["macro_f1"]})
        print(f"epoch {epoch:2d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} "
              f"| val_acc {metrics['accuracy']:.4f} | val_f1 {metrics['macro_f1']:.4f}")

        # lưu checkpoint theo val macro-F1, early stopping
        if metrics["macro_f1"] > best_f1:
            best_f1, best_epoch, bad = metrics["macro_f1"], epoch, 0
            save_checkpoint(ckpt, {"model": model.state_dict(), "config": cfg, "labels": labels,
                                   "fingerprint": fingerprint, "epoch": epoch, "best_val_f1": best_f1})
        else:
            bad += 1
            if bad >= tr["patience"]:
                print(f"Dừng sớm ở epoch {epoch}, tốt nhất là epoch {best_epoch}")
                break

    summary = {"seed": seed, "best_epoch": best_epoch, "best_val_f1": best_f1, "epochs_completed": len(log),
               "params": sum(p.numel() for p in model.parameters()),
               "train_time_s": round(time.time() - start, 1)}
    write_csv(out_dir / "log.csv", log)
    write_json(out_dir / "training_summary.json", summary)
    print(summary)
    print(f"Checkpoint: {ckpt}\nĐánh giá: python -m scripts.a3_evaluate_text {ckpt} --split validation|test")
    return out_dir


def main():
    parser = argparse.ArgumentParser(description="Train text-only (DistilBERT) cho A3")
    parser.add_argument("config", nargs="?", default="configs/a3_text_only.yaml")
    parser.add_argument("--output-dir", help="Mặc định: <output_dir trong config>/text_only_seed<seed>")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0 hoặc mps")
    args = parser.parse_args()
    train(args.config, output_dir=args.output_dir, device_name=args.device)


if __name__ == "__main__":
    main()
