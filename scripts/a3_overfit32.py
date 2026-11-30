# Kiểm tra bug: model phải học thuộc được 32 mẫu (loss -> ~0, acc -> 100%)
# Chạy từ thư mục gốc repo: python -m scripts.a3_overfit32 [configs/a3_text_only.yaml]
# Thư mục dữ liệu, tên model, revision, max_length và seed lấy từ config text-only.

import argparse

import pandas as pd
import torch
import yaml
from transformers import AutoTokenizer

from src.a3.data import load_labels, load_split
from src.a3.models.text_only import TextClassifier

N_SAMPLES, LR, STEPS = 32, 1e-4, 100   # thông số riêng của phép thử overfit

parser = argparse.ArgumentParser(description="Overfit 32 mẫu train để bắt bug của text-only")
parser.add_argument("config", nargs="?", default="configs/a3_text_only.yaml")
args = parser.parse_args()
with open(args.config, encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
MODEL_NAME, REVISION = cfg["model"]["name"], cfg["model"]["revision"]
DATA_DIR = cfg["data"]["dir"]
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(cfg["seed"])

# 1. Lấy 32 mẫu train (load_split kiểm tra split trước khi dùng)
df = pd.DataFrame(load_split(DATA_DIR)["train"]).sample(N_SAMPLES, random_state=cfg["seed"])
num_classes = len(load_labels(DATA_DIR))
print("Số lớp:", num_classes, "| nhãn trong 32 mẫu:", sorted(df["label"].unique()))

# 2. Tokenize thành 1 batch
tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=REVISION)
batch = tok(list(df["title"]), padding=True, truncation=True, max_length=cfg["data"]["max_length"],
            return_tensors="pt")
batch = {k: v.to(device) for k, v in batch.items()}
labels = torch.tensor(df["label"].values, dtype=torch.long, device=device)

# 3. Model: train hết, không freeze
model = TextClassifier(MODEL_NAME, num_classes=num_classes, revision=REVISION).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
loss_fn = torch.nn.CrossEntropyLoss()

# 4. Lặp 100 bước trên đúng 32 mẫu đó
model.train()
for step in range(1, STEPS + 1):
    logits = model(batch)                  # [32, num_classes]
    loss = loss_fn(logits, labels)         # không softmax trước CrossEntropyLoss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 10 == 0:
        acc = (logits.argmax(dim=1) == labels).float().mean().item()
        print(f"step {step:3d} | loss {loss.item():.4f} | acc {acc:.2%}")
