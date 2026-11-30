# Đo độ dài title theo token của DistilBERT để chọn max_length
# Chạy từ thư mục gốc repo: python -m scripts.a3_token_lengths [configs/a3_text_only.yaml]
# Thư mục split, tokenizer và thư mục kết quả lấy từ config text-only.
# --max-length là ngưỡng đang xét khi phân tích (mặc định 64, giá trị dùng cho bảng/hình đã nộp);
# max_length trong config (96) là giá trị được chọn sau phân tích này.

import argparse
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from transformers import AutoTokenizer

from src.a3.data import SPLITS, load_split

# ===== Cấu hình =====
parser = argparse.ArgumentParser(description="Đo độ dài title theo token để chọn max_length")
parser.add_argument("config", nargs="?", default="configs/a3_text_only.yaml")
parser.add_argument("--max-length", type=int, default=64, help="Ngưỡng max_length đang xét")
parser.add_argument("--out-dir", help="Mặc định: output_dir trong config (results/a3)")
args = parser.parse_args()
with open(args.config, encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
SPLIT_DIR = cfg["data"]["dir"]  # thư mục chứa train.csv, validation.csv, test.csv
MAX_LENGTH = args.max_length
OUT_DIR = args.out_dir or cfg["output_dir"]

os.makedirs(OUT_DIR + "/tables", exist_ok=True)
os.makedirs(OUT_DIR + "/figures", exist_ok=True)

tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])

# ===== Đọc dữ liệu (load_split kiểm tra split) và đếm token =====
splits = load_split(SPLIT_DIR)
data = {}
for name in SPLITS:
    df = pd.DataFrame(splits[name])
    df["title"] = df["title"].fillna("")

    # không truncation, để thấy được cả title dài hơn MAX_LENGTH
    df["ids"] = tok(list(df["title"]))["input_ids"]
    df["n_tokens"] = df["ids"].apply(len)            # đã gồm [CLS] và [SEP]
    df["n_words"] = df["title"].apply(lambda s: len(s.split()))
    df["has_unk"] = df["ids"].apply(lambda ids: tok.unk_token_id in ids)

    data[name] = df
    print(name, ":", len(df), "dòng")

# ===== Bảng thống kê =====
rows = []
for name, df in data.items():
    n = df["n_tokens"]
    rows.append({
        "split": name,
        "n": len(df),
        "min": n.min(),
        "median": n.median(),
        "p95": n.quantile(0.95),
        "p99": n.quantile(0.99),
        "max": n.max(),
        "token_per_word": round((n - 2).sum() / df["n_words"].sum(), 2),
        "%unk": round(df["has_unk"].mean() * 100, 2),
        "%>32": round((n > 32).mean() * 100, 2),
        "%>48": round((n > 48).mean() * 100, 2),
        "%>64": round((n > 64).mean() * 100, 2),
        "%>96": round((n > 96).mean() * 100, 2),
    })

table = pd.DataFrame(rows)
print(table)
table.to_csv(OUT_DIR + "/tables/a3_token_lengths.csv", index=False)

# ===== Xem phần bị mất của 5 title dài nhất (train) =====
train = data["train"]
print("\n--- 5 title dài nhất ---")
for _, row in train.sort_values("n_tokens", ascending=False).head(5).iterrows():
    print(row["n_tokens"], "tokens:", row["title"])
    if row["n_tokens"] > MAX_LENGTH:
        # giữ [CLS] + 62 token đầu + [SEP], phần còn lại bị bỏ
        print("   bị mất:", tok.decode(row["ids"][MAX_LENGTH - 1:-1]))

# ===== Title có [UNK] và từ lạ =====
print("\n--- Title có [UNK] ---")
for _, row in train[train["has_unk"]].head(5).iterrows():
    print(row["title"])
    print("  ", tok.convert_ids_to_tokens(row["ids"]))

print("\n--- Từ lạ ---")
for w in ["kattokyu", "howaitogo", "FL/209/BGE"]:
    print(w, "->", tok.tokenize(w))

# ===== Histogram =====
plt.hist(train["n_tokens"], bins=50)
plt.axvline(MAX_LENGTH, color="red", linestyle="--", label=f"max_length = {MAX_LENGTH}")
plt.xlabel("Số token / title")
plt.ylabel("Số title")
plt.title("Độ dài token của title (train)")
plt.legend()
plt.savefig(OUT_DIR + "/figures/a3_token_lengths.png", dpi=150)
print("\nĐã lưu kết quả vào", OUT_DIR)