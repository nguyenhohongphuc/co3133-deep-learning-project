"""A3 report: one training batch after preprocessing (handbook Section 3.1, "one example batch").

Builds the fusion training loader exactly as scripts/a3_train_fusion.py does (seed 42, batch 32, training
augmentation, DistilBERT tokenizer, max_length 96) and saves the first batch: a grid of the first 8 images
(de-normalised for display), their labels and titles, the token count of each title, and the tensor shapes.

    python -m scripts.a3_report_batch
Outputs: results/a3/figures/a3_example_batch.{pdf,png}, results/a3/report/example_batch.json
"""
from __future__ import annotations

import json
import os
import textwrap

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from src.a3.data import IMAGENET_MEAN, IMAGENET_STD, repo_path  # noqa: E402
from src.a3.engine import seed_all  # noqa: E402
from src.a3.fusion_engine import load_fusion_splits, make_loader, read_config  # noqa: E402

SHOW = 8


def main():
    cfg = read_config("configs/a3_fusion.yaml")
    seed_all(cfg["seed"])
    splits, labels = load_fusion_splits(cfg)
    names = {v: k for k, v in labels.items()}
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    loader = make_loader(cfg, splits["train"], tokenizer, torch.device("cpu"), train=True)
    batch = next(iter(loader))
    titles = {r["item_id"]: r["title"] for r in splits["train"]}
    shapes = {k: list(v.shape) for k, v in batch.items() if torch.is_tensor(v)}
    lengths = batch["attention_mask"].sum(1).tolist()
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.6))
    for i, ax in enumerate(axes.flat):
        img = (batch["images"][i] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        item = batch["item_id"][i]
        title = "\n".join(textwrap.wrap(titles[item], 30)[:2])
        ax.set_title(f"{names[int(batch['labels'][i])].replace('FINENECKLACEBRACELETANKLET', 'FINENECKLACE...')} | {lengths[i]} tokens\n{title}", fontsize=6.3, loc="left")
    fig.suptitle(f"First training batch (seed 42): images {shapes['images']}, "
                 f"input_ids {shapes['input_ids']}, labels {shapes['labels']}", fontsize=8)
    fig.tight_layout()
    out = repo_path("results/a3/figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "a3_example_batch.pdf", bbox_inches="tight")
    fig.savefig(out / "a3_example_batch.png", dpi=200, bbox_inches="tight")
    first = batch["input_ids"][0][: lengths[0]].tolist()
    info = {"shapes": shapes, "dtypes": {k: str(v.dtype) for k, v in batch.items() if torch.is_tensor(v)},
            "token_lengths": lengths, "item_ids": batch["item_id"],
            "image_value_range_normalised": [float(batch["images"].min()), float(batch["images"].max())],
            "example_title": titles[batch["item_id"][0]], "example_input_ids": first,
            "example_tokens": tokenizer.convert_ids_to_tokens(first)}
    path = repo_path("results/a3/report/example_batch.json")
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("shapes", "dtypes", "image_value_range_normalised")}, indent=1))
    print(info["example_title"], info["example_tokens"])


if __name__ == "__main__":
    main()
