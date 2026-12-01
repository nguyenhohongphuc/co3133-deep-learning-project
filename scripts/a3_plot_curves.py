"""Vẽ đường cong train/val loss và val macro-F1 (seed 42) cho image-only matched, text-only, simple fusion CUDA và gated.

Chỉ đọc history đã lưu lúc train (không train lại):
    image-only matched  outputs/a3_image_matched_seed42/history.csv      (train_loss, val_loss, val_macro_f1)
    text-only           results/a3/text_only_seed42/log.csv               (train_loss, val_loss, val_f1)
    simple fusion CUDA  outputs/a3_fusion/concat_seed42_cuda/history.csv  (train_loss, val_loss, val_macro_f1)
    gated               outputs/a3_fusion/gated_vector_lam0.3_seed42/history.csv
Loss là cross-entropy của đầu ra chính; với gated, loss tối ưu (có thêm 2 đầu phụ) vẽ thêm bằng nét đứt.
    python -m scripts.a3_plot_curves
Ghi results/a3/curves/: curves_<model>.png, val_macro_f1_all.png, curves.md.
"""
from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.a3.data import repo_path

FREEZE_EPOCHS = 2
RUNS = [
    ("image_matched", "Image-only matched", "outputs/a3_image_matched_seed42/history.csv", "val_macro_f1"),
    ("text_only", "Text-only", "results/a3/text_only_seed42/log.csv", "val_f1"),
    ("simple_fusion_cuda", "Simple fusion (CUDA)", "outputs/a3_fusion/concat_seed42_cuda/history.csv", "val_macro_f1"),
    ("gated_vector", "Gated (vector, λ = 0.3)", "outputs/a3_fusion/gated_vector_lam0.3_seed42/history.csv", "val_macro_f1"),
]
COLORS = {"train": "#285F83", "val": "#DDA24E", "objective": "#7A7A7A"}


def read(path):
    with repo_path(path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in rows[0] if k not in ("stage",)}


def main():
    out = repo_path("results/a3/curves")
    out.mkdir(parents=True, exist_ok=True)
    md = ["## Đường cong train (seed 42)", "",
          "Tạo bởi `scripts/a3_plot_curves.py` từ history lưu lúc train. Vạch chấm dọc: hết giai đoạn chỉ train head "
          f"(sau epoch {FREEZE_EPOCHS}); vòng tròn đen: epoch có val macro-F1 cao nhất (checkpoint được chọn).", "",
          "| Model | Hình | Epoch đã chạy | Epoch tốt nhất (val macro-F1) | Val macro-F1 tốt nhất | Epoch val loss thấp nhất | Val loss thấp nhất | Val loss tại epoch tốt nhất | Train loss cuối |",
          "|---|---|---|---|---|---|---|---|---|"]
    fig_all, ax_all = plt.subplots(figsize=(7, 4))
    for key, label, path, f1 in RUNS:
        h = read(path)
        ep, f = h["epoch"], h[f1]
        best = max(range(len(f)), key=lambda i: f[i])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
        a1.plot(ep, h["train_loss"], "o-", color=COLORS["train"], label="train loss")
        a1.plot(ep, h["val_loss"], "o-", color=COLORS["val"], label="val loss")
        if "train_objective" in h:
            a1.plot(ep, h["train_objective"], "--", color=COLORS["objective"], label="train loss tối ưu (có đầu phụ)")
        a1.set(xlabel="Epoch", ylabel="Cross-entropy", title=f"{label}: loss")
        a2.plot(ep, f, "o-", color=COLORS["val"], label="val macro-F1")
        a2.plot([ep[best]], [f[best]], "o", color="black", markersize=9, fillstyle="none", label=f"tốt nhất (epoch {int(ep[best])})")
        a2.set(xlabel="Epoch", ylabel="Macro-F1", title=f"{label}: val macro-F1")
        for a in (a1, a2):
            a.axvline(FREEZE_EPOCHS + 0.5, color="#999999", linestyle=":", linewidth=1)
            a.legend(fontsize=8); a.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out / f"curves_{key}.png", dpi=150); plt.close(fig)
        ax_all.plot(ep, f, "o-", label=label, markersize=3)
        lo = min(range(len(ep)), key=lambda i: h["val_loss"][i])
        md.append(f"| {label} | `results/a3/curves/curves_{key}.png` | {len(ep)} | {int(ep[best])} | {f[best]:.4f} | "
                  f"{int(ep[lo])} | {h['val_loss'][lo]:.4f} | {h['val_loss'][best]:.4f} | {h['train_loss'][-1]:.4f} |")
    ax_all.axvline(FREEZE_EPOCHS + 0.5, color="#999999", linestyle=":", linewidth=1)
    ax_all.set(xlabel="Epoch", ylabel="Val macro-F1", title="Val macro-F1 theo epoch (seed 42)")
    ax_all.legend(fontsize=8); ax_all.grid(alpha=0.3)
    fig_all.tight_layout(); fig_all.savefig(out / "val_macro_f1_all.png", dpi=150); plt.close(fig_all)
    md += ["", "So sánh chung: `results/a3/curves/val_macro_f1_all.png`.", "",
           "Nhận xét: train loss giảm liên tục về gần 0. Val loss thấp nhất ngay sau khi mở fine-tune (epoch 3–4 với image-only "
           "matched, simple fusion và gated; epoch 7 với text-only) rồi tăng dần, trong khi val macro-F1 vẫn tăng nhẹ hoặc đi "
           "ngang. Tức là model ngày càng tự tin quá mức trên các item đoán sai (overfit theo loss) dù số item đoán đúng không "
           "giảm. Checkpoint được chọn theo val macro-F1 nên nằm sau điểm val loss thấp nhất; nếu chọn theo val loss thì sẽ dừng "
           "sớm hơn. Early stopping (patience 4) đã dừng image-only matched (epoch 9) và text-only (epoch 13); hai model fusion "
           "chạy đủ 15 epoch."]
    (out / "curves.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
