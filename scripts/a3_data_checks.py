"""Kiểm tra dữ liệu A3 cho báo cáo: leakage giữa các split, vùng xám pHash, độ nhạy của kết quả, thiếu modality.

Chỉ đọc file split (data/processed/abo), ảnh và dự đoán test đã lưu; không train, không chạy model.
    python -m scripts.a3_data_checks
Ghi vào results/a3/leakage/:
    leakage.json, exact_overlap.csv     trùng lặp chính xác giữa các cặp split (phải bằng 0)
    near_items.csv                      item val/test có ảnh train cách <= NEAR bit pHash (vùng xám)
    pair_<k>.png, pairs.png             ví dụ cặp ảnh train / val-test gần nhau
    sensitivity.csv                     accuracy, macro-F1 trên test đầy đủ và khi bỏ các item vùng xám
    leakage.md                          đoạn tóm tắt để đưa vào FINAL_SUMMARY.md
và results/a3/data_checks/missing_modality.{csv,md}: thiếu ảnh / thiếu title / title rỗng theo split.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from src.a3.data import load_labels, repo_path
from src.a3.engine import classification_metrics, confusion_matrix, write_csv, write_json

SPLITS = ("train", "validation", "test")
GROUP_RADIUS = 4          # bán kính pHash khi gộp nhóm (scripts/a3_prepare_abo.py --phash-distance)
NEAR = 6                  # ngưỡng vùng xám dùng để kiểm tra độ nhạy
EXACT_COLUMNS = ("item_id", "image_id", "group_id", "phash", "image_sha256", "pixel_sha256", "image_path")
SEEDS = (42, 43, 44)


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def popcount(x):
    x = x.copy()
    count = np.zeros(x.shape, np.uint8)
    for _ in range(64):
        count += (x & np.uint64(1)).astype(np.uint8)
        x >>= np.uint64(1)
    return count


def norm_title(t):
    return " ".join(t.casefold().split())


# ----- dự đoán test của từng model -----
def text_seed42():
    ids = read_rows(repo_path("results/a3/text_only_seed42/ids_test.csv"))
    logits = np.load(repo_path("results/a3/text_only_seed42/text_logits_test.npy"))
    return {r["item_id"]: (int(r["label"]), int(p)) for r, p in zip(ids, logits.argmax(1))}


def from_csv(path):
    return {r["item_id"]: (int(r["label"]), int(r["prediction"])) for r in read_rows(repo_path(path))}


MODELS = {
    "Image-only matched": lambda s: from_csv(f"outputs/a3_image_matched_seed{s}/test_predictions.csv"),
    "Text-only": lambda s: text_seed42() if s == 42 else
        from_csv(f"outputs/a3_text_only_seed{s}/evaluation_best_test/predictions.csv"),
    "Simple fusion (CUDA)": lambda s: from_csv(f"outputs/a3_fusion/concat_seed{s}_cuda/evaluation_best_test/predictions.csv"),
    "Gated (vector, λ = 0.3)": lambda s: from_csv(
        f"outputs/a3_fusion/gated_vector_lam0.3_seed{s}/evaluation_best_test/predictions.csv"),
}


def scores(pred, keep):
    pairs = [pred[i] for i in keep]
    m = classification_metrics(confusion_matrix([p[0] for p in pairs], [p[1] for p in pairs], 12))
    return m["accuracy"], m["macro_f1"]


def mean_std(values):
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}"


def pair_figure(path, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    import textwrap
    fig, axes = plt.subplots(len(pairs), 2, figsize=(8, 3.6 * len(pairs)))
    axes = np.atleast_2d(axes)
    for row, p in zip(axes, pairs):
        for ax, side in zip(row, ("train", "eval")):
            ax.imshow(Image.open(repo_path(p[f"{side}_image_path"])).convert("RGB"))
            ax.set_xticks([]); ax.set_yticks([])
            split = "train" if side == "train" else p["eval_split"]
            ax.set_title(f"{split} · {p[f'{side}_class']}\n" + "\n".join(textwrap.wrap(p[f"{side}_title"], 42)[:3]),
                         fontsize=8)
        row[0].set_ylabel(f"pHash cách {p['distance']} bit", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-dir", default="data/processed/abo")
    ap.add_argument("--image-root", default=".")
    args = ap.parse_args()
    out, mout = repo_path("results/a3/leakage"), repo_path("results/a3/data_checks")
    out.mkdir(parents=True, exist_ok=True); mout.mkdir(parents=True, exist_ok=True)
    data = {s: read_rows(repo_path(args.split_dir) / f"{s}.csv") for s in SPLITS}
    labels = load_labels(repo_path(args.split_dir))

    # 1. trùng lặp chính xác
    exact = []
    for col in EXACT_COLUMNS + ("title_normalized",):
        get = (lambda r: norm_title(r["title"])) if col == "title_normalized" else (lambda r, c=col: r[c])
        row = {"column": col}
        for a, b in itertools.combinations(SPLITS, 2):
            row[f"{a}∩{b}"] = len({get(r) for r in data[a]} & {get(r) for r in data[b]})
        exact.append(row)
    write_csv(out / "exact_overlap.csv", exact)
    leak = [r for r in exact if any(v for k, v in r.items() if k != "column")]
    if leak:
        raise SystemExit(f"CÓ LEAKAGE chính xác: {leak}")

    # 2. vùng xám pHash
    hashes = {s: np.array([int(r["phash"], 16) for r in data[s]], dtype=np.uint64) for s in SPLITS}
    min_dist, near_rows = {}, []
    for a, b in itertools.combinations(SPLITS, 2):
        dist = popcount(hashes[a][:, None] ^ hashes[b][None, :])
        min_dist[f"{a}–{b}"] = {"min": int(dist.min()), f"pairs<={GROUP_RADIUS}": int((dist <= GROUP_RADIUS).sum()),
                                f"pairs<={NEAR}": int((dist <= NEAR).sum())}
        if a == "train":
            nearest = dist.argmin(0)
            for j, r in enumerate(data[b]):
                i = int(nearest[j]); d = int(dist[i, j])
                if d <= NEAR:
                    t = data["train"][i]
                    near_rows.append({"eval_split": b, "item_id": r["item_id"], "distance": d,
                                      "eval_class": r["product_type"], "train_item_id": t["item_id"],
                                      "train_class": t["product_type"], "same_class": r["product_type"] == t["product_type"],
                                      "same_brand": bool(r["brand"]) and r["brand"] == t["brand"],
                                      "eval_title": r["title"], "train_title": t["title"],
                                      "eval_image_path": r["image_path"], "train_image_path": t["image_path"]})
    write_csv(out / "near_items.csv", near_rows)
    near = {s: [r for r in near_rows if r["eval_split"] == s] for s in ("validation", "test")}
    groups = {s: len({r["group_id"] for r in data[s]}) for s in SPLITS}

    # 3. ví dụ cặp ảnh (cặp gần nhất của mỗi item; thêm cặp mặt dây chuyền Peridot/Citrine)
    all_pairs = []
    for b in ("validation", "test"):
        dist = popcount(hashes["train"][:, None] ^ hashes[b][None, :])
        for i, j in zip(*np.where(dist <= NEAR)):
            t, r = data["train"][i], data[b][j]
            all_pairs.append({"eval_split": b, "distance": int(dist[i, j]), "train_title": t["title"], "eval_title": r["title"],
                              "train_class": t["product_type"], "eval_class": r["product_type"],
                              "train_image_path": t["image_path"], "eval_image_path": r["image_path"]})
    def pick(rule):
        return next((p for p in all_pairs if rule(p)), None)
    examples = [
        ("variant_pendant_peridot_citrine", pick(lambda p: p["train_class"] == p["eval_class"] == "FINENECKLACEBRACELETANKLET"
                                                 and (("Peridot" in p["train_title"] and "Citrine" in p["eval_title"])
                                                      or ("Citrine" in p["train_title"] and "Peridot" in p["eval_title"])))),
        ("variant_earring_peridot_citrine", pick(lambda p: p["train_class"] == p["eval_class"] == "FINEEARRING"
                                                 and (("Peridot" in p["train_title"] and "Citrine" in p["eval_title"])
                                                      or ("Citrine" in p["train_title"] and "Peridot" in p["eval_title"])))),
        ("same_brand_laptop_bag", pick(lambda p: "Laptop" in p["train_title"] and "Laptop" in p["eval_title"])),
        ("same_style_boots", pick(lambda p: p["train_class"] == p["eval_class"] == "BOOT" and "find." in p["train_title"]
                                  and "find." in p["eval_title"])),
    ]
    examples = [(k, p) for k, p in examples if p]
    for k, p in examples:
        pair_figure(out / f"pair_{k}.png", [p])
    pair_figure(out / "pairs.png", [p for _, p in examples])

    # 4. độ nhạy: bỏ các item test thuộc vùng xám
    near_test = {r["item_id"] for r in near["test"]}
    test_ids = [r["item_id"] for r in data["test"]]
    keep = [i for i in test_ids if i not in near_test]
    sens = []
    for model, get in MODELS.items():
        for s in SEEDS:
            pred = get(s)
            if set(pred) != set(test_ids):
                raise SystemExit(f"{model} seed {s}: item_id dự đoán không khớp tập test")
            (fa, ff), (ka, kf) = scores(pred, test_ids), scores(pred, keep)
            sens.append({"model": model, "seed": s, "full_accuracy": fa, "full_macro_f1": ff,
                         "without_near_accuracy": ka, "without_near_macro_f1": kf, "n_full": len(test_ids), "n_kept": len(keep)})
    write_csv(out / "sensitivity.csv", sens)

    def agg(model, key):
        return [r[key] for r in sens if r["model"] == model]
    ranking = {k: sorted(MODELS, key=lambda m: -statistics.mean(agg(m, k))) for k in ("full_macro_f1", "without_near_macro_f1")}
    fusion_vs = {}
    for k in ("full_macro_f1", "without_near_macro_f1"):
        f = dict(zip(SEEDS, agg("Simple fusion (CUDA)", k)))
        fusion_vs[k] = {m: all(f[s] > v for s, v in zip(SEEDS, agg(m, k))) for m in ("Image-only matched", "Text-only")}

    # 5. thiếu modality theo split
    root = repo_path(args.image_root)
    miss = []
    for s in SPLITS:
        n = len(data[s])
        no_img = sum(not (root / r["image_path"]).is_file() for r in data[s])
        no_title = sum(r.get("title") is None for r in data[s])
        empty = sum(r.get("title") is not None and not r["title"].strip() for r in data[s])
        miss.append({"split": s, "items": n, "missing_image": no_img, "missing_image_pct": 100 * no_img / n,
                     "missing_title": no_title, "missing_title_pct": 100 * no_title / n,
                     "empty_title": empty, "empty_title_pct": 100 * empty / n})
    write_csv(mout / "missing_modality.csv", miss)
    excluded = Counter(r["reason"] for r in read_rows(repo_path(args.split_dir) / "excluded.csv"))
    modality_reasons = ("missing_english_title", "empty_or_invalid_title", "missing_main_image_id",
                        "image_id_missing_from_archive_metadata", "corrupt_or_unreadable_image", "image_short_side_below_32px")
    mlines = ["## Thiếu modality theo split", "",
              "Tạo bởi `scripts/a3_data_checks.py` từ `data/processed/abo/{train,validation,test}.csv` (ảnh kiểm tra tồn tại trên đĩa).", "",
              "| Split | Số item | Thiếu ảnh | Thiếu title | Title rỗng |", "|---|---|---|---|---|",
              *[f"| {r['split']} | {r['items']} | {r['missing_image']} ({r['missing_image_pct']:.2f}%) | "
                f"{r['missing_title']} ({r['missing_title_pct']:.2f}%) | {r['empty_title']} ({r['empty_title_pct']:.2f}%) |" for r in miss],
              "", "Cả ba split không có item nào thiếu modality, vì bước làm sạch (`scripts/a3_prepare_abo.py`) đã loại các bản ghi "
              "thiếu ảnh hoặc title **trước khi** chia split. Số bản ghi bị loại vì lý do liên quan tới modality, tính trên toàn bộ "
              f"{147702:,} bản ghi listing gốc (mọi loại sản phẩm, chưa lọc 12 lớp; `data/processed/abo/excluded.csv`):", "",
              "| Lý do loại | Số bản ghi |", "|---|---|",
              *[f"| `{k}` | {excluded.get(k, 0):,} |" for k in modality_reasons],
              "", "Vì vậy mô hình không được kiểm tra với trường hợp thiếu một modality lúc suy luận; ablation che modality "
              "(`results/a3/ablation*`) là cách gần nhất để ước lượng hành vi đó."]
    (mout / "missing_modality.md").write_text("\n".join(mlines) + "\n", encoding="utf-8")

    # 6. tóm tắt
    nt, nv = near["test"], near["validation"]
    same = lambda rows: 100 * sum(r["same_class"] for r in rows) / len(rows) if rows else 0.0
    write_json(out / "leakage.json", {"split_unit": "group_id", "groups": groups, "exact_overlap": exact,
                                      "phash_min_distance": min_dist, "group_radius": GROUP_RADIUS, "near_threshold": NEAR,
                                      "near_items": {"validation": len(nv), "test": len(nt)},
                                      "near_same_class_pct": {"validation": same(nv), "test": same(nt)},
                                      "examples": [k for k, _ in examples], "ranking": ranking, "fusion_beats_all_seeds": fusion_vs})
    md = ["## Kiểm tra leakage", "",
          "Tạo bởi `scripts/a3_data_checks.py`; số liệu chi tiết trong `results/a3/leakage/`.", "",
          f"**Đơn vị chia split: nhóm (`group_id`), không phải item.** `scripts/a3_prepare_abo.py` nối hai item vào cùng một "
          "nhóm (lấy bao đóng bắc cầu) nếu chúng có chung một trong 5 thứ sau, rồi đưa cả nhóm vào cùng một split:",
          "1. `image_id` của ảnh chính;", "2. hash điểm ảnh sau khi giải mã (`pixel_sha256`);",
          "3. title giống hệt sau khi chuẩn hoá (không phân biệt hoa thường);",
          "4. cùng brand và model_number (model_number dài ít nhất 5 ký tự, bỏ các giá trị như \"default\", \"unknown\");",
          f"5. pHash cách nhau ≤ {GROUP_RADIUS} bit (Hamming).", "",
          f"Số nhóm: train {groups['train']:,}, validation {groups['validation']:,}, test {groups['test']:,}.", "",
          "**Trùng lặp chính xác giữa các split** (số giá trị xuất hiện ở cả hai split):", "",
          "| Cột | train ∩ validation | train ∩ test | validation ∩ test |", "|---|---|---|---|",
          *[f"| `{r['column']}` | {r['train∩validation']} | {r['train∩test']} | {r['validation∩test']} |" for r in exact],
          "", "Tất cả bằng 0: không có leakage theo các quy tắc gộp nhóm.", "",
          "**Vùng xám (ảnh gần giống nhưng ngoài ngưỡng gộp nhóm).** Khoảng cách pHash nhỏ nhất giữa hai split:", "",
          "| Cặp split | Khoảng cách nhỏ nhất (bit) | Số cặp ≤ 4 bit | Số cặp ≤ 6 bit |", "|---|---|---|---|",
          *[f"| {k} | {v['min']} | {v[f'pairs<={GROUP_RADIUS}']} | {v[f'pairs<={NEAR}']} |" for k, v in min_dist.items()],
          "", f"- {len(nt)} item test ({100 * len(nt) / len(data['test']):.1f}%) và {len(nv)} item validation "
          f"({100 * len(nv) / len(data['validation']):.1f}%) có ít nhất một ảnh train cách ≤ {NEAR} bit.",
          f"- Ảnh train gần nhất cùng lớp với item đó: {same(nt):.1f}% (test), {same(nv):.1f}% (validation).",
          "- Xem bằng mắt: phần lớn là **sản phẩm khác nhau nhưng chụp cùng kiểu** (nền trắng, cùng góc, cùng brand); một số là "
          "**biến thể của cùng một mẫu** (ví dụ mặt dây chuyền và hoa tai cùng mẫu, chỉ khác màu đá Peridot / Citrine). Ví dụ: "
          + ", ".join(f"`results/a3/leakage/pair_{k}.png`" for k, _ in examples) + " (gộp: `results/a3/leakage/pairs.png`).", "",
          f"**Kiểm tra độ nhạy:** bỏ {len(nt)} item test vùng xám (còn {len(keep)} item), tính lại trên dự đoán test đã lưu "
          "(3 seed, mean ± std):", "",
          "| Model | Accuracy (đủ test) | Accuracy (bỏ vùng xám) | Macro-F1 (đủ test) | Macro-F1 (bỏ vùng xám) | Δ macro-F1 |",
          "|---|---|---|---|---|---|"]
    for m in MODELS:
        d = [b - a for a, b in zip(agg(m, "full_macro_f1"), agg(m, "without_near_macro_f1"))]
        md.append(f"| {m} | {mean_std(agg(m, 'full_accuracy'))} | {mean_std(agg(m, 'without_near_accuracy'))} | "
                  f"{mean_std(agg(m, 'full_macro_f1'))} | {mean_std(agg(m, 'without_near_macro_f1'))} | "
                  f"{statistics.mean(d) * 100:+.2f} điểm |")
    same_rank = ranking["full_macro_f1"] == ranking["without_near_macro_f1"]
    md += ["", f"Thứ tự theo macro-F1 trung bình — đủ test: {' > '.join(ranking['full_macro_f1'])}; bỏ vùng xám: "
           f"{' > '.join(ranking['without_near_macro_f1'])}. "
           f"Simple fusion hơn text-only ở cả 3 seed: {'có' if fusion_vs['full_macro_f1']['Text-only'] else 'không'} (đủ test), "
           f"{'có' if fusion_vs['without_near_macro_f1']['Text-only'] else 'không'} (bỏ vùng xám); hơn image-only matched ở cả 3 seed: "
           f"{'có' if fusion_vs['full_macro_f1']['Image-only matched'] else 'không'} / "
           f"{'có' if fusion_vs['without_near_macro_f1']['Image-only matched'] else 'không'}.", "",
           f"**Kết luận:** {'thứ tự các model không đổi' if same_rank else 'THỨ TỰ CÁC MODEL THAY ĐỔI'} khi bỏ vùng xám, nên "
           f"{'kết luận chính không thay đổi' if same_rank else 'cần xem lại kết luận chính'}. Đây là hạn chế cần nêu: test có một "
           "ít ảnh gần giống ảnh train, chủ yếu ảnh hưởng tới model dùng ảnh."]
    (out / "leakage.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md)); print(); print("\n".join(mlines))


if __name__ == "__main__":
    main()
