"""Phân tích hai modality bổ trợ / mâu thuẫn nhau và error analysis cho A3, từ dự đoán test ĐÃ LƯU.

Không train, không chạy model: chỉ đọc dự đoán test của image-only, text-only và simple fusion (theo item_id),
ghép với split test (title, ảnh, nhãn) rồi đếm. Đây là phân tích sau khi đã chốt cấu hình (post-hoc trên test),
không dùng để chọn model.

Chạy từ thư mục gốc repo:
    python -m scripts.a3_modality_analysis
Ghi vào results/a3/analysis/ (đổi bằng --out):
    summary.md, summary.json          số liệu chính để đưa vào báo cáo / slide
    items.csv                         mỗi item test một dòng: nhãn, dự đoán + độ tự tin của 3 model, nhóm
    agreement.csv                     8 tổ hợp đúng/sai (ảnh, title, fusion)
    per_class.csv                     theo lớp: accuracy, F1 của 3 model, số item fusion sửa được / làm hỏng
    confusions.csv                    các cặp nhầm lẫn thường gặp của từng model
    fusion_errors.csv                 lỗi của fusion, xếp vào nhóm lỗi
    examples_<nhóm>.csv, examples_<nhóm>.png   ví dụ định tính cho từng nhóm
"""
from __future__ import annotations

import argparse
import csv
import json
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from src.a3.data import load_labels, load_split, repo_path
from src.a3.engine import classification_metrics, confusion_matrix, write_csv, write_json

K = 12
# Nhóm theo (ảnh đúng?, title đúng?, fusion đúng?)
GROUPS = {
    (True, True, True): "both_correct",
    (True, True, False): "both_correct_fusion_wrong",
    (True, False, True): "image_rescue",       # chỉ ảnh đúng, fusion đúng theo ảnh
    (True, False, False): "image_right_fusion_wrong",
    (False, True, True): "text_rescue",        # chỉ title đúng, fusion đúng theo title
    (False, True, False): "text_right_fusion_wrong",
    (False, False, True): "fusion_only",       # cả hai đơn modality sai, fusion đúng
    (False, False, False): "all_wrong",
}
GROUP_VI = {
    "both_correct": "Cả ảnh và title đúng, fusion đúng",
    "both_correct_fusion_wrong": "Cả ảnh và title đúng, fusion sai",
    "image_rescue": "Bổ trợ: chỉ ảnh đúng, fusion đúng",
    "image_right_fusion_wrong": "Mâu thuẫn: chỉ ảnh đúng, fusion sai",
    "text_rescue": "Bổ trợ: chỉ title đúng, fusion đúng",
    "text_right_fusion_wrong": "Mâu thuẫn: chỉ title đúng, fusion sai",
    "fusion_only": "Cả ảnh và title sai, fusion đúng",
    "all_wrong": "Cả ba đều sai",
}
EXAMPLE_GROUPS = ("image_rescue", "text_rescue", "fusion_only", "image_right_fusion_wrong",
                  "text_right_fusion_wrong", "all_wrong")


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_alignment(name, preds, test):
    if set(preds) != set(test):
        raise ValueError(f"{name}: tập item_id khác tập test ({len(preds)} vs {len(test)})")
    bad = [i for i, p in preds.items() if p["label"] != test[i]["label"]]
    if bad:
        raise ValueError(f"{name}: {len(bad)} item có nhãn khác split test, ví dụ {bad[:3]}")


def load_predictions(args, test):
    """Trả về {model: {item_id: {"label", "pred", "conf"}}} và số liệu đã lưu để đối chiếu."""
    out, stored = {}, {}
    rows = read_rows(args.image_pred)
    out["image"] = {r["item_id"]: {"label": int(r["label"]), "pred": int(r["prediction"]),
                                   "conf": float(r["confidence"])} for r in rows}
    m = json.loads((Path(args.image_pred).parent / "test_metrics.json").read_text(encoding="utf-8"))
    stored["image"] = (m["accuracy"], m["macro_f1"])

    ids = read_rows(args.text_ids)
    logits = torch.from_numpy(np.load(args.text_logits))
    if len(ids) != len(logits):
        raise ValueError("text-only: số dòng ids và logits khác nhau")
    conf, pred = logits.softmax(1).max(1)
    out["text"] = {r["item_id"]: {"label": int(r["label"]), "pred": int(p), "conf": float(c)}
                   for r, p, c in zip(ids, pred, conf)}
    m = json.loads((Path(args.text_logits).parent / "result.json").read_text(encoding="utf-8"))
    stored["text"] = (m["test_acc"], m["test_f1"])

    rows = read_rows(args.fusion_pred)
    out["fusion"] = {r["item_id"]: {"label": int(r["label"]), "pred": int(r["prediction"]),
                                    "conf": float(r["confidence"])} for r in rows}
    m = json.loads((Path(args.fusion_pred).parent / "metrics.json").read_text(encoding="utf-8"))
    stored["fusion"] = (m["accuracy"], m["macro_f1"])

    for name, preds in out.items():
        check_alignment(name, preds, test)
    return out, stored


def model_metrics(items, key):
    cm = confusion_matrix([it["label"] for it in items], [it[f"{key}_pred"] for it in items], K)
    return classification_metrics(cm)


def pct(a, b):
    return round(100 * a / b, 2) if b else 0.0


def build_items(test, preds, flags, names):
    items = []
    for item_id, row in test.items():
        it = {"item_id": item_id, "label": row["label"], "true_class": names[row["label"]],
              "title": row["title"], "image_path": row["image_path"], "group_id": row["group_id"],
              "review_flags": flags.get(item_id, "")}
        for key in ("image", "text", "fusion"):
            p = preds[key][item_id]
            it[f"{key}_pred"], it[f"{key}_conf"] = p["pred"], p["conf"]
            it[f"{key}_class"] = names[p["pred"]]
            it[f"{key}_correct"] = p["pred"] == row["label"]
        it["unimodal_agree"] = it["image_pred"] == it["text_pred"]
        it["group"] = GROUPS[(it["image_correct"], it["text_correct"], it["fusion_correct"])]
        if it["unimodal_agree"]:
            it["fusion_follows"] = "both" if it["fusion_pred"] == it["image_pred"] else "neither"
        elif it["fusion_pred"] == it["image_pred"]:
            it["fusion_follows"] = "image"
        elif it["fusion_pred"] == it["text_pred"]:
            it["fusion_follows"] = "text"
        else:
            it["fusion_follows"] = "neither"
        items.append(it)
    return items


# Nhóm lỗi của fusion: (mã, tên ngắn, định nghĩa). Năm nhóm rời nhau và phủ hết mọi lỗi của fusion.
ERROR_GROUPS = [
    ("A", "Cả ba sai, cùng một lớp",
     "Ảnh, title và fusion đều sai và cùng đoán một lớp."),
    ("B", "Cả ba sai, không cùng một lớp",
     "Ảnh, title và fusion đều sai, nhưng ít nhất hai model đoán lớp khác nhau."),
    ("C", "Chỉ ảnh đúng, fusion sai",
     "Image-only đúng, text-only sai, fusion sai."),
    ("D", "Chỉ title đúng, fusion sai",
     "Text-only đúng, image-only sai, fusion sai."),
    ("E", "Ảnh và title đều đúng, fusion sai",
     "Image-only và text-only đều đúng (nên cùng một lớp), fusion sai."),
]


def error_group(it):
    """Mã nhóm lỗi của fusion (chỉ gọi với item fusion sai)."""
    if it["image_correct"] and it["text_correct"]:
        return "E"
    if it["image_correct"]:
        return "C"
    if it["text_correct"]:
        return "D"
    if it["image_pred"] == it["text_pred"] == it["fusion_pred"]:
        return "A"
    return "B"


def top_confusions(items, key, n=8):
    pairs = Counter((it["true_class"], it[f"{key}_class"]) for it in items if not it[f"{key}_correct"])
    return [{"model": key, "true_class": t, "predicted_class": p, "count": c} for (t, p), c in pairs.most_common(n)]


def example_figure(examples, title, path, images_root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    n = len(examples)
    if not n:
        return
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 5.0 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, it in zip(np.atleast_1d(axes).ravel(), examples):
        with Image.open(images_root / it["image_path"]) as im:
            ax.imshow(im.convert("RGB"))
        mark = lambda ok: "✓" if ok else "✗"
        caption = (f"Thật: {it['true_class']}\n"
                   f"Ảnh {mark(it['image_correct'])}: {it['image_class']} ({it['image_conf']:.2f})\n"
                   f"Title {mark(it['text_correct'])}: {it['text_class']} ({it['text_conf']:.2f})\n"
                   f"Fusion {mark(it['fusion_correct'])}: {it['fusion_class']} ({it['fusion_conf']:.2f})\n"
                   + "\n".join(textwrap.wrap(it["title"], 42)[:3]))
        ax.set_title(caption, fontsize=7.5, loc="left")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-dir", default="data/processed/abo")
    p.add_argument("--image-pred", default="results/a3_image_only/resnet50/test_predictions.csv")
    p.add_argument("--text-logits", default="results/a3/text_only_seed42/text_logits_test.npy")
    p.add_argument("--text-ids", default="results/a3/text_only_seed42/ids_test.csv")
    p.add_argument("--fusion-pred", default="outputs/a3_fusion/concat_seed42/evaluation_best_test/predictions.csv")
    p.add_argument("--label-review", default="results/a3/eda/a3_label_review_candidates.csv")
    p.add_argument("--out", default="results/a3/analysis")
    p.add_argument("--examples", type=int, default=8, help="Số ví dụ trong mỗi hình")
    p.add_argument("--seed", type=int, default=42, help="Seed chọn ví dụ")
    p.add_argument("--no-figures", action="store_true", help="Không vẽ hình (khi máy không có ảnh)")
    args = p.parse_args()
    out = repo_path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    split_dir = repo_path(args.split_dir)
    labels = load_labels(split_dir)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    test = {r["item_id"]: r for r in load_split(split_dir)["test"]}
    preds, stored = load_predictions(args, test)
    flags = {r["item_id"]: r["flags"] for r in read_rows(repo_path(args.label_review))
             if r["split"] == "test"} if Path(repo_path(args.label_review)).is_file() else {}
    items = build_items(test, preds, flags, names)
    n = len(items)

    # 1. Đối chiếu với số đã lưu: chứng tỏ đang đọc đúng file.
    metrics = {key: model_metrics(items, key) for key in ("image", "text", "fusion")}
    check = {key: {"accuracy": metrics[key]["accuracy"], "macro_f1": metrics[key]["macro_f1"],
                   "stored_accuracy": stored[key][0], "stored_macro_f1": stored[key][1],
                   "matches_stored": (metrics[key]["accuracy"], metrics[key]["macro_f1"]) == stored[key]}
             for key in metrics}

    # 2. Tám tổ hợp đúng/sai.
    # Nhiều item là biến thể dùng chung một ảnh (nhóm cố ý giữ trong cùng split), nên đếm cả số ảnh khác nhau.
    counts = Counter(it["group"] for it in items)
    images = {g: len({it["image_path"] for it in items if it["group"] == g}) for g in GROUPS.values()}
    agreement = [{"image_correct": ic, "text_correct": tc, "fusion_correct": fc, "group": g,
                  "description": GROUP_VI[g], "count": counts[g], "percent": pct(counts[g], n),
                  "unique_images": images[g]}
                 for (ic, tc, fc), g in GROUPS.items()]

    # 3. Bổ trợ: fusion so với từng mô hình đơn modality.
    def gain_vs(key):
        fixed = sum(1 for it in items if it["fusion_correct"] and not it[f"{key}_correct"])
        broke = sum(1 for it in items if not it["fusion_correct"] and it[f"{key}_correct"])
        return {"fusion_fixes": fixed, "fusion_breaks": broke, "net": fixed - broke}
    oracle = sum(1 for it in items if it["image_correct"] or it["text_correct"])

    # 4. Mâu thuẫn: ảnh và title dự đoán khác nhau.
    conflict = [it for it in items if not it["unimodal_agree"]]
    agree = [it for it in items if it["unimodal_agree"]]
    one_right = [it for it in conflict if it["image_correct"] != it["text_correct"]]
    follows = Counter(it["fusion_follows"] for it in conflict)
    picks_right = sum(1 for it in one_right if it["fusion_correct"])
    more_confident_right = sum(1 for it in one_right
                               if (it["image_conf"] >= it["text_conf"]) == it["image_correct"])
    conflict_summary = {
        "n_conflict": len(conflict), "percent_conflict": pct(len(conflict), n),
        "fusion_follows": {k: follows.get(k, 0) for k in ("image", "text", "neither")},
        "fusion_accuracy_on_conflict": pct(sum(it["fusion_correct"] for it in conflict), len(conflict)),
        "n_exactly_one_right": len(one_right),
        "fusion_picks_the_right_one": picks_right,
        "fusion_picks_the_right_one_percent": pct(picks_right, len(one_right)),
        "more_confident_unimodal_is_right": more_confident_right,
        "more_confident_unimodal_is_right_percent": pct(more_confident_right, len(one_right)),
        "n_agree": len(agree), "agree_accuracy": pct(sum(it["image_correct"] for it in agree), len(agree)),
        "fusion_overrides_agreement": sum(1 for it in agree if it["fusion_pred"] != it["image_pred"]),
    }

    # 5. Độ tự tin của fusion khi đúng / sai.
    def mean_conf(sel):
        vals = [it["fusion_conf"] for it in sel]
        return round(float(np.mean(vals)), 4) if vals else None
    confidence = {"fusion_conf_correct": mean_conf([it for it in items if it["fusion_correct"]]),
                  "fusion_conf_wrong": mean_conf([it for it in items if not it["fusion_correct"]]),
                  "fusion_conf_on_conflict": mean_conf(conflict), "fusion_conf_on_agree": mean_conf(agree)}

    # 6. Theo lớp.
    per_class = []
    for c, name in enumerate(names):
        sel = [it for it in items if it["label"] == c]
        row = {"class": name, "support": len(sel)}
        for key in ("image", "text", "fusion"):
            row[f"{key}_accuracy"] = round(sum(it[f"{key}_correct"] for it in sel) / len(sel), 4)
            row[f"{key}_f1"] = round(metrics[key]["per_class"][c]["f1"], 4)
        row["fusion_fixes_vs_text"] = sum(1 for it in sel if it["fusion_correct"] and not it["text_correct"])
        row["fusion_breaks_vs_text"] = sum(1 for it in sel if not it["fusion_correct"] and it["text_correct"])
        row["conflicts"] = sum(1 for it in sel if not it["unimodal_agree"])
        per_class.append(row)

    # 7. Nhóm lỗi của fusion.
    fusion_errors = [dict(it, error_group=error_group(it)) for it in items if not it["fusion_correct"]]
    error_groups = []
    for code, name, definition in ERROR_GROUPS:
        sel = [e for e in fusion_errors if e["error_group"] == code]
        follows = Counter(e["fusion_follows"] for e in sel)
        error_groups.append({"code": code, "name": name, "definition": definition, "items": len(sel),
                             "images": len({e["image_path"] for e in sel}),
                             "fusion_follows": {k: follows.get(k, 0) for k in ("both", "image", "text", "neither")}})
    if sum(g["items"] for g in error_groups) != len(fusion_errors):
        raise RuntimeError("Các nhóm lỗi không phủ hết lỗi của fusion")
    err_pairs = Counter((e["true_class"], e["fusion_class"]) for e in fusion_errors)
    flagged_errors = sum(1 for e in fusion_errors if e["review_flags"])
    flagged_total = sum(1 for it in items if it["review_flags"])

    confusions = top_confusions(items, "image") + top_confusions(items, "text") + top_confusions(items, "fusion")

    summary = {
        "n_test": n, "metrics_check": check,
        "agreement": {g: counts[g] for g in GROUPS.values()},
        "fusion_vs_image": gain_vs("image"), "fusion_vs_text": gain_vs("text"),
        "oracle_either_unimodal_correct": oracle, "oracle_accuracy": round(oracle / n, 4),
        "conflict": conflict_summary, "confidence": confidence,
        "n_fusion_errors": len(fusion_errors),
        "unique_images_fusion_errors": len({e["image_path"] for e in fusion_errors}),
        "fusion_error_groups": error_groups,
        "unique_images_test": len({it["image_path"] for it in items}),
        "fusion_top_error_pairs": [{"true": t, "pred": p_, "count": c} for (t, p_), c in err_pairs.most_common(8)],
        "label_review_flags": {"flagged_test_items": flagged_total, "flagged_among_fusion_errors": flagged_errors,
                               "n_fusion_errors": len(fusion_errors)},
    }

    # Ghi file.
    item_fields = ["item_id", "true_class", "image_class", "image_conf", "image_correct", "text_class", "text_conf",
                   "text_correct", "fusion_class", "fusion_conf", "fusion_correct", "unimodal_agree", "fusion_follows",
                   "group", "review_flags", "title", "image_path", "group_id", "label", "image_pred", "text_pred",
                   "fusion_pred"]
    write_json(out / "summary.json", summary)
    write_csv(out / "items.csv", items, fieldnames=item_fields)
    write_csv(out / "agreement.csv", agreement)
    write_csv(out / "per_class.csv", per_class)
    write_csv(out / "confusions.csv", confusions)
    write_csv(out / "fusion_errors.csv", sorted(fusion_errors, key=lambda e: (e["error_group"], e["item_id"])),
              fieldnames=["error_group"] + item_fields)

    rng = np.random.default_rng(args.seed)
    for g in EXAMPLE_GROUPS:
        members = sorted((it for it in items if it["group"] == g), key=lambda it: it["item_id"])
        write_csv(out / f"examples_{g}.csv", members, fieldnames=item_fields)
        chosen = [members[i] for i in sorted(rng.choice(len(members), min(args.examples, len(members)),
                                                        replace=False))] if members else []
        if not args.no_figures:
            example_figure(chosen, f"{GROUP_VI[g]} ({len(members)} item test; {len(chosen)} ví dụ, seed {args.seed})",
                           out / f"examples_{g}.png", repo_path("."))

    write_summary_md(out / "summary.md", summary, agreement, per_class, names, n)
    print((out / "summary.md").read_text(encoding="utf-8"))


def write_summary_md(path, s, agreement, per_class, names, n):
    m = s["metrics_check"]
    c = s["conflict"]
    lines = [
        "# A3: modality bổ trợ / mâu thuẫn và error analysis (tập test, seed 42)", "",
        f"Tạo bởi `scripts/a3_modality_analysis.py` từ dự đoán test đã lưu của 3 model; {n} item test.",
        "Phân tích sau khi đã chốt cấu hình, không dùng để chọn model.", "",
        "## Đối chiếu số đã lưu", "",
        "| Model | Accuracy | Macro-F1 | Khớp số đã lưu |", "|---|---|---|---|",
        *[f"| {k} | {v['accuracy']:.4f} | {v['macro_f1']:.4f} | {'có' if v['matches_stored'] else 'KHÔNG'} |"
          for k, v in m.items()], "",
        "## Tám tổ hợp đúng/sai (ảnh, title, fusion)", "",
        f"Tập test có {n} item nhưng chỉ {s['unique_images_test']} ảnh khác nhau (biến thể sản phẩm dùng chung ảnh), "
        "nên cột 'Số ảnh' cho biết một nhóm thực chất gồm bao nhiêu ảnh.", "",
        "| Ảnh | Title | Fusion | Nhóm | Số item | % | Số ảnh |", "|---|---|---|---|---|---|---|",
        *[f"| {'✓' if a['image_correct'] else '✗'} | {'✓' if a['text_correct'] else '✗'} | "
          f"{'✓' if a['fusion_correct'] else '✗'} | {a['description']} | {a['count']} | {a['percent']} | "
          f"{a['unique_images']} |" for a in agreement], "",
        "## Bổ trợ", "",
        f"- So với text-only: fusion sửa đúng {s['fusion_vs_text']['fusion_fixes']} item, làm sai "
        f"{s['fusion_vs_text']['fusion_breaks']} item (ròng {s['fusion_vs_text']['net']:+d}).",
        f"- So với image-only: fusion sửa đúng {s['fusion_vs_image']['fusion_fixes']} item, làm sai "
        f"{s['fusion_vs_image']['fusion_breaks']} item (ròng {s['fusion_vs_image']['net']:+d}).",
        f"- Có ít nhất một model đơn modality đúng: {s['oracle_either_unimodal_correct']} / {n} "
        f"(accuracy {s['oracle_accuracy']:.4f}); fusion đạt {m['fusion']['accuracy']:.4f}.", "",
        "## Mâu thuẫn (ảnh và title dự đoán khác nhau)", "",
        f"- {c['n_conflict']} item ({c['percent_conflict']}%). Fusion theo ảnh {c['fusion_follows']['image']}, "
        f"theo title {c['fusion_follows']['text']}, khác cả hai {c['fusion_follows']['neither']}; "
        f"accuracy của fusion trên nhóm này {c['fusion_accuracy_on_conflict']}%.",
        f"- Trong {c['n_exactly_one_right']} item chỉ một modality đúng, fusion chọn đúng "
        f"{c['fusion_picks_the_right_one']} ({c['fusion_picks_the_right_one_percent']}%). Để so sánh: chọn theo "
        f"model đơn modality tự tin hơn thì đúng {c['more_confident_unimodal_is_right']} "
        f"({c['more_confident_unimodal_is_right_percent']}%).",
        f"- Khi ảnh và title đồng ý ({c['n_agree']} item), dự đoán chung đúng {c['agree_accuracy']}%; "
        f"fusion đi ngược lại {c['fusion_overrides_agreement']} lần.",
        f"- Độ tự tin trung bình của fusion: đúng {s['confidence']['fusion_conf_correct']}, "
        f"sai {s['confidence']['fusion_conf_wrong']}; khi mâu thuẫn {s['confidence']['fusion_conf_on_conflict']}, "
        f"khi đồng ý {s['confidence']['fusion_conf_on_agree']}.", "",
        "## Nhóm lỗi của fusion", "",
        f"Fusion sai {s['n_fusion_errors']} item, trên {s['unique_images_fusion_errors']} ảnh khác nhau. "
        "Năm nhóm dưới đây rời nhau và cộng lại đủ số lỗi. Cột cuối cho biết dự đoán sai của fusion trùng với "
        "model nào: cả hai (ảnh và title cùng đoán lớp đó), chỉ ảnh, chỉ title, hay không trùng model nào.", "",
        "| Nhóm | Định nghĩa | Số item | Số ảnh | Fusion đoán trùng với |", "|---|---|---|---|---|",
        *[f"| {g['code']}. {g['name']} | {g['definition']} | {g['items']} | {g['images']} | "
          + ", ".join(f"{ {'both': 'cả hai', 'image': 'ảnh', 'text': 'title', 'neither': 'không model nào'}[k] } {v}"
                      for k, v in g["fusion_follows"].items() if v) + " |"
          for g in s["fusion_error_groups"]],
        f"| **Tổng** | | **{sum(g['items'] for g in s['fusion_error_groups'])}** | "
        f"**{s['unique_images_fusion_errors']}** | |", "",
        *([f"Cộng cột 'Số ảnh' được {sum(g['images'] for g in s['fusion_error_groups'])}, nhiều hơn "
           f"{s['unique_images_fusion_errors']} ảnh khác nhau, vì có ảnh dùng chung cho nhiều biến thể sản phẩm "
           "mà các biến thể rơi vào nhóm khác nhau (title khác nhau nên text-only đúng ở biến thể này, sai ở biến thể kia).", ""]
          if sum(g["images"] for g in s["fusion_error_groups"]) != s["unique_images_fusion_errors"] else []),
        "Cặp nhầm nhiều nhất (thật → fusion): " + ", ".join(
            f"{e['true']} → {e['pred']} ({e['count']})" for e in s["fusion_top_error_pairs"]) + ".", "",
        f"Item bị EDA đánh dấu cần xem lại nhãn: {s['label_review_flags']['flagged_test_items']} trong tập test, "
        f"{s['label_review_flags']['flagged_among_fusion_errors']} trong số "
        f"{s['label_review_flags']['n_fusion_errors']} lỗi của fusion.", "",
        "## Theo lớp", "",
        "| Lớp | n | Acc ảnh | Acc title | Acc fusion | Fusion sửa (so với title) | Fusion làm sai (so với title) | Mâu thuẫn |",
        "|---|---|---|---|---|---|---|---|",
        *[f"| {r['class']} | {r['support']} | {r['image_accuracy']:.3f} | {r['text_accuracy']:.3f} | "
          f"{r['fusion_accuracy']:.3f} | {r['fusion_fixes_vs_text']} | {r['fusion_breaks_vs_text']} | {r['conflicts']} |"
          for r in per_class], "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
