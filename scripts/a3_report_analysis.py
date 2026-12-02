"""A3 report: tables, hypothesis checks and figures computed from saved outputs only.

Reads the split CSVs, saved training histories/summaries and saved test predictions of the final runs. It does not
load any checkpoint, train, or select anything; every number is recomputed from files already in the repository and
the headline metrics are cross-checked against the saved metric files.

    python -m scripts.a3_report_analysis

Outputs: results/a3/report/*.csv|json (tables and statistics), results/a3/figures/*.pdf|png (report figures).
"""
from __future__ import annotations

import json
import math
import re
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/abo"
REPORT = ROOT / "results/a3/report"
FIG = ROOT / "results/a3/figures"
SEEDS = (42, 43, 44)
LABELS = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))
CLASSES = [c for c, _ in sorted(LABELS.items(), key=lambda kv: kv[1])]
SHORT = {"FINENECKLACEBRACELETANKLET": "FINENECKLACE…", "FINEEARRING": "FINEEARRING"}
FOOTWEAR = {"BOOT", "SANDAL", "SHOES"}

# Validated categorical palette (dataviz reference palette, light mode), fixed order per model.
COLORS = {"image": "#257de0", "text": "#f47230", "simple": "#00b894", "gated": "#f2a600", "fixed": "#6a4ce2"}
NAMES = {"image": "Image-only", "text": "Text-only", "simple": "Simple fusion",
         "fixed": "Fixed gate", "gated": "Gated fusion"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


# ----------------------------------------------------------------------------- loading
def split(name):
    return pd.read_csv(DATA / f"{name}.csv", dtype=str, keep_default_na=False)


def predictions(model, seed):
    """Test predictions: DataFrame item_id, label, prediction, confidence (top-1 softmax)."""
    if model == "image":
        df = pd.read_csv(ROOT / f"outputs/a3_image_matched_seed{seed}/test_predictions.csv")
    elif model == "text" and seed == 42:
        ids = pd.read_csv(ROOT / "results/a3/text_only_seed42/ids_test.csv")
        logits = np.load(ROOT / "results/a3/text_only_seed42/text_logits_test.npy")
        prob = np.exp(logits - logits.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        df = ids.assign(prediction=prob.argmax(1), confidence=prob.max(1))
    elif model == "text":
        df = pd.read_csv(ROOT / f"outputs/a3_text_only_seed{seed}/evaluation_best_test/predictions.csv")
    else:
        run = {"simple": f"concat_seed{seed}_cuda", "gated": f"gated_vector_lam0.3_seed{seed}",
               "fixed": f"gated_fixed_lam0.3_seed{seed}"}[model]
        df = pd.read_csv(ROOT / f"outputs/a3_fusion/{run}/evaluation_best_test/predictions.csv")
    return df[["item_id", "label", "prediction", "confidence"]].astype({"label": int, "prediction": int})


def saved_metrics(model, seed):
    if model == "image":
        m = json.loads((ROOT / f"outputs/a3_image_matched_seed{seed}/test_metrics.json").read_text())
    elif model == "text" and seed == 42:
        r = json.loads((ROOT / "results/a3/text_only_seed42/result.json").read_text())
        return r["test_acc"], r["test_f1"]
    elif model == "text":
        m = json.loads((ROOT / f"outputs/a3_text_only_seed{seed}/evaluation_best_test/metrics.json").read_text())
    else:
        run = {"simple": f"concat_seed{seed}_cuda", "gated": f"gated_vector_lam0.3_seed{seed}",
               "fixed": f"gated_fixed_lam0.3_seed{seed}"}[model]
        m = json.loads((ROOT / f"outputs/a3_fusion/{run}/evaluation_best_test/metrics.json").read_text())
    return m["accuracy"], m["macro_f1"]


def history(model, seed):
    """Per-epoch history with uniform columns epoch, train_loss, val_loss, val_macro_f1 (+ seconds)."""
    if model == "image":
        h = pd.read_csv(ROOT / f"outputs/a3_image_matched_seed{seed}/history.csv")
    elif model == "text":
        p = ROOT / ("results/a3/text_only_seed42/log.csv" if seed == 42 else f"outputs/a3_text_only_seed{seed}/log.csv")
        h = pd.read_csv(p).rename(columns={"val_f1": "val_macro_f1", "val_acc": "val_accuracy"})
    else:
        run = {"simple": f"concat_seed{seed}_cuda", "gated": f"gated_vector_lam0.3_seed{seed}",
               "fixed": f"gated_fixed_lam0.3_seed{seed}"}[model]
        h = pd.read_csv(ROOT / f"outputs/a3_fusion/{run}/history.csv")
    return h


def train_minutes(model, seed):
    if model == "image":
        h = history(model, seed)
        return (h.train_seconds.sum() + h.val_seconds.sum()) / 60, "sum of epoch train+validation seconds"
    if model == "text":
        p = ROOT / ("results/a3/text_only_seed42/result.json" if seed == 42
                    else f"outputs/a3_text_only_seed{seed}/training_summary.json")
        return json.loads(p.read_text())["train_time_s"] / 60, "training wall clock (train_time_s)"
    run = {"simple": f"concat_seed{seed}_cuda", "gated": f"gated_vector_lam0.3_seed{seed}",
           "fixed": f"gated_fixed_lam0.3_seed{seed}"}[model]
    s = json.loads((ROOT / f"outputs/a3_fusion/{run}/training_summary.json").read_text())
    return s["training_seconds"] / 60, "training wall clock (training_seconds)"


# ----------------------------------------------------------------------------- metrics
def confusion(y, p, k=12):
    return np.bincount(np.asarray(y) * k + np.asarray(p), minlength=k * k).reshape(k, k)


def per_class_f1(cm):
    tp = np.diag(cm).astype(float)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def acc_f1(df):
    cm = confusion(df.label, df.prediction)
    return np.trace(cm) / cm.sum(), float(np.mean(per_class_f1(cm)))


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def rate(k, n):
    lo, hi = wilson(k, n)
    return {"k": int(k), "n": int(n), "rate": k / n if n else float("nan"), "wilson95": [lo, hi]}


# ----------------------------------------------------------------------------- text lexicon (EDA, H2)
LEXICON = {
    "BOOT": r"\bboots?\b|\bbootie", "CHAIR": r"chairs?\b|\brecliner", "FINEEARRING": r"earrings?\b",
    "FINENECKLACEBRACELETANKLET": r"necklace|bracelet|anklet|pendant|locket|\bchains?\b",
    "FINERING": r"\brings?\b", "HANDBAG": r"handbag|\bbags?\b|\bpurse|\btote|\bclutch|satchel|crossbody",
    "RUG": r"\brugs?\b", "SANDAL": r"sandals?\b", "SHOES": r"\bshoes?\b|sneaker|loafer|slipper|oxford|moccasin",
    "SOFA": r"\bsofa|\bcouch|loveseat|sectional|futon", "TABLE": r"\btables?\b",
    "WALL_ART": r"wall art|\bprints?\b|canvas|poster|painting|\bframed\b",
}
PATTERNS = {c: re.compile(p, re.I) for c, p in LEXICON.items()}


def keyword_group(title, label):
    hits = {c for c, rx in PATTERNS.items() if rx.search(title)}
    own, other = label in hits, bool(hits - {label})
    return {(True, False): "own only", (True, True): "own + other", (False, True): "other only",
            (False, False): "none"}[(own, other)]


# ----------------------------------------------------------------------------- figures
def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def fig_curves(models):
    fig, axes = plt.subplots(len(models), 2, figsize=(7.2, 2.0 * len(models)), sharex=True)
    styles = {42: "-", 43: "--", 44: ":"}
    for r, model in enumerate(models):
        for seed in SEEDS:
            h = history(model, seed)
            best = int(h.val_macro_f1.values.argmax())   # first maximum = strict-improvement rule
            c = COLORS[model]
            axes[r, 0].plot(h.epoch, h.train_loss, styles[seed], color=MUTED, lw=1.2)
            axes[r, 0].plot(h.epoch, h.val_loss, styles[seed], color=c, lw=2)
            axes[r, 1].plot(h.epoch, h.val_macro_f1, styles[seed], color=c, lw=2, label=f"seed {seed}")
            axes[r, 1].plot(h.epoch.iloc[best], h.val_macro_f1.iloc[best], "o", ms=8, mfc=c, mec="white", mew=2)
            axes[r, 1].plot(h.epoch.iloc[-1], h.val_macro_f1.iloc[-1], "s", ms=6, mfc="white", mec=c, mew=1.5)
        for ax in axes[r]:
            ax.axvline(2.5, color=MUTED, lw=0.8, ls=(0, (2, 2)))
        axes[r, 0].set_ylabel(f"{NAMES[model]}\nloss")
        axes[r, 1].set_ylabel("val macro-F1")
    axes[0, 0].set_title("Train loss (grey) and validation loss (colour)", fontsize=9)
    axes[0, 1].set_title("Validation macro-F1: ● selected epoch, □ last epoch", fontsize=9)
    axes[0, 1].legend(loc="lower right", fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("epoch")
    fig.tight_layout()
    save(fig, "a3_training_curves")


def fig_per_class(table):
    models = ["image", "text", "simple"]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    x = np.arange(len(CLASSES))
    w = 0.26
    for i, m in enumerate(models):
        sub = table[table.model == NAMES[m]].set_index("class").loc[CLASSES]
        ax.bar(x + (i - 1) * w, sub.f1_mean, w * 0.92, yerr=sub.f1_std, color=COLORS[m], label=NAMES[m],
               error_kw={"elinewidth": 0.8, "ecolor": INK, "capsize": 1.5})
    ax.set_xticks(x, [SHORT.get(c, c) for c in CLASSES], rotation=35, ha="right", fontsize=7.5)
    ax.set_ylim(0.6, 1.005)
    ax.set_ylabel("test F1 (mean ± sd, 3 seeds)")
    ax.legend(ncol=3, loc="lower left", fontsize=8)
    ax.grid(axis="x", visible=False)
    save(fig, "a3_per_class_f1")


def fig_confusion(cm, name, title):
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(12):
        for j in range(12):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6.5,
                        color="white" if norm[i, j] > 0.55 else INK)
    names = [SHORT.get(c, c) for c in CLASSES]
    ax.set_xticks(range(12), names, rotation=50, ha="right", fontsize=7)
    ax.set_yticks(range(12), names, fontsize=7)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(title, fontsize=9)
    save(fig, name)


def fig_examples(items, groups, name, per_group):
    rows = []
    for label, frame in groups:
        rows += [(label, r) for _, r in frame.head(per_group).iterrows()]
    n = len(rows)
    cols = 4
    nrows = math.ceil(n / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(7.4, 3.05 * nrows))
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (label, r) in zip(axes.flat, rows):
        ax.imshow(Image.open(ROOT / r.image_path).convert("RGB"))
        mark = lambda ok: "✓" if ok else "✗"  # noqa: E731
        lines = [f"[{label}]  {r.item_id}", f"true: {r.true_class}",
                 f"image {mark(r.image_correct)} {r.image_class} ({r.image_conf:.2f})",
                 f"text  {mark(r.text_correct)} {r.text_class} ({r.text_conf:.2f})",
                 f"fusion {mark(r.fusion_correct)} {r.fusion_class} ({r.fusion_conf:.2f})"]
        title = "\n".join(textwrap.wrap(f"“{r.title}”", 34)[:4])
        ax.set_title("\n".join(lines) + "\n" + title, fontsize=6.3, loc="left", family="DejaVu Sans")
    fig.tight_layout()
    save(fig, name)


# ----------------------------------------------------------------------------- main
def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    out = {}
    train, val, test = split("train"), split("validation"), split("test")
    data = pd.concat([train, val, test])

    # --- EDA additions: language mix, keyword presence, title-keyword groups
    lang = data.groupby(["split", "language"]).size().unstack(0).fillna(0).astype(int)
    lang.to_csv(REPORT / "language_by_split.csv")
    data = data.assign(kw=[keyword_group(t, c) for t, c in zip(data.title, data.product_type)])
    kw = data.groupby(["product_type", "kw"]).size().unstack(fill_value=0)
    kw["n"] = kw.sum(1)
    kw.to_csv(REPORT / "title_keyword_by_class.csv")
    out["title_keyword_overall"] = data.kw.value_counts().to_dict()
    out["lexicon"] = LEXICON
    counts = data.groupby(["split", "product_type"]).size().unstack(0)
    out["imbalance_selected"] = {s: float(counts[s].max() / counts[s].min()) for s in counts}
    clean = pd.read_csv(DATA / "clean_catalog.csv", usecols=["product_type"]) if (DATA / "clean_catalog.csv").exists() else None
    if clean is not None:
        cc = clean.product_type.value_counts()
        cc = cc[cc.index.isin(CLASSES)]
        out["clean_scope_counts"] = cc.to_dict()
        out["imbalance_clean_scope"] = float(cc.max() / cc.min())

    # --- main results: recompute and cross-check
    models = ["image", "text", "simple", "fixed", "gated"]
    rows, preds = [], {}
    for m in models:
        for s in SEEDS:
            df = predictions(m, s)
            preds[m, s] = df
            a, f = acc_f1(df)
            sa, sf = saved_metrics(m, s)
            assert len(df) == 1063 and abs(a - sa) < 1e-9 and abs(f - sf) < 1e-9, (m, s, a, sa, f, sf)
            h = history(m, s)
            best = int(h.val_macro_f1.values.argmax())
            minutes, how = train_minutes(m, s)
            rows.append({"model": NAMES[m], "key": m, "seed": s, "test_accuracy": a, "test_macro_f1": f,
                         "val_macro_f1_selected": float(h.val_macro_f1.iloc[best]),
                         "selected_epoch": int(h.epoch.iloc[best]), "epochs_completed": int(h.epoch.iloc[-1]),
                         "train_minutes": minutes, "train_time_source": how})
    runs = pd.DataFrame(rows)
    runs.to_csv(REPORT / "runs_test.csv", index=False)
    agg = runs.groupby("key", sort=False).agg(
        acc_mean=("test_accuracy", "mean"), acc_std=("test_accuracy", "std"),
        f1_mean=("test_macro_f1", "mean"), f1_std=("test_macro_f1", "std"),
        val_f1_mean=("val_macro_f1_selected", "mean"), val_f1_std=("val_macro_f1_selected", "std"),
        minutes_mean=("train_minutes", "mean"), minutes_std=("train_minutes", "std"))
    agg.to_csv(REPORT / "main_table.csv")

    lookup = runs.set_index(["key", "seed"])

    def paired(a, b):
        d = {s: 100 * (lookup.loc[(a, s), "test_macro_f1"] - lookup.loc[(b, s), "test_macro_f1"]) for s in SEEDS}
        da = {s: 100 * (lookup.loc[(a, s), "test_accuracy"] - lookup.loc[(b, s), "test_accuracy"]) for s in SEEDS}
        v = np.array(list(d.values()))
        return {"A": NAMES[a], "B": NAMES[b], "delta_f1_pp": d, "mean": v.mean(), "std": v.std(ddof=1),
                "delta_acc_pp": da, "positive_all_seeds": bool((v > 0).all()),
                "negative_all_seeds": bool((v < 0).all())}
    pairs = [paired("simple", "text"), paired("simple", "image"), paired("text", "image"),
             paired("fixed", "simple"), paired("gated", "fixed"), paired("gated", "simple")]
    out["paired"] = pairs
    out["seed_range_f1_pp"] = {NAMES[k]: 100 * (g.test_macro_f1.max() - g.test_macro_f1.min())
                               for k, g in runs.groupby("key")}

    # --- per-class F1 mean ± sd and confusions
    pc = []
    for m in models:
        f1s = np.array([per_class_f1(confusion(preds[m, s].label, preds[m, s].prediction)) for s in SEEDS])
        for i, c in enumerate(CLASSES):
            pc.append({"model": NAMES[m], "class": c, "f1_mean": f1s[:, i].mean(), "f1_std": f1s[:, i].std(ddof=1)})
    pc = pd.DataFrame(pc)
    pc.to_csv(REPORT / "per_class_f1.csv", index=False)
    conf = []
    for m in models:
        total = sum(confusion(preds[m, s].label, preds[m, s].prediction) for s in SEEDS)
        np.savetxt(REPORT / f"confusion_sum3seeds_{m}.csv", total, fmt="%d", delimiter=",")
        for i in range(12):
            for j in range(12):
                if i != j and total[i, j]:
                    conf.append({"model": NAMES[m], "true": CLASSES[i], "predicted": CLASSES[j],
                                 "count_3_seeds": int(total[i, j]),
                                 "per_seed": [int(confusion(preds[m, s].label, preds[m, s].prediction)[i, j])
                                              for s in SEEDS]})
    conf = pd.DataFrame(conf).sort_values(["model", "count_3_seeds"], ascending=[True, False])
    conf.to_csv(REPORT / "directed_confusions.csv", index=False)
    s42 = confusion(preds["simple", 42].label, preds["simple", 42].prediction)
    fig_confusion(s42, "a3_confusion_simple_seed42",
                  "Simple fusion, seed 42, test (counts; colour = row-normalised)")

    # --- agreement patterns per seed (image matched, text, simple fusion)
    agree = []
    for s in SEEDS:
        i, t, f = (preds[m, s].set_index("item_id") for m in ("image", "text", "simple"))
        j = pd.DataFrame({"y": i.label, "pi": i.prediction, "pt": t.prediction.reindex(i.index),
                          "pf": f.prediction.reindex(i.index)})
        ci, ct, cf = j.pi == j.y, j.pt == j.y, j.pf == j.y
        disagree = j.pi != j.pt
        agree.append({"seed": s, "image_right_text_wrong": int((ci & ~ct).sum()),
                      "text_right_image_wrong": int((ct & ~ci).sum()),
                      "fusion_fixes_given_image_right_text_wrong": int((ci & ~ct & cf).sum()),
                      "fusion_fixes_given_text_right_image_wrong": int((ct & ~ci & cf).sum()),
                      "both_right_fusion_wrong": int((ci & ct & ~cf).sum()),
                      "both_wrong_fusion_right": int((~ci & ~ct & cf).sum()),
                      "all_wrong": int((~ci & ~ct & ~cf).sum()),
                      "disagree": int(disagree.sum()), "fusion_right_on_disagree": int((cf & disagree).sum()),
                      "fusion_vs_text_fixed": int((cf & ~ct).sum()), "fusion_vs_text_broken": int((~cf & ct).sum()),
                      "fusion_vs_image_fixed": int((cf & ~ci).sum()), "fusion_vs_image_broken": int((~cf & ci).sum()),
                      "oracle_either_right": int((ci | ct).sum())})
    pd.DataFrame(agree).to_csv(REPORT / "agreement_by_seed.csv", index=False)

    # --- hypotheses (EDA-derived), fusion = simple fusion
    test_ix = test.set_index("item_id")
    hyp = {}
    # H1: footwear taxonomy overlap dominates fusion errors
    h1 = []
    for s in SEEDS:
        df = preds["simple", s]
        err = df[df.label != df.prediction]
        t_cls = err.label.map(dict(enumerate(CLASSES)))
        p_cls = err.prediction.map(dict(enumerate(CLASSES)))
        within = int((t_cls.isin(FOOTWEAR) & p_cls.isin(FOOTWEAR)).sum())
        fw = df.label.map(dict(enumerate(CLASSES))).isin(FOOTWEAR)
        h1.append({"seed": s, "errors": len(err), "within_footwear_errors": within,
                   "footwear_items": int(fw.sum()), "footwear_item_errors": int((fw & (df.label != df.prediction)).sum()),
                   "nonfootwear_items": int((~fw).sum()),
                   "nonfootwear_item_errors": int((~fw & (df.label != df.prediction)).sum())})
    hyp["H1"] = h1
    # H2: title keyword groups and text-only accuracy
    tk = test.assign(kw=[keyword_group(t, c) for t, c in zip(test.title, test.product_type)]).set_index("item_id")
    h2 = {}
    for s in SEEDS:
        df = preds["text", s].set_index("item_id")
        g = tk.kw.reindex(df.index)
        h2[s] = {k: rate(int((df.prediction[g == k] == df.label[g == k]).sum()), int((g == k).sum()))
                 for k in ["own only", "own + other", "other only", "none"]}
    hyp["H2_text_accuracy_by_keyword_group"] = h2
    hyp["H2_test_group_sizes"] = tk.kw.value_counts().to_dict()
    # H3: EDA label-review candidates
    flagged = set(pd.read_csv(ROOT / "results/a3/eda/a3_label_review_candidates.csv").item_id)
    h3 = {}
    for s in SEEDS:
        df = preds["simple", s]
        f = df.item_id.isin(flagged)
        wrong = df.label != df.prediction
        h3[s] = {"flagged": rate(int((wrong & f).sum()), int(f.sum())),
                 "not_flagged": rate(int((wrong & ~f).sum()), int((~f).sum()))}
    hyp["H3_fusion_error_rate"] = h3
    # H4: pHash gray zone (<= 6 bits from a training image)
    near = pd.read_csv(ROOT / "results/a3/leakage/near_items.csv")
    gray = set(near[near.eval_split == "test"].item_id)
    h4 = {}
    for m in ("image", "text", "simple"):
        h4[NAMES[m]] = {}
        for s in SEEDS:
            df = preds[m, s]
            g = df.item_id.isin(gray)
            ok = df.label == df.prediction
            h4[NAMES[m]][s] = {"gray": rate(int((ok & g).sum()), int(g.sum())),
                               "rest": rate(int((ok & ~g).sum()), int((~g).sum()))}
    hyp["H4_accuracy_gray_zone"] = h4
    out["hypotheses"] = hyp

    # --- error groups for simple fusion seed 42 (overlapping groups)
    items = pd.read_csv(ROOT / "results/a3/analysis_matched_seed42/items.csv")
    assert (items.set_index("item_id").fusion_pred == preds["simple", 42].set_index("item_id").prediction
            .reindex(items.item_id)).all()
    wrong = ~items.fusion_correct
    groups = {
        "footwear (true in BOOT/SANDAL/SHOES)": items.true_class.isin(FOOTWEAR),
        "CHAIR or SOFA": items.true_class.isin({"CHAIR", "SOFA"}),
        "fine jewellery (3 classes)": items.true_class.str.startswith("FINE"),
        "EDA label-review flag": items.item_id.isin(flagged),
        "pHash gray zone (<= 6 bits)": items.item_id.isin(gray),
        "image and text disagree": items.image_pred != items.text_pred,
        "fusion confidence >= 0.9": items.fusion_conf >= 0.9,
        "fusion confidence < 0.9": items.fusion_conf < 0.9,
    }
    eg = []
    for name, mask in groups.items():
        ex = items[mask & wrong].sort_values("fusion_conf", ascending=False)
        eg.append({"group": name, "errors": int((mask & wrong).sum()), "items": int(mask.sum()),
                   "rate": float((mask & wrong).sum() / mask.sum()),
                   "wilson95": list(wilson(int((mask & wrong).sum()), int(mask.sum()))),
                   "example": ex.item_id.iloc[0] if len(ex) else None,
                   "example_true_pred": f"{ex.true_class.iloc[0]}->{ex.fusion_class.iloc[0]}" if len(ex) else None,
                   "example_title": ex.title.iloc[0] if len(ex) else None})
    pd.DataFrame(eg).to_csv(REPORT / "error_groups_simple_seed42.csv", index=False)
    out["fusion_seed42_errors"] = int(wrong.sum())
    out["fusion_seed42_error_images"] = int(items[wrong].image_path.nunique())

    # --- figures
    fig_curves(["image", "text", "simple", "gated"])
    fig_per_class(pc)
    ok = items[items.fusion_correct & items.image_correct & items.text_correct]
    high = ok.sort_values(["fusion_conf", "item_id"], ascending=[False, True]).groupby("true_class").head(1)
    low = items[items.fusion_correct].sort_values("fusion_conf").head(4)
    fig_examples(items, [("correct", high.iloc[[0, 3, 6, 9]]), ("low-confidence correct", low)],
                 "a3_examples_correct", 4)
    all_wrong = items[items.group == "all_wrong"].sort_values("fusion_conf", ascending=False)
    e_group = items[items.group == "both_correct_fusion_wrong"].sort_values("fusion_conf", ascending=False)
    fig_examples(items, [("all wrong", all_wrong.drop_duplicates("image_path").head(2)),
                         ("both right, fusion wrong", e_group.drop_duplicates("image_path").head(2))],
                 "a3_examples_failures", 2)
    fig_examples(items, [
        ("text rescues", items[items.group == "text_rescue"].sort_values("text_conf", ascending=False)
         .drop_duplicates("image_path").head(1)),
        ("image rescues", items[items.group == "image_rescue"].sort_values("image_conf", ascending=False)
         .drop_duplicates("image_path").head(1)),
        ("fusion breaks image", items[items.group == "image_right_fusion_wrong"].drop_duplicates("image_path").head(1)),
        ("fusion breaks text", items[items.group == "text_right_fusion_wrong"].drop_duplicates("image_path").head(1)),
    ], "a3_examples_disagreement", 1)
    out["example_ids"] = {
        "correct": list(high.iloc[[0, 3, 6, 9]].item_id), "low_confidence_correct": list(low.item_id),
        "low_confidence_correct_conf": list(low.fusion_conf.round(3))}

    (REPORT / "report_stats.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(agg.round(4).to_string())
    print(json.dumps({k: out[k] for k in ("paired", "seed_range_f1_pp")}, indent=1, default=str))


if __name__ == "__main__":
    main()
