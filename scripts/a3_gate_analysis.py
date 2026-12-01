"""Phân bố giá trị gate g của gated fusion trên tập test (g = trọng số dành cho ảnh, 1 - g cho title).

Đọc predictions.csv của gated fusion (có cột gate; gate vector đã lấy trung bình theo chiều) và, nếu có,
items.csv của scripts/a3_modality_analysis.py chạy trên cùng file dự đoán (để biết item nào ảnh/title mâu thuẫn,
nhóm đúng/sai). Ghi histogram, bảng g theo lớp và theo nhóm, và gate_analysis.md.
    python -m scripts.a3_gate_analysis --pred <run>/evaluation_best_test/predictions.csv --items <analysis>/items.csv
"""
from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from src.a3.data import repo_path
from src.a3.engine import write_csv, write_json


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def stats(values):
    if not values:
        return {"n": 0}
    q = statistics.quantiles(values, n=10) if len(values) > 1 else [values[0]] * 9
    return {"n": len(values), "mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values), "p10": q[0], "median": statistics.median(values), "p90": q[8], "max": max(values),
            "share_image_dominant": sum(v > 0.5 for v in values) / len(values)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True)
    p.add_argument("--items", help="items.csv của a3_modality_analysis cho cùng file dự đoán")
    p.add_argument("--out", default="results/a3/gated")
    p.add_argument("--label", default="gated fusion")
    args = p.parse_args()
    out = repo_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(repo_path(args.pred))
    if not rows or "gate" not in rows[0]:
        raise SystemExit(f"{args.pred} không có cột gate")
    gate = {r["item_id"]: float(r["gate"]) for r in rows}
    overall = stats(list(gate.values()))

    by_class = defaultdict(list)
    for r in rows:
        by_class[r["product_type"]].append(float(r["gate"]))
    per_class = [{"class": c, **stats(v)} for c, v in sorted(by_class.items())]
    correct = stats([float(r["gate"]) for r in rows if r["correct"] == "True"])
    wrong = stats([float(r["gate"]) for r in rows if r["correct"] != "True"])

    by_group, by_follow = [], []
    if args.items and Path(repo_path(args.items)).is_file():
        items = read_rows(repo_path(args.items))
        groups, follows = defaultdict(list), defaultdict(list)
        for it in items:
            g = gate[it["item_id"]]
            groups[it["group"]].append(g)
            if it["unimodal_agree"] == "False":
                follows[it["fusion_follows"]].append(g)
            groups["(ảnh và title đồng ý)" if it["unimodal_agree"] == "True" else "(ảnh và title mâu thuẫn)"].append(g)
        by_group = [{"group": k, **stats(v)} for k, v in sorted(groups.items())]
        by_follow = [{"fusion_follows": k, **stats(v)} for k, v in sorted(follows.items())]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(list(gate.values()), bins=40, range=(0, 1), color="#285F83")
    ax.axvline(0.5, color="#DDA24E", linestyle="--", label="g = 0.5 (cân bằng)")
    ax.set(xlabel="g (trọng số dành cho ảnh)", ylabel="Số item test", title=f"Phân bố gate, {args.label}, tập test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "gate_histogram.png", dpi=150)
    plt.close(fig)

    write_csv(out / "gate_per_class.csv", per_class)
    if by_group:
        write_csv(out / "gate_by_group.csv", by_group)
    write_json(out / "gate_summary.json", {"overall": overall, "correct": correct, "wrong": wrong,
                                            "per_class": per_class, "by_group": by_group, "by_follow": by_follow,
                                            "predictions": str(args.pred)})
    f = lambda x: f"{x:.3f}"
    lines = [f"## Phân bố gate ({args.label}, tập test)", "",
             f"Nguồn: `{args.pred}`. g là trọng số dành cho ảnh (1 − g cho title); gate vector lấy trung bình theo chiều. "
             "Histogram: `results/a3/gated/gate_histogram.png`.", "",
             f"- Toàn bộ {overall['n']} item: trung bình {f(overall['mean'])} ± {f(overall['std'])}, trung vị "
             f"{f(overall['median'])}, khoảng 10–90% [{f(overall['p10'])}, {f(overall['p90'])}], min {f(overall['min'])}, "
             f"max {f(overall['max'])}; {overall['share_image_dominant'] * 100:.1f}% item có g > 0.5 (nghiêng về ảnh).",
             f"- Fusion đúng: g trung bình {f(correct['mean'])} (n={correct['n']}); fusion sai: "
             f"{f(wrong['mean']) if wrong['n'] else '—'} (n={wrong['n']}).", "",
             "| Lớp | n | g trung bình | Độ lệch chuẩn | % g > 0.5 |", "|---|---|---|---|---|",
             *[f"| {r['class']} | {r['n']} | {f(r['mean'])} | {f(r['std'])} | {r['share_image_dominant'] * 100:.1f} |" for r in per_class]]
    if by_group:
        lines += ["", "g theo nhóm của phân tích modality (nhóm đúng/sai ảnh, title, fusion; và đồng ý/mâu thuẫn):", "",
                  "| Nhóm | n | g trung bình |", "|---|---|---|",
                  *[f"| {r['group']} | {r['n']} | {f(r['mean'])} |" for r in by_group]]
    if by_follow:
        lines += ["", "Trên các item ảnh và title mâu thuẫn, g trung bình theo việc fusion đoán trùng với ai:", "",
                  "| Fusion đoán trùng với | n | g trung bình |", "|---|---|---|",
                  *[f"| {r['fusion_follows']} | {r['n']} | {f(r['mean'])} |" for r in by_follow]]
    (out / "gate_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
