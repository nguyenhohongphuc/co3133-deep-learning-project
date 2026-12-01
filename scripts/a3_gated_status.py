"""Tổng hợp hàng chờ gated fusion (scripts/a3_gated_queue.sh) thành results/a3/gated/STATUS.md.

Chỉ đọc: runs.tsv (hàng chờ ghi), history/best_validation_metrics/training_summary/run_config của từng lần train,
evaluation_best_test/ của từng lần evaluate, và phân tích modality (nếu đã chạy). Chạy lúc nào cũng được.
    python -m scripts.a3_gated_status
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from src.a3.data import repo_path

GATED = repo_path("results/a3/gated")
RUNS = repo_path("outputs/a3_fusion")


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def read_rows(path):
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t" if path.suffix == ".tsv" else ","))


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def mean_std(values):
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]:.4f} (n=1)"
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f} (n={len(values)})"


def run_info(name):
    d = RUNS / name
    summary, best = read_json(d / "training_summary.json"), read_json(d / "best_validation_metrics.json")
    cfg = read_json(d / "run_config.json")
    hist = read_rows(d / "history.csv")
    best_epoch = None
    if hist and best:
        best_epoch = next((int(r["epoch"]) for r in hist if float(r["val_macro_f1"]) == best["macro_f1"]), None)
    test = read_json(d / "evaluation_best_test" / "metrics.json")
    return {"name": name, "dir": d, "summary": summary, "best": best, "cfg": cfg, "best_epoch": best_epoch,
            "epochs": len(hist), "test": test}


def describe(info):
    cfg = (info["cfg"] or {}).get("config", {})
    m, t = cfg.get("model", {}), cfg.get("train", {})
    if m.get("fusion", "concat") != "gated":
        return "simple (concat)"
    return f"gated {m.get('gate')}, λ={t.get('aux_weight')}"


def main():
    queue = read_rows(GATED / "runs.tsv")
    selection = read_json(GATED / "selection.json")
    lines = [
        "# A3: improved fusion (gated) — trạng thái hàng chờ", "",
        f"Cập nhật: {datetime.now():%Y-%m-%d %H:%M:%S}. Tạo bởi `scripts/a3_gated_status.py` từ hàng chờ "
        "`scripts/a3_gated_queue.sh`.", "",
        "Mọi lần train ở đây chạy trên **cùng máy (CUDA, RTX 4060 Laptop GPU, AMP bật)**. Simple fusion được train lại "
        "trên máy này (`concat_seed42_cuda`) làm mốc chính. Lưu ý: phân tích modality trong `results/a3/analysis/` và "
        "ablation che modality trong `results/a3/ablation/` dùng **checkpoint simple fusion cũ train trên Apple MPS** "
        "(`outputs/a3_fusion/concat_seed42`, checkpoint tải từ Drive `a3_fusion_checkponits/best.pt`), không phải các "
        "lần chạy trong file này.", "",
        "Chọn cấu hình gated **chỉ theo val macro-F1** của lưới λ ∈ {0.3, 1.0} × gate ∈ {scalar, vector} (seed 42); "
        "tập test chỉ được chạy sau khi đã chọn.", "",
        "## Các lần chạy", "",
        "| Bước | Lần chạy | Loại | Trạng thái | Thời gian (phút) | Log |", "|---|---|---|---|---|---|",
    ]
    for r in queue:
        secs = float(r["seconds"]) if r.get("seconds") else None
        lines.append(f"| {r['step']} | {r['name']} | {r['kind']} | {r['status']} | "
                     f"{'—' if secs is None else f'{secs / 60:.1f}'} | `{r['log']}` |")
    if not queue:
        lines.append("| — | chưa có lần chạy nào | | | | |")

    # Bảng val: mọi lần train có kết quả.
    trained = [r["name"] for r in queue if r["kind"] == "train"]
    infos = {n: run_info(n) for n in dict.fromkeys(trained)}
    lines += ["", "## Validation (checkpoint tốt nhất theo val macro-F1)", "",
              "| Lần chạy | Cấu hình | Seed | Val accuracy | Val macro-F1 | Epoch tốt nhất / đã chạy | Thời gian train (phút) | Tham số |",
              "|---|---|---|---|---|---|---|---|"]
    for n, info in infos.items():
        if not info["best"]:
            lines.append(f"| {n} | | | chưa có | | | | |")
            continue
        cfg = info["cfg"] or {}
        params = cfg.get("parameters")
        minutes = info["summary"]["training_seconds"] / 60 if info["summary"] else None
        lines.append(f"| {n} | {describe(info)} | {cfg.get('config', {}).get('seed', '—')} | {fmt(info['best']['accuracy'])} | "
                     f"{fmt(info['best']['macro_f1'])} | {info['best_epoch']} / {info['epochs']} | {fmt(minutes, 1)} | "
                     f"{f'{params:,}' if isinstance(params, int) else '—'} |")
    if selection:
        lines += ["", f"**Cấu hình gated được chọn theo val:** `{selection['chosen']}` "
                  f"(gate {selection['gate']}, λ={selection['aux_weight']}, val macro-F1 {selection['val_macro_f1']:.4f}). "
                  f"Fixed gate (ablation) dùng cùng λ."]

    # Bảng test.
    tested = [n for n, i in infos.items() if i["test"]]
    lines += ["", "## Test", "",
              "| Lần chạy | Cấu hình | Test accuracy | Test macro-F1 | Thời gian suy luận (s) | ms/mẫu | Gate trung bình |",
              "|---|---|---|---|---|---|---|"]
    for n in tested:
        t = infos[n]["test"]
        g = t.get("gate")
        lines.append(f"| {n} | {describe(infos[n])} | {fmt(t['accuracy'])} | {fmt(t['macro_f1'])} | {t['seconds']:.1f} | "
                     f"{1000 * t['seconds'] / t['samples']:.2f} | {fmt(g['mean'], 3) if g else '—'} |")
    if not tested:
        lines.append("| — | chưa chạy test | | | | | |")

    # So sánh 2 bước (seed 42) và mean ± std theo seed.
    if selection:
        def test_of(n):
            return infos.get(n, {}).get("test") if n in infos else None
        simple, fixed, learned = test_of("concat_seed42_cuda"), test_of(selection["fixed"]), test_of(selection["chosen"])
        def delta(a, b):
            return "—" if not (a and b) else f"{(b['macro_f1'] - a['macro_f1']) * 100:+.2f} điểm macro-F1, {(b['accuracy'] - a['accuracy']) * 100:+.2f} điểm accuracy"
        lines += ["", "## So sánh theo 2 bước (test, seed 42)", "",
                  f"1. Simple → fixed gate (tác dụng của 2 đầu phụ và phép chiếu, gate cố định 0.5): {delta(simple, fixed)}.",
                  f"2. Fixed gate → learned gate (tác dụng của gate học được): {delta(fixed, learned)}.",
                  f"Tổng simple → learned gate: {delta(simple, learned)}.",
                  "Chỉ một seed cho bước 1 (fixed gate chỉ chạy seed 42), nên chênh lệch nhỏ cần đọc cùng bảng nhiều seed dưới đây."]
        groups = defaultdict(lambda: {"acc": [], "f1": [], "names": []})
        for n, info in infos.items():
            if not info["test"]:
                continue
            key = "simple" if n.startswith("concat_seed") else ("learned" if n.startswith(selection["chosen"].rsplit("_seed", 1)[0] + "_seed") else None)
            if key:
                groups[key]["acc"].append(info["test"]["accuracy"]); groups[key]["f1"].append(info["test"]["macro_f1"])
                groups[key]["names"].append(n)
        lines += ["", "## Nhiều seed (test, mean ± độ lệch chuẩn mẫu)", "",
                  "| Model | Accuracy | Macro-F1 | Các lần chạy |", "|---|---|---|---|"]
        for key, label in (("simple", "Simple fusion"), ("learned", f"Gated ({selection['gate']}, λ={selection['aux_weight']})")):
            g = groups.get(key)
            lines.append(f"| {label} | {mean_std(g['acc']) if g else '—'} | {mean_std(g['f1']) if g else '—'} | "
                         f"{', '.join(g['names']) if g else '—'} |")

    # Phân bố gate và phân tích modality.
    gate_md = GATED / "gate_analysis.md"
    if gate_md.is_file():
        lines += ["", gate_md.read_text(encoding="utf-8")]
    for tag in ("simple_seed42_cuda", "gated_seed42"):
        s = read_json(GATED / f"analysis_{tag}" / "summary.json")
        if s:
            c = s["conflict"]
            e = next((g for g in s["fusion_error_groups"] if g["code"] == "E"), None)
            lines += [f"- Phân tích modality `{tag}` (`results/a3/gated/analysis_{tag}/summary.md`): trên {c['n_conflict']} item "
                      f"ảnh và title mâu thuẫn, fusion đúng {c['fusion_accuracy_on_conflict']}%, chọn đúng "
                      f"{c['fusion_picks_the_right_one_percent']}% khi chỉ một modality đúng; nhóm lỗi E "
                      f"(ảnh và title đều đúng, fusion sai): {e['items'] if e else '—'} item."]
    (GATED / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((GATED / "STATUS.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
