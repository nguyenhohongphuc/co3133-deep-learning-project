#!/usr/bin/env bash
# Hàng chờ train/evaluate cho improved fusion (gated) A3, chạy một mạch không cần người trông.
#
# Thứ tự (đã thống nhất):
#   1. simple fusion seed 42 (train lại trên máy này, làm mốc)
#   2. lưới gated seed 42: gate ∈ {scalar, vector} × λ ∈ {0.3, 1.0}
#   3. chọn cấu hình gated CHỈ theo val macro-F1 của lưới  -> results/a3/gated/selection.json
#   4. fixed gate (g = 0.5) seed 42 với λ đã chọn (ablation learned vs fixed)
#   5. test: simple s42, gated đã chọn s42, fixed s42 (chỉ sau khi đã chọn) + phân tích modality + phân bố gate
#   6. simple + gated đã chọn, seed 43 (train rồi test)
#   7. simple + gated đã chọn, seed 44 — BỎ nếu lần train đầu (bước 1) mất quá 20 phút
#
# Quy tắc: mỗi lần chạy một log riêng trong results/a3/gated/logs/; lần nào lỗi thì ghi lại và chạy tiếp;
# không ghi đè output cũ (train từ chối thư mục không rỗng; log trùng tên thì thêm thời điểm);
# không xoá, không commit. Sau mỗi bước cập nhật results/a3/gated/STATUS.md.
#
# Chạy từ thư mục gốc repo (PY = python của env co3133):
#   PY=/c/Users/.../envs/co3133/python.exe nohup bash scripts/a3_gated_queue.sh > results/a3/gated/queue.log 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
G=results/a3/gated
LOGS=$G/logs
RUNS=$G/runs.tsv
LIMIT=1200                      # 20 phút
mkdir -p "$LOGS"
[ -f "$RUNS" ] || printf 'step\tname\tkind\tstatus\tstart\tend\tseconds\texit\tlog\n' > "$RUNS"

note() { echo "[$(date '+%F %T')] $*"; }
status() { "$PY" -m scripts.a3_gated_status > /dev/null 2>&1 || note "cảnh báo: không cập nhật được STATUS.md"; }
record() {  # step name kind status t0 t1 rc log
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$(date -d "@$5" '+%F %T')" \
    "$(date -d "@$6" '+%F %T')" "$(($6 - $5))" "$7" "$8" >> "$RUNS"
}
run() {  # step name kind command...
  local step=$1 name=$2 kind=$3; shift 3
  local log="$LOGS/${kind}_${name}.log"
  [ -e "$log" ] && log="$LOGS/${kind}_${name}_$(date +%Y%m%d-%H%M%S).log"
  local t0; t0=$(date +%s)
  note "START $step $kind $name"
  "$@" > "$log" 2>&1
  local rc=$? t1; t1=$(date +%s)
  local st=ok; [ "$rc" -eq 0 ] || st=FAILED
  record "$step" "$name" "$kind" "$st" "$t0" "$t1" "$rc" "$log"
  note "END   $step $kind $name -> $st ($((t1 - t0)) s, log $log)"
  status
  LAST_SECONDS=$((t1 - t0))
  return "$rc"
}
skip() {  # step name kind lý_do
  local t; t=$(date +%s)
  record "$1" "$2" "$3" "skipped: $4" "$t" "$t" "-" "-"
  note "SKIP  $1 $3 $2 ($4)"
}
train() {  # step name config overrides...
  local step=$1 name=$2 cfg=$3; shift 3
  run "$step" "$name" train "$PY" -m scripts.a3_train_fusion "$cfg" --output-dir "outputs/a3_fusion/$name" --set "$@"
}
test_eval() {  # step name
  if [ -f "outputs/a3_fusion/$2/best.pt" ]; then
    run "$1" "$2" test "$PY" -m scripts.a3_evaluate_fusion "outputs/a3_fusion/$2/best.pt" --split test
  else
    skip "$1" "$2" test "không có best.pt (train lỗi hoặc chưa chạy)"
  fi
}

note "Bắt đầu hàng chờ gated fusion. Python: $PY"
"$PY" -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# 1. simple fusion seed 42 (mốc)
train 1 concat_seed42_cuda configs/a3_fusion.yaml seed=42
FIRST_SECONDS=$LAST_SECONDS
note "Lần train đầu mất $FIRST_SECONDS s (ngưỡng bỏ seed 44: $LIMIT s)"

# 2. lưới gated seed 42
for gate in scalar vector; do
  for lam in 0.3 1.0; do
    train 2 "gated_${gate}_lam${lam}_seed42" configs/a3_fusion_gated.yaml model.gate=$gate train.aux_weight=$lam seed=42
  done
done

# 3. chọn theo val macro-F1 (chỉ nhìn validation)
"$PY" - <<'EOF'
import json
from pathlib import Path
grid = [(g, l) for g in ("scalar", "vector") for l in ("0.3", "1.0")]
rows = []
for gate, lam in grid:
    name = f"gated_{gate}_lam{lam}_seed42"
    p = Path("outputs/a3_fusion") / name / "training_summary.json"
    if p.is_file():
        rows.append({"name": name, "gate": gate, "aux_weight": float(lam),
                     "val_macro_f1": json.loads(p.read_text())["best_val_macro_f1"]})
out = Path("results/a3/gated/selection.json")
if rows:
    best = max(rows, key=lambda r: r["val_macro_f1"])   # bằng nhau thì giữ cấu hình đứng trước trong lưới
    lam_txt = "0.3" if best["aux_weight"] == 0.3 else "1.0"
    sel = {"rule": "max val macro-F1 trên lưới seed 42; không dùng test", "candidates": rows,
           "chosen": best["name"], "gate": best["gate"], "aux_weight": best["aux_weight"],
           "val_macro_f1": best["val_macro_f1"], "fixed": f"gated_fixed_lam{lam_txt}_seed42",
           "chosen_base": f"gated_{best['gate']}_lam{lam_txt}"}
    out.write_text(json.dumps(sel, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Chọn:", sel["chosen"], sel["val_macro_f1"])
else:
    print("Không có lần train lưới nào thành công; bỏ các bước gated.")
EOF
status
if [ -f "$G/selection.json" ]; then
  CHOSEN=$("$PY" -c "import json;print(json.load(open('$G/selection.json'))['chosen'])")
  BASE=$("$PY" -c "import json;print(json.load(open('$G/selection.json'))['chosen_base'])")
  FIXED=$("$PY" -c "import json;print(json.load(open('$G/selection.json'))['fixed'])")
  LAM=$("$PY" -c "import json;print(json.load(open('$G/selection.json'))['aux_weight'])")
  note "Cấu hình chọn theo val: $CHOSEN (λ=$LAM); fixed gate: $FIXED"
  # 4. fixed gate seed 42
  train 4 "$FIXED" configs/a3_fusion_gated.yaml model.gate=fixed train.aux_weight=$LAM seed=42
else
  CHOSEN=""; BASE=""; FIXED=""
fi

# 5. test seed 42 (sau khi đã chọn) + phân tích
test_eval 5 concat_seed42_cuda
if [ -n "$CHOSEN" ]; then
  test_eval 5 "$CHOSEN"
  test_eval 5 "$FIXED"
fi
P_SIMPLE=outputs/a3_fusion/concat_seed42_cuda/evaluation_best_test/predictions.csv
if [ -f "$P_SIMPLE" ]; then
  run 5 simple_seed42_cuda analysis "$PY" -m scripts.a3_modality_analysis --fusion-pred "$P_SIMPLE" \
    --out "$G/analysis_simple_seed42_cuda"
fi
if [ -n "$CHOSEN" ] && [ -f "outputs/a3_fusion/$CHOSEN/evaluation_best_test/predictions.csv" ]; then
  P_GATED=outputs/a3_fusion/$CHOSEN/evaluation_best_test/predictions.csv
  run 5 gated_seed42 analysis "$PY" -m scripts.a3_modality_analysis --fusion-pred "$P_GATED" --out "$G/analysis_gated_seed42"
  run 5 gated_seed42 gate "$PY" -m scripts.a3_gate_analysis --pred "$P_GATED" \
    --items "$G/analysis_gated_seed42/items.csv" --out "$G" --label "$CHOSEN"
fi

# 6–7. thêm seed
SEEDS="43 44"
if [ "${FIRST_SECONDS:-0}" -gt "$LIMIT" ]; then
  SEEDS="43"
  skip 7 "seed44" train "lần train đầu mất ${FIRST_SECONDS}s > ${LIMIT}s"
fi
for s in $SEEDS; do
  step=$([ "$s" = 43 ] && echo 6 || echo 7)
  train "$step" "concat_seed${s}_cuda" configs/a3_fusion.yaml seed=$s
  test_eval "$step" "concat_seed${s}_cuda"
  if [ -n "$BASE" ]; then
    gate=$("$PY" -c "import json;print(json.load(open('$G/selection.json'))['gate'])")
    train "$step" "${BASE}_seed${s}" configs/a3_fusion_gated.yaml model.gate=$gate train.aux_weight=$LAM seed=$s
    test_eval "$step" "${BASE}_seed${s}"
  fi
done

status
note "Hàng chờ xong. Xem $G/STATUS.md"
