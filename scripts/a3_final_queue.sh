#!/usr/bin/env bash
# Hàng chờ bổ sung cho bảng chính A3 (3 seed cho mọi model), chạy một mạch không cần người trông.
#
#   1. image-only matched (configs/a3_image_only_matched.yaml), seed 42, 43, 44: train rồi test
#   2. text-only (configs/a3_text_only.yaml, code không đổi), seed 43, 44: train rồi test
#      (config chỉ khác seed: results/a3/final/configs/a3_text_only_seed{43,44}.yaml)
#   3. fixed gate (g = 0.5, λ = 0.3 như lần chọn theo val), seed 43, 44: train rồi test
#   4. phân tích modality với image-only matched + text-only + simple fusion CUDA (seed 42)
#      -> results/a3/analysis_matched_seed42 (bản cũ results/a3/analysis giữ nguyên)
#   5. results/a3/FINAL_SUMMARY.md
#
# Không có bước chọn cấu hình: mọi cấu hình đã chốt trước (matched theo fusion, fixed gate theo selection.json),
# nên test chạy ngay sau mỗi lần train.
# Quy tắc: mỗi lần chạy một log riêng trong results/a3/final/logs/; lần nào lỗi thì ghi lại và chạy tiếp;
# output_dir đã tồn tại thì BỎ QUA (không ghi đè); không xoá, không commit.
#
# Chạy từ gốc repo:
#   PY=/c/Users/.../envs/co3133/python.exe nohup bash scripts/a3_final_queue.sh > results/a3/final/queue.log 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
F=results/a3/final
LOGS=$F/logs
RUNS=$F/runs.tsv
mkdir -p "$LOGS"
[ -f "$RUNS" ] || printf 'step\tname\tkind\tstatus\tstart\tend\tseconds\texit\tlog\n' > "$RUNS"

note() { echo "[$(date '+%F %T')] $*"; }
summary() { "$PY" -m scripts.a3_final_summary > /dev/null 2>&1 || note "cảnh báo: không cập nhật được FINAL_SUMMARY.md"; }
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
  return "$rc"
}
skip() {  # step name kind lý_do
  local t; t=$(date +%s)
  record "$1" "$2" "$3" "skipped: $4" "$t" "$t" "-" "-"
  note "SKIP  $1 $3 $2 ($4)"
}
fresh() {  # step name kind dir -> 0 nếu dir chưa tồn tại; ngược lại ghi skip
  if [ -e "$4" ]; then skip "$1" "$2" "$3" "$4 đã tồn tại, không ghi đè"; return 1; fi
}

note "Bắt đầu hàng chờ bổ sung A3. Python: $PY"
"$PY" -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# 1. image-only matched
for s in 42 43 44; do
  name=a3_image_matched_seed$s; out=outputs/$name
  if fresh 1 "$name" train "$out"; then
    run 1 "$name" train "$PY" -m scripts.a3_train_image configs/a3_image_only_matched.yaml \
      --workers 0 --seed "$s" --output-dir "$out"
  fi
  if [ -f "$out/best.pt" ] && [ ! -e "$out/test_metrics.json" ]; then
    run 1 "$name" test "$PY" -m scripts.a3_evaluate_image configs/a3_image_only_matched.yaml --seed "$s" --output-dir "$out"
  else
    skip 1 "$name" test "không có best.pt hoặc đã có test_metrics.json"
  fi
  summary
done

# 2. text-only seed 43, 44 (code không đổi)
for s in 43 44; do
  name=a3_text_only_seed$s; out=outputs/$name
  if fresh 2 "$name" train "$out"; then
    run 2 "$name" train "$PY" -m scripts.a3_train_text "$F/configs/a3_text_only_seed$s.yaml" --output-dir "$out"
  fi
  if [ -f "$out/best.pt" ] && [ ! -e "$out/evaluation_best_test" ]; then
    run 2 "$name" test "$PY" -m scripts.a3_evaluate_text "$out/best.pt" --split test
  else
    skip 2 "$name" test "không có best.pt hoặc đã có evaluation_best_test"
  fi
  summary
done

# 3. fixed gate seed 43, 44 (λ = 0.3 theo results/a3/gated/selection.json)
LAM=$("$PY" -c "import json;print(json.load(open('results/a3/gated/selection.json'))['aux_weight'])")
for s in 43 44; do
  name=gated_fixed_lam${LAM}_seed$s; out=outputs/a3_fusion/$name
  if fresh 3 "$name" train "$out"; then
    run 3 "$name" train "$PY" -m scripts.a3_train_fusion configs/a3_fusion_gated.yaml --output-dir "$out" \
      --set model.gate=fixed train.aux_weight="$LAM" seed="$s"
  fi
  if [ -f "$out/best.pt" ] && [ ! -e "$out/evaluation_best_test" ]; then
    run 3 "$name" test "$PY" -m scripts.a3_evaluate_fusion "$out/best.pt" --split test
  else
    skip 3 "$name" test "không có best.pt hoặc đã có evaluation_best_test"
  fi
  summary
done

# 4. phân tích modality với image-only matched (bản cũ results/a3/analysis giữ nguyên)
P_IMG=outputs/a3_image_matched_seed42/test_predictions.csv
P_FUS=outputs/a3_fusion/concat_seed42_cuda/evaluation_best_test/predictions.csv
A=results/a3/analysis_matched_seed42
if [ -f "$P_IMG" ] && [ -f "$P_FUS" ] && fresh 4 analysis_matched_seed42 analysis "$A"; then
  run 4 analysis_matched_seed42 analysis "$PY" -m scripts.a3_modality_analysis --image-pred "$P_IMG" \
    --fusion-pred "$P_FUS" --out "$A"
elif [ ! -f "$P_IMG" ] || [ ! -f "$P_FUS" ]; then
  skip 4 analysis_matched_seed42 analysis "thiếu dự đoán test của image-only matched seed 42 hoặc simple fusion CUDA"
fi

# 5. tổng kết
run 5 final_summary summary "$PY" -m scripts.a3_final_summary
note "Hàng chờ xong. Xem results/a3/FINAL_SUMMARY.md"
