#!/usr/bin/env bash
# Launch independent runs, one logical CUDA device per process. No DDP.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
stage=${1:-smoke}
case "$stage" in smoke|main|replicate|all) ;; *) echo "smoke | main | replicate | all"; exit 2;; esac
mkdir -p runs/logs
exec 9>runs/launch.lock
flock -n 9 || { echo 'another launcher is active'; exit 1; }
python prepare.py
python selftest.py
IFS=, read -ra cards <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
test "${#cards[@]}" = 4
test "$(printf '%s\n' "${cards[@]}" | sort -u | wc -l)" = 4
for card in "${cards[@]}"; do
 CUDA_VISIBLE_DEVICES="$card" python -c 'import torch; assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name()); assert torch.cuda.mem_get_info()[0]>18*1024**3,"less than 18 GiB free"'
done
stamp=$(date -u +%Y%m%dT%H%M%SZ)
job(){
 export CUDA_VISIBLE_DEVICES="$1"
 local split="$2" arm="$3" seed="$4" mode="$5"
 local out="runs/$split/$arm/$seed"
 if test "$mode" = smoke; then
   python runner.py smoke "$split" "$arm" "$seed" || return 1
   return 0
 fi
 if test -e "$out/results/COMPLETE"; then
   python -c 'import sys; from prepare import digest; from pathlib import Path; d=Path(sys.argv[1]); assert digest(d/"predictions.jsonl")== (d/"results/COMPLETE").read_text().strip()' "$out" || return 1
   return 0
 fi
 if ! test -f "$out/trained.json"; then
   if test -e "$out/last.pt"; then
     python runner.py resume "$split" "$arm" "$seed" || return 1
   else
     python runner.py train "$split" "$arm" "$seed" || return 1
   fi
 fi
 if ! test -e "$out/generation.json"; then
   python runner.py test "$split" "$arm" "$seed" || return 1
 fi
 python score.py "$split" "$arm" "$seed" || return 1
}
wave(){
 local seed="$1" mode="$2" split="$3" rc=0 i
 local arms=(base clip align placebo) pids=()
 for i in 0 1 2 3; do
    echo "$mode GPU ${cards[i]} $split ${arms[i]} $seed"
    job "${cards[i]}" "$split" "${arms[i]}" "$seed" "$mode" >"runs/logs/${stamp}_${mode}_${split}_${arms[i]}_${seed}.log" 2>&1 &
    pids+=("$!")
 done
 for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
 if test "$rc" != 0; then echo "Failed wave; inspect runs/logs. No later wave started."; return 1; fi
}
wave 312 smoke by_text
if test "$stage" = smoke; then echo SMOKE_OK; exit 0; fi
case "$stage" in main) seeds=(312);; replicate) seeds=(313 314);; all) seeds=(312 313 314);; esac
for seed in "${seeds[@]}"; do
 for split in by_text by_subject; do wave "$seed" run "$split"; done
done
python report.py
echo COMPLETE
