#!/usr/bin/env bash
# 다른 compute 프로세스가 하나도 없는 GPU가 IDLE_MIN분 연속으로 비어 있으면 그 GPU에서 전체 측정을 돌린다.
# (공유 GPU에서 잰 값은 흔들리므로. 결과 json의 other_processes로 측정 중 공유 여부를 다시 확인할 수 있다)
#   bash benchmark/run_when_idle.sh            # asr_models/run_all.sh -> run_all.sh (Whisper 지연)
set -uo pipefail
cd "$(dirname "$0")/.."
IDLE_MIN=${IDLE_MIN:-5}
declare -A streak
while true; do
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  pick=""
  while IFS=, read -r idx uuid; do
    uuid=${uuid// /}
    if grep -q "$uuid" <<<"$busy"; then streak[$idx]=0; else streak[$idx]=$(( ${streak[$idx]:-0} + 1 )); fi
    if (( ${streak[$idx]} >= IDLE_MIN )) && [[ -z "$pick" ]]; then pick=$idx; fi
  done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
  [[ -n "$pick" ]] && break
  sleep 60
done
echo "$(date '+%F %T') GPU $pick idle ${IDLE_MIN}min -> start"
GPU=$pick bash benchmark/asr_models/run_all.sh; echo "asr_models exit $?"
GPU=$pick bash benchmark/run_all.sh; echo "whisper exit $?"
echo "$(date '+%F %T') done"
