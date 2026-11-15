#!/usr/bin/env bash
# 벽마다 카메라 맞추기(sparse)가 끝나는 대로, 사진이 80% 이상 들어간 벽은 dense 를 이어 돌린다 (GPU 3번만, 작업 8개, 한 번에 한 벽).
#   사용 (서버 ~/hold3d/cde):  nohup bash auto_dense_cde.sh c d e > auto.log 2>&1 &
cd "$(dirname "$0")"
DONE=""
while [ $(echo $DONE | wc -w) -lt $# ]; do
  for W in "$@"; do
    case " $DONE " in *" $W "*) continue;; esac
    grep -qE "입력|실패" sparse_$W.log 2>/dev/null || continue
    R=$(grep "Registered images" sparse_$W.log | grep -o '[0-9]*$' | tail -1); N=$(grep "입력" sparse_$W.log | grep -o '[0-9]*' | tail -1); DONE="$DONE $W"
    if [ -n "$R" ] && [ -n "$N" ] && [ $((R * 100)) -ge $((N * 80)) ]; then
      echo "$W: $R/$N 장 → dense 시작 $(date +%T)"; sleep 30
      GD=3,3,3,3,3,3,3,3 bash run_cde_server.sh dense $W >> dense.log 2>&1
    else echo "$W: $R/$N 장 → 보류 (사람이 확인)"; fi
  done
  sleep 20
done
echo "== auto 끝 $(date +%T)"
