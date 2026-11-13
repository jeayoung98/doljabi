#!/usr/bin/env bash
# e벽 dense 가 끝난 뒤, 카메라 맞추기가 끝난 벽부터 영상 프레임 절반 dense(run_cde_dense_half.sh)를 이어 돌린다 (GPU 3번만, 한 번에 한 벽).
# 사진이 80% 이상 들어간 벽만 진행.   사용 (서버 ~/hold3d/cde):  nohup bash auto_dense_cde2.sh d c > auto2.log 2>&1 &
cd "$(dirname "$0")"
while pgrep -u $USER -f "run_cde_server.sh dense" > /dev/null; do sleep 20; done
DONE=""
while [ $(echo $DONE | wc -w) -lt $# ]; do
  for W in "$@"; do
    case " $DONE " in *" $W "*) continue;; esac
    grep -qE "입력|실패" sparse_$W.log 2>/dev/null || continue
    R=$(grep "Registered images" sparse_$W.log | grep -o '[0-9]*$' | tail -1); N=$(grep "입력" sparse_$W.log | grep -o '[0-9]*' | tail -1); DONE="$DONE $W"
    if [ -n "$R" ] && [ -n "$N" ] && [ $((R * 100)) -ge $((N * 80)) ]; then
      echo "$W: $R/$N 장 → 절반 dense 시작 $(date +%T)"; sleep 30
      bash run_cde_dense_half.sh $W >> dense.log 2>&1
    else echo "$W: $R/$N 장 → 보류 (사람이 확인)"; fi
  done
  sleep 20
done
echo "== auto 끝 $(date +%T)"
