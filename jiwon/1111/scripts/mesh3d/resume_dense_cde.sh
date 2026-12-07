#!/usr/bin/env bash
# 중간에 멈춘 dense 를 이어서 돌린다 (H200 서버 GPU 3번만, 작업 8개). 이미 만든 깊이 지도는 COLMAP 이 건너뛴다.
# 멈출 때 쓰다 만 파일은 머리말에 적힌 크기와 실제 크기를 견줘서 지운다 (지운 것만 다시 계산됨).
#   사용 (서버 ~/hold3d/cde):  nohup bash resume_dense_cde.sh d >> dense.log 2>&1 &
#                              bash resume_dense_cde.sh check d        파일 검사만 하고 끝
cd "$(dirname "$0")"
export PATH=~/envs/hold3d/bin:$PATH
G=3; [ -z "$GD" ] && GD=$G,$G,$G,$G,$G,$G,$G,$G
CHECK=0; [ "$1" = check ] && CHECK=1 && shift
for W in "$@"; do
  WS=$W/colmap
  python - $WS/dense/stereo <<'EOF'
import glob, os, sys
n = bad = 0
for f in glob.glob(sys.argv[1] + "/*_maps/**/*.bin", recursive=True):
    n += 1
    with open(f, "rb") as o: p = o.read(64).split(b"&")
    try: ok = os.path.getsize(f) == sum(len(x) + 1 for x in p[:3]) + int(p[0]) * int(p[1]) * int(p[2]) * 4
    except Exception: ok = False
    if not ok: os.remove(f); bad += 1
print("   깊이·법선 파일 %d 개 검사, 쓰다 만 파일 %d 개 지움" % (n, bad))
EOF
  echo "   $W: 1차 $(find $WS/dense/stereo/depth_maps -name '*photometric.bin' | wc -l) 장, 2차 $(find $WS/dense/stereo/depth_maps -name '*geometric.bin' | wc -l) 장 / 전체 $(find $WS/dense/images -name '*.jpg' | wc -l) 장"
  [ $CHECK = 1 ] && continue
  echo "== $W: dense 이어서, GPU 작업 $GD $(date +%T)"
  colmap patch_match_stereo --workspace_path $WS/dense --PatchMatchStereo.geom_consistency true --PatchMatchStereo.gpu_index $GD >> $WS/log.txt 2>&1
  echo "== $W: 점 합치기 $(date +%T)"
  colmap stereo_fusion --workspace_path $WS/dense --output_path $WS/dense/fused.ply >> $WS/log.txt 2>&1
  grep "Number of fused" $WS/log.txt | tail -1 | sed 's/.*\] /   /'
done
echo "== 끝 $(date +%T)"
