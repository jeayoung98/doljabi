#!/usr/bin/env bash
# 1102 검정·빨강 벽 최종본 한 번에: 문제별 홀드 나누기 → 홀드 고해상도·벽 줄이기 → 아웃라인 도구 배경 → 전달 zip
#   아웃라인(outline_tool.html 에서 저장한 outlines_1102-01.json)을 out/mesh3d/bkred_1102/ 에 두면 반영된다.
#   사용: bash scripts/mesh3d/run_bkred_final.sh
set -e
PY=${PY:-C:/Users/SSAFY/miniforge3/envs/computer_vision/python.exe}
B=out/mesh3d/bkred_1102
mkdir -p $B/final; date +%s > $B/final/build_id.txt   # 홀드 번호 체계가 바뀜을 3D 편집 쪽에 알림
rm -f $B/final/relief_applied.json $B/final/relief_vlabels.u16 $B/final/sim_export/holds_meta_base.json   # 홀드 번호가 새로 매겨지므로 3D 편집용 보관본은 버림
$PY -X utf8 scripts/mesh3d/build_bkred_final.py | grep -vE "^[KR][0-9]+ (black|red) 면"
$PY -X utf8 scripts/mesh3d/check_bkred_roles.py 2>/dev/null
# 홀드 메시: 기본은 예전 방식(원본 점 Poisson 고해상도 + 그린 외곽선으로 자르기, refine_holds_hires.py) — 11/11 이걸로 되돌림.
#   HOLD_MESH=outline 이면 외곽선 높이면(outline_holds_mesh.py) + 볼륨 각진 입체(volume_lowpoly.py) — 모양이 무너지는 홀드가 있어 기본에서 뺌
if [ "${HOLD_MESH:-hires}" = outline ]; then $PY -X utf8 scripts/mesh3d/outline_holds_mesh.py; $PY -X utf8 scripts/mesh3d/volume_lowpoly.py 2>&1 | grep -v Warning
else $PY -X utf8 scripts/mesh3d/refine_holds_hires.py 2>&1 | grep -viE "warning|IsoSurface|bad average"; fi
$PY -X utf8 scripts/mesh3d/render_front.py $B/final --ppc 3 --cloud $B/merged_photo_video.ply --frame $B/final/frame.json
$PY -X utf8 scripts/mesh3d/export_viewer3d.py $B/final
cp scripts/mesh3d/outline_tool.html scripts/mesh3d/problem_viewer3d.html $B/final/
[ -f $B/ref_IMG_0088.jpg ] || cp $B/final_before_hires/ref_IMG_0088.jpg $B/ 2>/dev/null || true
cp $B/ref_*.jpg $B/refs.json $B/final/ 2>/dev/null || true
cp out/mesh3d/시뮬전달_데이터명세.md $B/final/DATA_SPEC.md
rm -f out/mesh3d/1102-01_검정빨강벽_시뮬전달.zip
$PY -X utf8 -c "
import zipfile, os
src='$B/final'; out='out/mesh3d/1102-01_검정빨강벽_시뮬전달.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for r,_,fs in os.walk(src):
        for f in fs: z.write(os.path.join(r,f), os.path.join('1102-01_final', os.path.relpath(os.path.join(r,f),src)))
print('zip', round(os.path.getsize(out)/2**20,1),'MB')"
