"""4번 벽 전달 폴더(final_wall4)를 주하에게 줄 zip 으로 묶는다. 묶기 전에 인수인계 문서 HANDOVER.md 를 다시 만든다 (make_handover4.py: 실제 파일 값으로 표를 채우고 홀드에 face_label 을 넣음).
  순서: export_wall4.py (폴더를 새로 만듦) → apply_grips4.py (입구) → push_faces.py (누르는 면·벽 판) → apply_friction4.py (마찰) → 이 스크립트
  zip 안의 문서는 HANDOVER.md 하나만 둔다. 일반 명세(시뮬전달_데이터명세.md)는 예전 폴더(final/) 예시가 섞여 있어 넣지 않는다.
  우리 3D 만으로 만든 예전 폴더(final/)의 zip 은 이름이 다르다: 1102-01_검정빨강벽_시뮬전달_우리3D.zip (apply_relief.py, set_floor_bkred.py 가 만듦)
사용: python scripts/mesh3d/zip_wall4.py"""
import os, sys
if os.environ.get("WALL4_ALLOW_OVERWRITE") != "1": sys.exit("이 스크립트는 주하에게 이미 준 폴더(final_wall4/ 와 처음 zip)를 덮어씁니다. 11/13 부터는 final_wall4_v3/ 를 씁니다 (export_wall4_v3.py). 정말 다시 만들려면 WALL4_ALLOW_OVERWRITE=1 을 주고 돌리세요.")
import json, os, subprocess, sys, zipfile
D = "out/mesh3d/bkred_1102/final_wall4/"; ZIP = "out/mesh3d/1102-01_4번벽_빨강문제_시뮬전달.zip"; TOP = "1102-01_wall4_final"
subprocess.run([sys.executable, "-X", "utf8", os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_handover4.py")], check=True)
if os.path.exists(D + "DATA_SPEC.md"): os.remove(D + "DATA_SPEC.md")
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for r, _, fs in os.walk(D):
        for f in fs: z.write(os.path.join(r, f), os.path.join(TOP, os.path.relpath(os.path.join(r, f), D)).replace("\\", "/"))
z = zipfile.ZipFile(ZIP); names = z.namelist()
P = json.loads(z.read(TOP + "/sim_export/problems/1102-01-P2.json")); W = json.loads(z.read(TOP + "/sim_export/holds_wall_cm.json"))
cnt = lambda J: (sum(len(h.get("grips", [])) for h in J["holds"]), sum(bool(h.get("grips")) for h in J["holds"]), [h.get("source_id") or h["hold_id"] for h in J["holds"] if h.get("no_grip")])
print("zip %.1f MB, 파일 %d개, 문서 %s" % (os.path.getsize(ZIP) / 2**20, len(names), [n.split("/")[-1] for n in names if n.endswith(".md")]))
print("  문제 파일 입구 %d개 / 홀드 %d개 / 턱 없음 %s" % cnt(P)); print("  벽 공통 입구 %d개 / 홀드 %d개 / 턱 없음 %s" % cnt(W))
print("  홀드 %d개 (target %d), 중력 %s, 바닥 %s, 누르는 면 %d개, 벽 판 %d장, 마찰 발 %s 손 %s" % (len(P["holds"]), sum(h["role"] == "target" for h in P["holds"]), P["wall"]["gravity_unit_in_wall_frame"], P["wall"]["floor_plane"]["offset_cm"],
      sum(len(h.get("push_faces", [])) for h in P["holds"]), len(P["wall"].get("panels", [])), P["wall"].get("friction", {}).get("foot"), P["wall"].get("friction", {}).get("hand")))
