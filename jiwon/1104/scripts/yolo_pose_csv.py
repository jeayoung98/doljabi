"""자동추출 때 뽑아둔 YOLO 포즈(클라이머 1명) → 영상별 프레임 CSV + 목록 index.csv + zip

  python yolo_pose_csv.py   (서버 ~/jiwon_1103 에서)  →  out/yolo_pose/*.csv, out/yolo_pose.zip

프레임 CSV: frame, time_sec, 관절 17개 × (x, y, conf). x·y는 원본 영상 픽셀(세로 영상은 세운 방향),
conf는 YOLO 신뢰도(0~1, visibility 역할). 클라이머가 안 잡힌 프레임은 빈 칸.
"""
import csv, glob, json, os, zipfile
import numpy as np
import seq_autolabel as S

NAMES = ['nose','l_eye','r_eye','l_ear','r_ear','l_shoulder','r_shoulder','l_elbow','r_elbow',
         'l_wrist','r_wrist','l_hip','r_hip','l_knee','r_knee','l_ankle','r_ankle']   # COCO 17
OUT = 'out/yolo_pose'

drive = {f['name']: f['id'] for f in json.load(open('drive_files.json', encoding='utf-8'))}
done = json.load(open('out/watch_done.json'))
os.makedirs(OUT, exist_ok=True)
idx = []
for p in sorted(glob.glob('videos/*')):
    if not p.lower().endswith(S.VIDEO_EXT): continue
    vid = S.file_id(p)
    k = os.path.join('out/pose', vid + '.npz')
    if vid not in done or not os.path.exists(k): continue
    d = np.load(k); kp, fps, (W, H) = d['kp'], float(d['fps']), d['wh']
    name = os.path.basename(p)
    with open(os.path.join(OUT, vid + '.csv'), 'w', newline='') as o:
        w = csv.writer(o)
        w.writerow(['frame', 'time_sec'] + [f'{n}_{c}' for n in NAMES for c in ('x', 'y', 'conf')])
        for f, row in enumerate(kp):
            vals = ['' if np.isnan(v) else f'{v:.1f}' if j % 3 < 2 else f'{v:.3f}' for j, v in enumerate(row.reshape(-1))]
            w.writerow([f, f'{f / fps:.3f}'] + vals)
    seen = ~np.isnan(kp[:, :, 0]).all(1)
    idx.append({'video_id': vid, 'file_name': name, 'drive_id': drive.get(name, ''), 'csv': vid + '.csv', 'fps': round(fps, 3),
                'width': int(W), 'height': int(H), 'frames': len(kp), 'climber_frames': int(seen.sum())})
with open(os.path.join(OUT, 'index.csv'), 'w', newline='', encoding='utf-8-sig') as o:
    w = csv.DictWriter(o, list(idx[0])); w.writeheader(); w.writerows(idx)
with zipfile.ZipFile('out/yolo_pose.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(OUT)): z.write(os.path.join(OUT, f), f)
print(f'영상 {len(idx)}개 · 프레임 {sum(r["frames"] for r in idx)}개 → out/yolo_pose.zip ({os.path.getsize("out/yolo_pose.zip") / 1e6:.0f}MB)')
