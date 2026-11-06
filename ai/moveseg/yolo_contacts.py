"""YOLO-pose 손목·발목으로 손발–홀드 접촉을 다시 판정 (효정 climbexp.contacts.label_contacts 규칙 그대로).

서버 판정은 MediaPipe 가시성 0.5 미만이면 'unknown'이라 손 빈칸이 많았다(실험 04·05).
여기서는 손발 점을 YOLO로 바꾸고, 홀드·카메라 보정·키(px)는 서버 것을 그대로 쓴다.
  손 점 = 손목, 손목 + 0.2·0.35×(손목−팔꿈치)   발 점 = 발목, 발목 + 0.25×(발목−무릎)
→ seg/data/server/<video_id>/contacts_yolo.parquet

  python seg/yolo_contacts.py [--vis 0.5]
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r'C:/Users/SSAFY/Desktop/ssafy/자율_클라이밍_ai/climb-exp_code_20261023/climb-exp/src')
from climbexp.contacts import label_contacts            # noqa: E402
from climbexp.camera import applied_homographies        # noqa: E402
from climbexp.geometry import warp_points               # noqa: E402

POSE = r'C:/Users/SSAFY/Downloads/돌잡이_검수툴/돌잡이_검수툴/out/yolo_pose'
# climbexp LIMB_IDS 자리에 YOLO 점을 넣음: LH [15,19,17] RH [16,20,18] LF [29,31] RF [30,32]
POINTS = {15: ('l_wrist', None, 0), 17: ('l_wrist', 'l_elbow', .2), 19: ('l_wrist', 'l_elbow', .35),
          16: ('r_wrist', None, 0), 18: ('r_wrist', 'r_elbow', .2), 20: ('r_wrist', 'r_elbow', .35),
          29: ('l_ankle', None, 0), 31: ('l_ankle', 'l_knee', .25), 30: ('r_ankle', None, 0), 32: ('r_ankle', 'r_knee', .25)}


def skeleton(pose_csv, fps):
    d = pd.read_csv(pose_csv)
    rows = []
    for lid, (end, base, k) in POINTS.items():
        x, y, c = d[end + '_x'].to_numpy(float), d[end + '_y'].to_numpy(float), d[end + '_conf'].to_numpy(float)
        if base:
            x = x + k * (x - d[base + '_x']); y = y + k * (y - d[base + '_y']); c = np.minimum(c, d[base + '_conf'])
        rows.append(pd.DataFrame(dict(frame_idx=d.frame, timestamp_ms=d.frame / fps * 1000, landmark_id=lid, x_px=x, y_px=y,
                                      visibility=np.nan_to_num(c))))
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vis', type=float, default=0.5, help='YOLO conf 이 값 미만이면 안 보임(unknown)')
    ap.add_argument('--out-name', default='contacts_yolo.parquet')
    a = ap.parse_args()
    idx = pd.read_csv(os.path.join(POSE, 'index.csv')).set_index('video_id')
    m = pd.read_csv(os.path.join(HERE, 'data', 'server', 'match.csv')).dropna(subset=['bundle'])
    for v in m.video_id:
        d = os.path.join(HERE, 'data', 'server', v); meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
        i = idx.loc[v]
        if meta['n_frames'] != i.frames or meta.get('camera_motion') == 'excluded': print(v, '건너뜀'); continue
        sk = skeleton(os.path.join(POSE, i.csv), i.fps)
        cam = applied_homographies(pd.read_parquet(os.path.join(d, 'camera.parquet')), meta.get('camera_motion'))
        H = cam.set_index('frame_idx')[[f'h{j}' for j in range(9)]].reindex(sk.frame_idx, method='nearest').to_numpy().reshape(-1, 3, 3)
        sk[['x_px', 'y_px']] = warp_points(sk[['x_px', 'y_px']].to_numpy(), H)
        stature = json.load(open(os.path.join(d, 'contacts_summary.json'), encoding='utf-8'))['stature_px']
        c = label_contacts(sk, json.load(open(os.path.join(d, 'holds.json'), encoding='utf-8')), stature, {'visibility': a.vis})
        c.to_parquet(os.path.join(d, a.out_name))
        print(v, meta.get('camera_motion'), c.hold_id.map(lambda x: 'H' if str(x).startswith('H') else x).value_counts(normalize=True).round(2).to_dict(), flush=True)


if __name__ == '__main__':
    main()
