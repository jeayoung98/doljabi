"""홀드 지도 만들기 (다음 동작 추천 12번 준비): 영상의 동작 장면(from/to 프레임)마다
  YOLO(FreeClimbs, 낮은 임계값까지 저장) + Mask R-CNN(hold·volume) 검출 → 같은 영상 다른 장면 검출을
  ORB 호모그래피로 A 장면에 옮겨 합침 (사람에 가린 홀드 보충).
결과: out/nextmove/holdmap.pkl = {(video_id, A프레임): {'single_raw': A 장면 박스, 'warped': [다른 장면 박스를 A로 옮긴 것]}}
  (합치기는 nm_holdrank.py 에서 검출 종류를 고른 뒤 merge() 로)
  박스 열: x1 y1 x2 y2 score src(0=yolo,1=mrcnn hold,2=mrcnn volume) support(본 장면 수)
사용: python scripts/nm_holdmap.py
"""
import os, sys, csv, pickle
import numpy as np
import pandas as pd
import cv2
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from prelabel import detect
import holdvol_maskrcnn as HV

OUT = os.path.join(ROOT, 'out', 'nextmove')
CACHE = os.path.join(OUT, 'holdmap'); os.makedirs(CACHE, exist_ok=True)
YOLO_CONF = 0.10


def frame_dets(img, sess, mr, ck):
    yb, ys, _ = detect(sess, img, 2560, YOLO_CONF, 0.45)
    y = np.c_[yb, ys, np.zeros(len(ys)), np.ones(len(ys))] if len(ys) else np.zeros((0, 7))
    small, _ = HV.prep_sample(img, [], ck['max_side']); s = small.shape[1] / img.shape[1]
    with torch.no_grad(): o = mr([HV.to_t(small, 'cuda')])[0]
    sc = o['scores'].cpu().numpy(); keep = sc >= 0.3
    b = o['boxes'].cpu().numpy()[keep] / s; lab = o['labels'].cpu().numpy()[keep]
    m = np.c_[b, sc[keep], lab.astype(float), np.ones(keep.sum())] if keep.any() else np.zeros((0, 7))
    return np.r_[y, m]


def iou(a, B):
    x1 = np.maximum(a[0], B[:, 0]); y1 = np.maximum(a[1], B[:, 1]); x2 = np.minimum(a[2], B[:, 2]); y2 = np.minimum(a[3], B[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (ar(a) + ar(B) - inter + 1e-9)


def merge(D, thr=0.4):
    """같은 홀드로 보이는 박스(IoU>thr) 합치기: 점수 가장 높은 박스 유지, support = 합쳐진 박스 수"""
    if not len(D): return D
    D = D[np.argsort(-D[:, 4])]; out = []; used = np.zeros(len(D), bool)
    for i in range(len(D)):
        if used[i]: continue
        o = iou(D[i], D); g = (o > thr) & ~used; used |= g
        r = D[i].copy(); r[6] = D[g, 6].sum(); r[4] = D[g, 4].max(); out.append(r)
    return np.array(out)


ORB = cv2.ORB_create(3000)
BF = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def feats(img, w=720):
    s = w / img.shape[1]; g = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s), cv2.COLOR_BGR2GRAY)
    k, d = ORB.detectAndCompute(g, None); return np.float32([p.pt for p in k]) / s if k else None, d


def homog(fj, fi):
    (pj, dj), (pi, di) = fj, fi
    if dj is None or di is None or len(dj) < 50 or len(di) < 50: return None
    m = BF.match(dj, di)
    if len(m) < 50: return None
    H, inl = cv2.findHomography(pj[[x.queryIdx for x in m]], pi[[x.trainIdx for x in m]], cv2.RANSAC, 6.0)
    if H is None or inl.sum() < 60: return None
    sc = abs(np.linalg.det(H[:2, :2]))
    return H if 0.6 <= sc <= 1.6 else None          # 크기가 이상하게 바뀌는 정합은 버림 (박스가 부풀어 오름)


def warp(D, H):
    if not len(D): return D
    c = np.stack([D[:, [0, 1]], D[:, [2, 1]], D[:, [0, 3]], D[:, [2, 3]]], 1).reshape(-1, 1, 2).astype(np.float32)
    w = cv2.perspectiveTransform(c, H).reshape(-1, 4, 2)
    o = D.copy(); o[:, 0:2] = w.min(1); o[:, 2:4] = w.max(1); return o


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession(os.path.join(ROOT, 'weights', 'yolov8n-freeclimbs.onnx'), providers=['CPUExecutionProvider'])
    ck = torch.load(os.path.join(ROOT, 'weights', 'holdvol_maskrcnn.pt'), map_location='cpu')
    mr = HV.build(False); mr.load_state_dict(ck['state_dict']); mr.to('cuda').eval()
    ds = pd.read_pickle(os.path.join(OUT, 'dataset.pkl'))
    idx = {r['video_id']: r for r in csv.DictReader(open(os.path.join(ROOT, 'out', 'yolo_pose', 'index.csv'), encoding='utf-8-sig'))}
    res_fn = os.path.join(OUT, 'holdmap.pkl')
    res = pickle.load(open(res_fn, 'rb')) if os.path.exists(res_fn) else {}
    vids = [v for v in ds.video_id.unique() if idx.get(v) and os.path.exists(os.path.join(ROOT, 'out', 'drive_cache', idx[v]['drive_id']))]
    for n, vid in enumerate(vids):
        g = ds[ds.video_id == vid]
        if all((vid, int(f)) in res and 'warped' in res[(vid, int(f))] for f in g.from_frame): continue
        frames = sorted(set(g.from_frame.astype(int)) | set(g.to_frame.astype(int)))
        cap = cv2.VideoCapture(os.path.join(ROOT, 'out', 'drive_cache', idx[vid]['drive_id']))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        dets, ft = {}, {}
        for f in frames:
            cf = os.path.join(CACHE, f'{vid}_{f}.npy')
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
            if not ok: continue
            dets[f] = np.load(cf) if os.path.exists(cf) else frame_dets(img, sess, mr, ck)
            np.save(cf, dets[f]); ft[f] = feats(img)
        cap.release()
        for fa in sorted(set(g.from_frame.astype(int))):
            if fa not in dets: continue
            single = dets[fa]
            allD, used = [single], 1
            for fj in dets:
                if fj == fa: continue
                H = homog(ft[fj], ft[fa])
                if H is not None: allD.append(warp(dets[fj], H)); used += 1
            # 합치기 전 원본을 저장: 검출 종류를 먼저 고른 뒤 합쳐야 함 (합친 뒤 고르면 YOLO 박스가 Mask R-CNN 박스에 묻힘)
            res[(vid, fa)] = {'single_raw': single, 'warped': allD[1:], 'n_frames': used}
        pickle.dump(res, open(res_fn, 'wb'))
        print(f'{n + 1}/{len(vids)} {vid} scenes {len(frames)}', flush=True)
    print('done', len(res))


if __name__ == '__main__':
    main()
