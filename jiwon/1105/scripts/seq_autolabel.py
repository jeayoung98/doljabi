"""동작 시퀀스 자동 제안: 영상 → 포즈(YOLO pose) → 사지 접촉 구간 → 동작 장면·움직인 사지 → 라벨러 CSV

사용:
  python scripts/seq_autolabel.py <영상 또는 폴더> [...] --out out/seq_auto/auto.csv
결과 CSV를 doljabi_seq_labeler.html 에서 CSV↑ (또는 드래그)로 불러오면 '자동 제안' 상태로 들어가고, 사람이 검수·수정 후 D(완료).

원리 (클라이밍에서 '멈춰 있는 손/발 = 홀드나 벽에 닿아 있음'):
  1) 프레임마다 클라이머 1명의 손목·발목 좌표 (영상 내내 가장 많이 위로 이동한 사람 = 클라이머)
  2) 몸통 길이로 정규화한 속도가 작게 일정 시간 유지되면 '접촉', 접촉 위치가 바뀌면 그 사지가 움직인 것
  3) 사지가 새 위치에 닿고 몸이 가장 안정된 프레임 = 동작 장면. 가까이 붙은 착지는 한 장면으로 합침
  4) 첫 장면 = 두 발이 바닥에서 떨어진 첫 안정 자세(스타트), 마지막 장면 = 마지막 안정 자세(탑/추락 직전)
"""
import argparse, csv, glob, os, sys
import numpy as np

VIDEO_EXT = ('.mp4', '.mov', '.m4v')
COLS = ['row_id','video_id','file_name','worker','status','source','move_no','from_frame','to_frame','n_frames','moved','move_type','lh','rh','lf','rf','a_ct','b_ct','a_mark','b_mark','ct_ok','a_pt','b_pt','a_ptmark','b_ptmark','kf_count','end_type','flag','fps','total_frames','note','drive_id','attempt_id']   # 라벨러 COLS 중 자동이 채우는 것
# 파일 이름 → 구글 드라이브 파일 ID (라벨러가 영상을 드라이브에서 바로 열 때 씀). 스크립트 옆 drive_files.json 이 있으면 읽음
DRIVE_MAP = {}
# COCO keypoint index
KP = {'ls':5,'rs':6,'lw':9,'rw':10,'lh_':11,'rh_':12,'la':15,'ra':16}
LIMB_KP = {'lh':9, 'rh':10, 'lf':15, 'rf':16}   # 사지 → 손목/발목
LIMB_LABEL = {'lh':'왼손','rh':'오른손','lf':'왼발','rf':'오른발'}


def file_id(path):
    """doljabi 라벨러의 fileId()와 같은 해시 (처음·끝 1MB + 크기)"""
    M = 0xffffffff
    size = os.path.getsize(path)
    CH = 1 << 20
    with open(path, 'rb') as f:
        a = f.read(CH)
        f.seek(max(0, size - CH)); b = f.read()
    h1 = (0x811c9dc5 ^ (size % 0x7fffffff)) & M
    h2 = (0x9e3779b9 ^ (size // 0x7fffffff)) & M
    for arr in (a, b):
        for x in arr:
            h1 = ((h1 ^ x) * 16777619) & M
            h2 = ((h2 ^ x) * 0x5bd1e995) & M
            h2 ^= h2 >> 15
    return 'v' + format(h1, '08x') + format(h2, '08x')[:3]


# ---------------- 1) 포즈 추출 (캐시) ----------------
def detect(path, cache_dir, model_name):
    """프레임마다 검출된 모든 사람의 키포인트·박스 (캐시: 검출은 오래 걸리니 한 번만)"""
    import cv2
    vid = file_id(path)
    cp = os.path.join(cache_dir, vid + '.det.npz')
    if os.path.exists(cp):
        d = np.load(cp)
        return vid, d, float(d['fps']), d['wh']
    from ultralytics import YOLO
    model = YOLO(model_name)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # 아이폰 세로 영상: 회전 메타데이터대로 세워서 분석 (브라우저에 보이는 방향과 같게)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360)
    W, H = cap.get(3), cap.get(4)
    if rot in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE): W, H = H, W
    fis, kps, boxes = [], [], []
    fi = 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if rot is not None: fr = cv2.rotate(fr, rot)
        r = model.predict(fr, verbose=False, conf=0.25, half=True)[0]
        if r.keypoints is not None and len(r.keypoints) and r.keypoints.xy.shape[1] == 17:
            kxy = r.keypoints.xy.cpu().numpy(); kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.zeros(kxy.shape[:2], np.float32)
            for j, b in enumerate(r.boxes.xywh.cpu().numpy()):
                fis.append(fi); kps.append(np.concatenate([kxy[j], kc[j][:, None]], 1)); boxes.append(b)
        fi += 1
    cap.release()
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(cp, fi=np.array(fis, np.int32), kp=np.array(kps, np.float32).reshape(-1, 17, 3),
                        box=np.array(boxes, np.float32).reshape(-1, 4), n=fi, fps=fps, wh=np.array([W, H]))
    return vid, np.load(cp), fps, np.array([W, H])


def climber_track(det, fps, wh):
    """여러 사람 중 클라이머 한 명의 프레임별 키포인트 (N,17,3), 없는 프레임은 NaN"""
    W, H = wh; N = int(det['n'])
    fis, kps, ctrs = det['fi'], det['kp'], det['box'][:, :2]
    # 1) 간단한 추적: 1초 안의 직전 위치와 박스 중심이 가장 가까운 사람을 같은 트랙으로 이음
    tracks = {}; last = {}; nid = 0; link = 0.12 * max(W, H)
    by_f = {}
    for i, f in enumerate(fis): by_f.setdefault(int(f), []).append(i)
    for f in sorted(by_f):
        used = set()
        for i in by_f[f]:
            cand = [(np.linalg.norm(c - ctrs[i]), t) for t, (f0, c) in last.items() if t not in used and f - f0 <= fps]
            d, t = min(cand) if cand else (np.inf, None)
            if d > link: t = nid; nid += 1
            used.add(t); last[t] = (f, ctrs[i]); tracks.setdefault(t, {})[f] = i
    kp = np.full((N, 17, 3), np.nan, np.float32)
    if not tracks: return kp
    # 2) 클라이머 = 가장 오래 보이고 위아래로 많이 움직인 트랙
    def score(t):
        y = ctrs[list(t.values()), 1]
        return 0.5 * len(t) / N + (np.percentile(y, 95) - np.percentile(y, 5)) / H   # 가만히 서 있는 구경꾼보다 오르내린 사람 우선
    order = sorted(tracks, key=lambda k: -score(tracks[k]))
    chain = dict(tracks[order[0]])
    # 3) 끊겨서 다른 트랙이 된 같은 사람: 시간이 거의 안 겹치고 앞/뒤 끝이 1초·화면 20% 안에서 이어지면 합침
    changed = True
    while changed:
        changed = False
        for tid in order[1:]:
            t = tracks[tid]
            if all(f in chain for f in t): continue
            fs = sorted(t)
            if sum(f in chain for f in fs) > 0.1 * len(fs): continue
            cf = np.array(sorted(chain))
            before = cf[cf < fs[0]]; after = cf[cf > fs[-1]]
            ok = (len(before) and fs[0] - before[-1] <= fps and np.linalg.norm(ctrs[chain[before[-1]]] - ctrs[t[fs[0]]]) < 0.2 * max(W, H)) or \
                 (len(after) and after[0] - fs[-1] <= fps and np.linalg.norm(ctrs[chain[after[0]]] - ctrs[t[fs[-1]]]) < 0.2 * max(W, H))
            if ok:
                for f in fs: chain.setdefault(f, t[f])
                changed = True
    # 4) 다른 사람의 시도: 시간이 거의 안 겹치고 2초 이상 보이며 위아래로 움직인 트랙은 따로 추가 (나중에 시도로 나뉨)
    for tid in order[1:]:
        t = tracks[tid]; fs = sorted(t)
        if len(fs) < 2 * fps or sum(f in chain for f in fs) > 0.1 * len(fs): continue
        y = ctrs[[t[f] for f in fs], 1]
        if (np.percentile(y, 95) - np.percentile(y, 5)) / H < 0.15: continue
        for f in fs: chain.setdefault(f, t[f])
    for f, i in chain.items(): kp[f] = kps[i]
    return kp


# ---------------- 중복 영상 거르기 ----------------
# 완전히 같은 파일은 video_id(내용 해시)가 같음. 카톡 등으로 다시 인코딩된 복사본은 해시가 달라서,
# 길이가 같고 같은 시점(10·30·50·70·90%)의 화면이 거의 같으면 중복으로 봄
def fingerprint(path, vid, cache):
    import cv2
    fp = os.path.join(cache, vid + '.fp.npz')
    if os.path.exists(fp):
        d = np.load(fp); return d['img'], float(d['dur'])
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    imgs = []
    for r in (0.1, 0.3, 0.5, 0.7, 0.9):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * r)); ok, fr = cap.read()
        g = cv2.cvtColor(cv2.resize(fr, (48, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) if ok else np.zeros((48, 48), np.float32)
        imgs.append((g - g.mean()) / (g.std() + 1e-6))
    cap.release()
    img, dur = np.array(imgs, np.float32), n / fps
    os.makedirs(cache, exist_ok=True); np.savez_compressed(fp, img=img, dur=dur)
    return img, dur


def same_video(f1, f2):
    (a, da), (b, db) = f1, f2
    if abs(da - db) > 0.15: return False
    # 회전이 구워진 복사본도 있어서 90° 회전 4가지 중 가장 비슷한 것으로 비교. 다른 시도는 클라이머 부분이 크게 달라서 상위 1% 차이로 구분
    return min(max(np.percentile(np.abs(np.rot90(x, k) - y), 99) for x, y in zip(a, b)) for k in range(4)) < 0.9


def dedup(files, cache, known=()):
    """(남길 파일 [(path, vid)], 중복 [(path, 원본 이름)]). known = 이미 처리한 영상 [(vid, 이름, path)]은 우선 남김"""
    kept, dups, fps_ = [], [], {}
    for vid, name, path in known:
        try: fps_[vid] = (name, fingerprint(path, vid, cache))
        except Exception: pass
    seen = {vid: name for vid, (name, _) in fps_.items()}
    for path in sorted(files, key=lambda p: -os.path.getsize(p)):   # 크고 화질 좋은 쪽을 남김
        name = os.path.basename(path)
        try: vid = file_id(path)
        except Exception: continue
        if vid in seen:
            if seen[vid] != name: dups.append((path, seen[vid]))
            elif not any(v == vid for _, v in kept): kept.append((path, vid))
            continue
        try: fp = fingerprint(path, vid, cache)
        except Exception: kept.append((path, vid)); seen[vid] = name; continue
        hit = next((nm for v, (nm, f) in fps_.items() if same_video(fp, f)), None)
        if hit: dups.append((path, hit)); continue
        fps_[vid] = (name, fp); seen[vid] = name; kept.append((path, vid))
    kept.sort(key=lambda x: os.path.basename(x[0]))
    return kept, dups


# ---------------- 2) 사지 접촉 → 동작 장면 ----------------
def medfilt(x, k):
    """NaN 허용 이동 중앙값 (k 홀수)"""
    n = len(x); h = k // 2; out = np.full(n, np.nan)
    for i in range(n):
        w = x[max(0, i - h):i + h + 1]; w = w[~np.isnan(w)]
        if len(w): out[i] = np.median(w)
    return out


def interp_nan(x, maxgap):
    x = x.copy(); idx = np.arange(len(x)); ok = ~np.isnan(x)
    if ok.sum() < 2: return x
    filled = np.interp(idx, idx[ok], x[ok])
    # maxgap보다 긴 구멍은 NaN 유지
    i = 0
    while i < len(x):
        if not ok[i]:
            j = i
            while j < len(x) and not ok[j]: j += 1
            if j - i <= maxgap and i > 0 and j < len(x): x[i:j] = filled[i:j]
            i = j
        else: i += 1
    return x


MAG_LOG = None   # 확인용: 리스트를 넣으면 동작마다 손발 이동량을 모음
MOVE_THR = 0.45  # A→B 사이 손발 위치가 몸통 길이의 45% 넘게 바뀌고
MOVE_REL = 0.4   # 가장 많이 움직인 손발의 40% 이상이면 '움직임' (포즈 흔들림으로 나머지가 끌려 들어가지 않게)


def analyze(kp, fps, wh, conf_thr=0.35, strict_start=False):
    N = len(kp)
    W, H = wh
    S = max(1, round(fps / 30))          # 30fps 기준 프레임 수 보정
    # 뒷모습이라 포즈 모델이 좌우를 프레임마다 뒤집는 경우가 있음 → 클라이머는 벽을 보고 있으니
    # 몸통(어깨·엉덩이)의 왼쪽이 화면 오른쪽에 있으면 그 프레임의 좌우 키포인트를 통째로 바꿈 (손 교차는 그대로 유지)
    kp = kp.copy()
    def side(a, b):
        ok = (kp[:, a, 2] > 0.35) & (kp[:, b, 2] > 0.35)
        return np.where(ok, np.sign(kp[:, b, 0] - kp[:, a, 0]), 0)
    flip = (side(5, 6) + side(11, 12)) < 0
    pairs = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
    for a, b in pairs: kp[flip, a], kp[flip, b] = kp[flip, b].copy(), kp[flip, a].copy()
    xy = kp[:, :, :2].astype(float).copy(); c = kp[:, :, 2]
    xy[c < conf_thr] = np.nan
    xy[(kp[:, :, :2] == 0).all(-1)] = np.nan      # 못 찾은 키포인트는 (0,0)으로 나옴
    # 몸 크기 = 어깨중심~엉덩이중심 거리 중앙값
    sh = np.nanmean(xy[:, [5, 6]], 1); hp = np.nanmean(xy[:, [11, 12]], 1)
    torso = np.nanmedian(np.linalg.norm(sh - hp, axis=1))
    if not np.isfinite(torso) or torso < 5: torso = 0.15 * H
    seen = (~np.isnan(xy[:, [5, 6, 11, 12], 0])).sum(1) >= 2
    P = {}
    for limb, k in LIMB_KP.items():
        p = np.stack([interp_nan(medfilt(xy[:, k, 0], 5), int(fps * 0.3)),
                      interp_nan(medfilt(xy[:, k, 1], 5), int(fps * 0.3))], 1)
        P[limb] = p / torso
    # 정지(접촉) 판정: 0.2초 창 안에서 움직인 거리가 작으면 정지
    win = max(3, int(round(fps * 0.2)))
    still = {}; spd = {}
    for limb, p in P.items():
        v = np.full(N, np.nan)
        for i in range(N):
            a, b = max(0, i - win // 2), min(N, i + win // 2 + 1)
            w = p[a:b]; w = w[~np.isnan(w[:, 0])]
            if len(w) >= 2: v[i] = np.max(np.linalg.norm(w - w.mean(0), axis=1))
        spd[limb] = v
        still[limb] = v < 0.06
    # 접촉 구간(run) 목록: (시작, 끝, 위치). 같은 자리 근처의 연속 run은 합침(고쳐잡기·흔들림)
    min_run = max(3, int(round(fps * 0.25)))
    runs = {}
    for limb in P:
        s = still[limb]; rs = []; i = 0
        while i < N:
            if s[i]:
                j = i
                while j < N and s[j]: j += 1
                if j - i >= min_run:
                    pos = np.nanmedian(P[limb][i:j], 0)
                    if rs and np.linalg.norm(rs[-1][2] - pos) < 0.25:
                        rs[-1] = (rs[-1][0], j - 1, rs[-1][2])
                    else:
                        rs.append((i, j - 1, pos))
                i = j
            else: i += 1
        runs[limb] = rs
    # 바닥 높이: 앞부분 발목 y의 최댓값 근처
    ank = np.nanmax(np.stack([P['lf'][:, 1], P['rf'][:, 1]], 1), 1)
    head = ank[:max(5, N // 6)]
    ground = np.nanpercentile(head, 90) if np.any(~np.isnan(head)) else np.nan
    off = lambda f: all(np.isfinite(P[l][f, 1]) and P[l][f, 1] < ground - 0.25 for l in ('lf', 'rf')) if np.isfinite(ground) else True

    # 착지 이벤트: 각 run의 시작 = 그 사지가 새 위치에 닿은 순간 (첫 run은 처음부터 닿아 있던 것)
    events = []
    for limb, rs in runs.items():
        for n, (a, b, pos) in enumerate(rs):
            if n == 0: continue
            events.append((a, limb, b))
    events.sort()
    # 스타트: 두 발이 바닥에서 떨어지고 네 사지가 모두 정지한 첫 프레임 (없으면 처음 안정 프레임)
    allstill = np.array([all(still[l][f] for l in P) and seen[f] for f in range(N)])
    start = next((f for f in range(N) if allstill[f] and off(f)), None)
    if start is None and not strict_start:
        start = next((f for f in range(N) if allstill[f]), None)
    if start is None: return None
    # 스타트 이전 착지는 버림 (바닥에서 발 올리는 과정)
    events = [e for e in events if e[0] > start + min_run]
    # 가까운 착지 묶기 (0.4초 이내 → 한 동작, 예: 런지·손발 동시)
    merge = int(round(fps * 0.4))
    groups = []
    for e in events:
        if groups and e[0] - groups[-1][-1][0] <= merge and e[1] not in [x[1] for x in groups[-1]]:
            groups[-1].append(e)
        else:
            groups.append([e])
    # 장면 프레임: 묶음의 마지막 착지 이후, 다음 착지 전까지 중 몸이 가장 안정된 프레임
    tot_spd = np.nansum(np.stack([np.nan_to_num(spd[l], nan=0.2) for l in P], 1), 1)
    kfs = [start]; moved = []; flags = []
    for gi, g in enumerate(groups):
        land = max(e[0] for e in g)
        nxt = groups[gi + 1][0][0] if gi + 1 < len(groups) else N
        hi = min(nxt - 1, land + int(fps * 0.6), N - 1)
        lo = min(land + S, hi)
        f = lo + int(np.argmin(tot_spd[lo:hi + 1])) if hi >= lo else land
        if f <= kfs[-1]: continue
        kfs.append(f)
        moved.append(sorted({e[1] for e in g}, key=list(LIMB_KP).index))
        # 검수 우선순위: 포즈 놓침, 3개 이상 사지 동시, 너무 짧은 동작
        fl = []
        miss = 1 - seen[kfs[-2]:f + 1].mean()
        if miss > 0.3: fl.append('포즈 놓침')
        if len(moved[-1]) >= 3: fl.append('사지 3개+')
        if f - kfs[-2] < fps * 0.3: fl.append('짧음')
        flags.append(','.join(fl))
    # 등반 끝: 한 번 1 몸통 이상 올라갔다가 엉덩이가 스타트 전 '서 있던 높이'로 돌아온 장면부터 잘라냄
    # (발 높이만 보면 바닥 근처 홀드와 바닥을 구분 못 해서 엉덩이 높이로 판단)
    hip_y = np.nanmean(xy[:, [11, 12], 1], 1) / torso
    pre = hip_y[:start]; pre = pre[~np.isnan(pre)]
    cut = None
    if len(pre) >= 5:
        stand = np.median(pre); climbed = False
        for j in range(1, len(kfs)):
            h = hip_y[kfs[j]]
            if not np.isfinite(h): continue
            if h < stand - 1.0: climbed = True
            elif climbed and h > stand - 0.3: cut = j; break
    stop = kfs[cut] if cut is not None else None
    if cut is not None: kfs, moved, flags = kfs[:cut], moved[:cut - 1], flags[:cut - 1]
    # 움직인 손발: '착지 이벤트'는 포즈가 흔들리면 가짜로 잡혀서, 최종 판정은 A·B 장면의 손발 위치를 직접 비교
    # (각 장면 ±3프레임 중앙값, 가장 덜 움직인 두 손발의 평균 이동 = 카메라 흔들림으로 보고 뺌)
    def at(f):
        a, b = max(0, f - 3), min(N, f + 4)
        return {l: np.nanmedian(P[l][a:b], 0) for l in P}
    for i in range(len(kfs) - 1):
        A, B = at(kfs[i]), at(kfs[i + 1])
        d = {l: B[l] - A[l] for l in P if np.isfinite(A[l]).all() and np.isfinite(B[l]).all()}
        if len(d) < 2: continue                                   # 포즈가 없으면 착지 이벤트 결과 유지
        low = sorted(d, key=lambda l: np.linalg.norm(d[l]))[:2]
        cam = np.mean([d[l] for l in low], 0) if len(d) >= 3 else 0
        mag = {l: float(np.linalg.norm(d[l] - cam)) for l in d}
        if MAG_LOG is not None: MAG_LOG.append(mag)
        top = max(mag.values())
        m = [l for l in LIMB_KP if mag.get(l, 0) > MOVE_THR and mag[l] >= MOVE_REL * top] or [max(mag, key=mag.get)]
        moved[i] = m
        fl = [x for x in flags[i].split(',') if x and x != '사지 3개+']
        if len(m) >= 3: fl.append('사지 3개+')
        if len(d) < 4: fl.append('손발 안 보임')   # 안 잡힌 손발은 움직였는지 판단 못 함 → 검수자가 확인
        flags[i] = ','.join(fl)
    # 결말 추정: 마지막 장면 뒤 엉덩이가 빠르게(1초 안에) 내려가면 추락, 천천히 바닥으로 오면 내려옴, 두 손목이 가까우면 탑(매칭)
    last = kfs[-1]
    after = hip_y[last:last + int(fps)]; after = after[~np.isnan(after)]
    end = ''
    if len(after) > 3 and np.nanmax(after) - after[0] > 1.5: end = 'fall'
    elif np.isfinite(P['lh'][last]).all() and np.isfinite(P['rh'][last]).all() and np.linalg.norm(P['lh'][last] - P['rh'][last]) < 0.6: end = 'top'
    elif cut is not None: end = 'down'
    return dict(kfs=kfs, moved=moved, flags=flags, end=end, seen=float(seen.mean()), torso=float(torso), stop=stop)


def analyze_all(kp, fps, wh):
    """영상 안의 시도를 모두: 사람이 보이는 구간(1초 넘게 끊기면 나눔)마다, 바닥으로 돌아올 때까지를 한 시도로 반복"""
    N = len(kp); seen = np.flatnonzero(~np.isnan(kp[:, 0, 0]))
    spans = []
    if len(seen):
        cuts = np.flatnonzero(np.diff(seen) > fps)                  # 1초 넘게 사람이 안 보이면 구간을 나눔
        for a, b in zip(np.r_[0, cuts + 1], np.r_[cuts, len(seen) - 1]):
            if seen[b] - seen[a] > 2 * fps: spans.append((int(seen[a]), int(seen[b]) + 1))
    attempts = []
    for a, b in spans:
        pos = a
        while b - pos > 2 * fps:
            res = analyze(kp[pos:b], fps, wh, strict_start=bool(attempts))   # 첫 시도만 느슨하게, 이후는 바닥에서 떨어진 출발만 인정
            if not res or len(res['kfs']) < 2: break
            res['kfs'] = [f + pos for f in res['kfs']]
            attempts.append(res)
            if res['stop'] is None: break
            pos += res['stop']
    return attempts


def rows_for(vid, name, fps, N, attempts):
    """시도마다 A→B 동작 행 (attempt_id로 구분, 시도 사이는 동작 아님). 결말은 마지막 시도 기준"""
    base = dict(video_id=vid, file_name=name, worker='자동', status='auto', source='auto', fps=round(fps, 3), total_frames=N,
                end_type=attempts[-1]['end'] if attempts else '', drive_id=DRIVE_MAP.get(name, ''))
    if not attempts:
        return [dict(base, row_id=f'{vid}_video', flag='포즈 못 찾음', kf_count=0)]
    rows, m = [], 0
    nkf = sum(len(a['kfs']) for a in attempts)
    for ai, res in enumerate(attempts, 1):
        k = res['kfs']
        for i in range(len(k) - 1):
            mv = res['moved'][i]; m += 1
            rows.append(dict(base, row_id=f'{vid}_m{m:03d}', move_no=m, attempt_id=f'{vid}_a{ai}', from_frame=k[i], to_frame=k[i + 1], n_frames=k[i + 1] - k[i],
                             moved='+'.join(LIMB_LABEL[x] for x in mv), kf_count=nkf, flag=res['flags'][i],
                             **{l: 'TRUE' if l in mv else 'FALSE' for l in LIMB_KP}))
    if not rows: rows.append(dict(base, row_id=f'{vid}_video', from_frame=attempts[0]['kfs'][0], kf_count=nkf))
    seen = min(a['seen'] for a in attempts)
    if seen < 0.6: rows[0]['note'] = f'[영상] 자동: 포즈가 {seen*100:.0f}% 프레임에서만 잡힘'
    return rows


# ---------------- 3) 팀 시트로 올리기 ----------------
# doljabi_seq_labeler.html 의 DEFAULT_SHEET 과 같은 값
SHEET_URL = 'https://script.google.com/macros/s/<배포ID>/exec'
SHEET_TOKEN = 'SET_TEAM_SHEET_TOKEN'
NUM_COLS = {'move_no', 'from_frame', 'to_frame', 'n_frames', 'kf_count', 'fps', 'total_frames'}
BOOL_COLS = {'lh', 'rh', 'lf', 'rf'}


def upload(rows):
    """자동 제안을 시트 '자동' 탭으로. 사람이 이미 손댄 영상(status가 auto가 아님)은 건드리지 않음"""
    import json, urllib.request, urllib.parse
    q = urllib.parse.urlencode({'action': 'all', 'token': SHEET_TOKEN})
    cur = json.load(urllib.request.urlopen(f'{SHEET_URL}?{q}', timeout=120))
    if not cur.get('ok'): raise RuntimeError(cur.get('error'))
    # 사람이 손댔거나(status) 라벨러에서 "다음 30개 가져오기"로 가져간(worker) 영상은 덮어쓰지 않음
    human = {r['video_id'] for r in cur['rows'] if r.get('status') not in ('auto', '') or r.get('worker') not in ('자동', '', None)}
    skip = sorted({r['video_id'] for r in rows} & human)
    rows = [r for r in rows if r['video_id'] not in human]
    def val(c, v):
        v = '' if v is None else v
        if c in BOOL_COLS and v != '': return str(v).upper() == 'TRUE'
        if c in NUM_COLS and v != '':
            try: return float(v) if '.' in str(v) else int(v)
            except ValueError: return v
        return v
    # 시트 스크립트 v3: worker='자동'은 아직 아무도 안 가져간 영상만 고칠 수 있음 (사람 것은 서버가 거절)
    body = {'token': SHEET_TOKEN, 'worker': '자동', 'client': 3, 'video_ids': sorted({r['video_id'] for r in rows}),
            'rows': [{'tab': '자동', 'values': {c: val(c, r.get(c)) for c in COLS}} for r in rows]}
    req = urllib.request.Request(SHEET_URL, data=json.dumps(body).encode('utf-8'), headers={'Content-Type': 'text/plain;charset=utf-8'})
    res = json.load(urllib.request.urlopen(req, timeout=300))
    if not res.get('ok'): raise RuntimeError(res.get('error'))
    print(f'↑ 시트 업로드: 영상 {len(body["video_ids"])}개 · {res["written"]}행' + (f' (사람이 작업 중인 영상 {len(skip)}개는 건너뜀)' if skip else ''))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inputs', nargs='*')
    ap.add_argument('--out', default='out/seq_auto/auto.csv')
    ap.add_argument('--cache', default='out/seq_auto/pose')
    ap.add_argument('--model', default='weights/yolo11x-pose.pt')
    ap.add_argument('--upload', action='store_true', help='끝나면 팀 시트 자동 탭으로 올림')
    ap.add_argument('--upload-csv', help='이미 만든 CSV를 시트로만 올림')
    ap.add_argument('--upload-every', type=int, default=5, help='영상 N개마다 시트에 올림')
    ap.add_argument('--shard', help='i/n: 영상 목록을 n개로 나눠 i번째만 처리')
    ap.add_argument('--list', help='처리할 영상 경로 목록 파일 (한 줄에 하나)')
    ap.add_argument('--no-dedup', action='store_true', help='중복 거르기 안 함 (이미 거른 목록일 때)')
    ap.add_argument('--drive-map', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'drive_files.json'),
                    help='[{id,name}] JSON: 영상 이름 → 드라이브 파일 ID')
    a = ap.parse_args()
    if a.drive_map and os.path.exists(a.drive_map):
        import json
        DRIVE_MAP.update({f['name']: f['id'] for f in json.load(open(a.drive_map, encoding='utf-8'))})
    if a.upload_csv:
        with open(a.upload_csv, encoding='utf-8-sig') as f: upload(list(csv.DictReader(f)))
        return
    if not a.inputs and not a.list:   # 자동추출.bat 더블클릭: 폴더 선택 창
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
        d = filedialog.askdirectory(title='자동추출할 영상 폴더를 고르세요')
        root.destroy()
        if not d: print('폴더를 고르지 않아서 끝냄'); return
        a.inputs = [d]
        if a.out == ap.get_default('out'): a.out = os.path.join('out', 'seq_auto', os.path.basename(os.path.normpath(d)) + '_auto.csv')
    files = []
    for p in a.inputs:
        if os.path.isdir(p):
            files += sorted(f for f in glob.glob(os.path.join(p, '**', '*'), recursive=True) if f.lower().endswith(VIDEO_EXT))
        else: files.append(p)
    if a.list:   # 처리할 파일 목록 (한 줄에 하나, 서버 감시 스크립트가 중복을 걸러서 넘김)
        files += [l.strip() for l in open(a.list, encoding='utf-8') if l.strip()]
    if not a.no_dedup:
        kept, dups = dedup(files, a.cache)
        for p, orig in dups: print(f'중복이라 건너뜀: {os.path.basename(p)} = {orig}', flush=True)
        files = [p for p, _ in kept]
    if a.shard:   # 여러 GPU에 나눠 돌리기: --shard 0/4, 1/4, ...
        i, n = map(int, a.shard.split('/')); files = files[i::n]
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    allrows, pending = [], []
    def flush_upload():
        # 영상 몇 개마다 바로 올려서 팀원이 끝나기 전에 검수 시작 가능. 실패해도 CSV는 남으니 계속 진행
        if not (a.upload and pending): return
        try: upload([{c: str(r.get(c, '')) for c in COLS} for r in pending]); pending.clear()
        except Exception as e: print('⚠ 시트 업로드 실패 (다음에 다시 시도):', e, flush=True)
    for n, f in enumerate(files, 1):
        try:
            vid, det, fps, wh = detect(f, a.cache, a.model)
        except Exception as e:
            print(f'[{n}/{len(files)}] {os.path.basename(f)}: 건너뜀 ({e})', flush=True); continue
        kp = climber_track(det, fps, wh)
        np.savez_compressed(os.path.join(a.cache, vid + '.npz'), kp=kp, fps=fps, wh=wh)   # 확인용
        att = analyze_all(kp, fps, wh)
        rs = rows_for(vid, os.path.basename(f), fps, len(kp), att)
        allrows += rs; pending += rs
        print(f'[{n}/{len(files)}] {os.path.basename(f)} {vid}: 시도 {len(att)}개, 동작 {sum(len(x["kfs"]) - 1 for x in att)}개', flush=True)
        with open(a.out, 'w', newline='', encoding='utf-8-sig') as fo:
            w = csv.DictWriter(fo, COLS, extrasaction='ignore'); w.writeheader(); w.writerows(allrows)
        if len({r['video_id'] for r in pending}) >= a.upload_every: flush_upload()
    flush_upload()
    print('→', a.out, f'({len(allrows)}행)')


if __name__ == '__main__':
    main()
