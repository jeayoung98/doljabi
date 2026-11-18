"""로컬 GPU로 드라이브 폴더의 새 영상 자동추출 → 팀 시트 '자동' 탭 + 뼈대 CSV(out/yolo_pose)

  python -X utf8 scripts/seq_local_run.py [폴더ID ...]      (기본: '전체영상' 폴더)

시트에 이미 있는 영상(같은 내용 = 같은 video_id)과 폴더 안 중복은 건너뜀. 다시 돌려도 처리한 건 넘어감.
"""
import concurrent.futures as cf, csv, json, os, subprocess, sys, time, urllib.parse, urllib.request
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seq_autolabel as S
import seq_watch as W

FOLDERS = sys.argv[1:] or ['10-IhWPJbOM4Yn8iV4S4SVCmXVPxJ2Efb']   # 드라이브 '전체영상'
WORK = 'out/local_run'
W.VIDEOS = os.path.join(WORK, 'videos')
CACHE = 'out/seq_auto/pose'
SHARDS = 2            # 노트북 GPU(6GB)라 2개만
POSE = 'out/yolo_pose'
NAMES = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow',
         'l_wrist', 'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle']


def pose_csv(vid, name, drive_id):
    d = np.load(os.path.join(CACHE, vid + '.npz')); kp, fps, (Wd, H) = d['kp'], float(d['fps']), d['wh']
    with open(os.path.join(POSE, vid + '.csv'), 'w', newline='') as o:
        w = csv.writer(o)
        w.writerow(['frame', 'time_sec'] + [f'{n}_{c}' for n in NAMES for c in ('x', 'y', 'conf')])
        for f, row in enumerate(kp):
            w.writerow([f, f'{f / fps:.3f}'] + ['' if np.isnan(v) else f'{v:.1f}' if j % 3 < 2 else f'{v:.3f}' for j, v in enumerate(row.reshape(-1))])
    seen = ~np.isnan(kp[:, :, 0]).all(1)
    return {'video_id': vid, 'file_name': name, 'drive_id': drive_id, 'csv': vid + '.csv', 'fps': round(fps, 3),
            'width': int(Wd), 'height': int(H), 'frames': len(kp), 'climber_frames': int(seen.sum())}


def main():
    os.makedirs(W.VIDEOS, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
    W.FOLDERS = FOLDERS
    files = W.list_folder()
    dmap = os.path.join(WORK, 'drive_files.json')
    json.dump(files, open(dmap, 'w', encoding='utf-8'), ensure_ascii=False)
    W.log(f'폴더 영상 {len(files)}개 받는 중')
    paths = []
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(W.download, f): f for f in files}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            try: paths.append(fut.result())
            except Exception as e: W.log('받기 실패', futs[fut]['name'], e)
            if i % 20 == 0: W.log(f'받음 {i}/{len(files)}')
    q = urllib.parse.urlencode({'action': 'all', 'token': S.SHEET_TOKEN})
    in_sheet = {r['video_id'] for r in json.load(urllib.request.urlopen(f'{S.SHEET_URL}?{q}', timeout=120))['rows']}
    kept, dups = S.dedup(paths, CACHE)
    for p, orig in dups: W.log('중복이라 건너뜀', os.path.basename(p), '=', orig)
    todo = [(p, v) for p, v in kept if v not in in_sheet]
    W.log(f'받은 {len(paths)}개 · 중복 {len(dups)}개 · 이미 시트에 있음 {len(kept) - len(todo)}개 · 처리할 {len(todo)}개')
    if todo:
        lst = os.path.join(WORK, 'todo.txt'); open(lst, 'w', encoding='utf-8').write('\n'.join(p for p, _ in todo))
        procs = [subprocess.Popen([sys.executable, '-X', 'utf8', '-u', '-W', 'ignore', 'scripts/seq_autolabel.py', '--list', lst, '--no-dedup',
                                   '--shard', f'{i}/{SHARDS}', '--out', os.path.join(WORK, f'auto_{i}.csv'), '--cache', CACHE,
                                   '--model', 'weights/yolo11x-pose.pt', '--drive-map', dmap, '--upload', '--upload-every', '5'],
                                  stdout=open(os.path.join(WORK, f'run_{i}.log'), 'a', encoding='utf-8'), stderr=subprocess.STDOUT)
                 for i in range(SHARDS)]
        for p in procs: p.wait()
    # 라벨러 뼈대 오버레이용 CSV + index.csv 갱신
    ids = {f['name']: f['id'] for f in files}
    idx_path = os.path.join(POSE, 'index.csv')
    idx = list(csv.DictReader(open(idx_path, encoding='utf-8-sig'))) if os.path.exists(idx_path) else []
    have = {r['video_id'] for r in idx}
    n = 0
    for p, vid in kept:
        if vid in have or not os.path.exists(os.path.join(CACHE, vid + '.npz')): continue
        idx.append(pose_csv(vid, os.path.basename(p), ids.get(os.path.basename(p), ''))); n += 1
    with open(idx_path, 'w', newline='', encoding='utf-8-sig') as o:
        w = csv.DictWriter(o, list(idx[0])); w.writeheader(); w.writerows(idx)
    W.log(f'끝: 뼈대 CSV {n}개 추가 (out/yolo_pose 총 {len(idx)}개)')


if __name__ == '__main__':
    main()
