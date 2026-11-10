"""검토 완료(dataset.pkl) 영상 중 out/drive_cache 에 없는 것을 구글 드라이브(링크 공유)에서 받아 둠.
검수툴 서버(seq_labeler_server.py)와 같은 주소·같은 저장 위치를 씀. 동시에 4개.
사용: python scripts/nm_fetch_videos.py
"""
import os, csv, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'out', 'drive_cache')


def get(fid):
    p = os.path.join(CACHE, fid)
    if os.path.exists(p): return fid, 'cached', 0
    url = f'https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t'
    t = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'doljabi-labeler'}), timeout=120) as r:
            if 'text/html' in r.headers.get('Content-Type', ''): return fid, 'not shared', 0
            with open(p + '.part', 'wb') as o:
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    o.write(b)
        os.replace(p + '.part', p)
        return fid, f'ok {os.path.getsize(p) / 1e6:.0f}MB {time.time() - t:.0f}s', os.path.getsize(p)
    except Exception as e:
        return fid, 'error ' + str(e)[:100], 0


def main():
    ds = pd.read_pickle(os.path.join(ROOT, 'out', 'nextmove', 'dataset.pkl'))
    idx = {r['video_id']: r for r in csv.DictReader(open(os.path.join(ROOT, 'out', 'yolo_pose', 'index.csv'), encoding='utf-8-sig'))}
    ids = [idx[v]['drive_id'] for v in ds.video_id.unique() if v in idx and idx[v]['drive_id']]
    todo = [f for f in ids if not os.path.exists(os.path.join(CACHE, f))]
    print(f'검토 완료 영상 {len(ids)}개 중 받을 것 {len(todo)}개', flush=True)
    os.makedirs(CACHE, exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        for k, (fid, msg, _) in enumerate(ex.map(get, todo), 1):
            print(f'{k}/{len(todo)} {fid} {msg}', flush=True)


if __name__ == '__main__':
    main()
