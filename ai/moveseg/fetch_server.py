"""서버(효정 파이프라인) 결과 중 라벨 영상에 해당하는 것만 내려받기 → seg/data/server/<video_id>/

  contacts.parquet : 프레임 × 손발 → 잡은 홀드(hold_id), 가장 가까운 홀드, 거리, 속도 (MediaPipe heavy + freeclimbs 홀드)
  limbs.parquet    : 프레임 × 손발 끝점 (MediaPipe heavy)
  meta.json        : fps, 프레임 수, 회전

  python seg/fetch_server.py [--set processed_lab]
"""
import argparse, base64, json, os, urllib.parse, urllib.request
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = 'dolj/climb-exp-nm/data/'
FILES = {'contacts.parquet': 'experiments/contacts/contacts.parquet', 'limbs.parquet': 'limbs.parquet', 'meta.json': 'meta.json',
         'holds.json': 'holds.json', 'camera.parquet': 'camera.parquet', 'contacts_summary.json': 'experiments/contacts/summary.json'}
cfg = dict(l.strip().split('=', 1) for l in open(os.path.expanduser('~/.climbexp_jupyter'), encoding='utf-8') if '=' in l)


def get(path, b64=False):
    url = f"{cfg['JUPYTER_URL']}/api/contents/{urllib.parse.quote(path)}?content=1" + ('&format=base64' if b64 else '')
    req = urllib.request.Request(url, headers={'Authorization': 'token ' + cfg['JUPYTER_TOKEN']})
    return json.load(urllib.request.urlopen(req, timeout=300))['content']


def stem(f):
    return os.path.splitext(str(f))[0].replace(' ', '_')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', default=os.path.join(HERE, 'data', 'labels_juha.csv'))
    ap.add_argument('--sets', nargs='+', default=['processed_lab', 'processed'])
    ap.add_argument('--out', default=os.path.join(HERE, 'data', 'server'))
    a = ap.parse_args()
    lab = pd.read_csv(a.labels)
    files = lab[lab.status == 'done'].groupby('video_id').file_name.first()
    bundles = {}                                   # 파일 이름 앞부분 → (세트, 번들)
    for s in a.sets:
        for c in get(ROOT + s):
            if c['type'] == 'directory' and not c['name'].startswith('_'):
                bundles.setdefault(c['name'].rsplit('_', 1)[0], (s, c['name']))
    rows = []
    for vid, f in files.items():
        st = stem(f)
        hit = bundles.get(st) or next((b for k, b in bundles.items() if len(k) >= 15 and st.startswith(k)), None)
        rows.append(dict(video_id=vid, file_name=f, set=hit and hit[0], bundle=hit and hit[1]))
        if not hit: continue
        d = os.path.join(a.out, vid); os.makedirs(d, exist_ok=True)
        for name, rel in FILES.items():
            p = os.path.join(d, name)
            if os.path.exists(p): continue
            c = get(f'{ROOT}{hit[0]}/{hit[1]}/{rel}', b64=name.endswith('.parquet'))
            open(p, 'wb').write(base64.b64decode(c) if name.endswith('.parquet') else c.encode('utf-8'))
        print(vid, '←', hit, flush=True)
    m = pd.DataFrame(rows); m.to_csv(os.path.join(a.out, 'match.csv'), index=False, encoding='utf-8-sig')
    print(f'라벨 영상 {len(m)}개 중 서버 결과 있음 {m.bundle.notna().sum()}개')


if __name__ == '__main__':
    main()
