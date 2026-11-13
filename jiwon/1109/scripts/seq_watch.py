"""GPU 서버에서 계속 돌리는 자동추출 감시 (드라이브 폴더 → 자동 제안 → 팀 시트 '자동' 탭)

10분마다: 폴더 목록 읽기(링크 공유 폴더라 로그인 없이) → 새 영상 받기 → 중복 거르기
→ 아직 처리 안 한 영상만 GPU 1장에서 3개 프로세스로 자동추출 → 5개씩 시트 업로드.
사람이 이미 검수 중인 영상은 시트에서 건드리지 않음(seq_autolabel.upload).

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 nohup venv/bin/python -u seq_watch.py > out/watch.log 2>&1 &
"""
import concurrent.futures as cf, json, os, re, subprocess, sys, time, urllib.parse, urllib.request
import seq_autolabel as S

FOLDERS = ['1RUVBgEIqXXSGZmO7hMgJfyFgVCnntKgu',   # 드라이브 '03_작업완료'
           '10-IhWPJbOM4Yn8iV4S4SVCmXVPxJ2Efb']   # 드라이브 '전체영상' (11/09 추가)
ANALYSIS = 2          # seq_autolabel 판정 방식이 바뀌면 올림 → 전부 다시 분석 (검출은 캐시라 빠름)
SHARDS = 3
VIDEOS, CACHE, OUT = 'videos', 'out/pose', 'out'
DONE = os.path.join(OUT, 'watch_done.json')       # {video_id: ANALYSIS}
EXT = ('.mp4', '.mov', '.m4v')


def log(*a): print(time.strftime('%m-%d %H:%M'), *a, flush=True)


def list_folder():
    out, seen, names = [], set(), set()
    for folder in FOLDERS:
        try: html = urllib.request.urlopen(f'https://drive.google.com/embeddedfolderview?id={folder}', timeout=60).read().decode('utf-8', 'replace')
        except Exception as e: log('폴더 못 읽음(링크 공유 확인)', folder, e); continue
        for m in re.finditer(r'id="entry-([\w-]+)".*?flip-entry-title">([^<]+)<', html, re.S):
            fid, name = m.group(1), m.group(2).strip().replace('/', '_').replace('\\', '_')   # 이름에 / 가 든 영상이 있음
            if not name.lower().endswith(EXT) or fid in seen: continue
            if name in names:                                       # 이름만 같은 다른 파일 → 덮어쓰지 않게 드라이브 id를 붙임
                stem, ext = os.path.splitext(name); name = f'{stem}__{fid[:8]}{ext}'
            seen.add(fid); names.add(name); out.append({'id': fid, 'name': name})
    return out


def download(f):
    p = os.path.join(VIDEOS, f['name'])
    if os.path.exists(p) and os.path.getsize(p) > 100000: return p
    url = f'https://drive.usercontent.google.com/download?id={f["id"]}&export=download&confirm=t'
    with urllib.request.urlopen(url, timeout=600) as r:
        if 'text/html' in r.headers.get('Content-Type', ''): raise RuntimeError('공유 꺼짐?')
        with open(p + '.part', 'wb') as o:
            while True:
                b = r.read(1 << 20)
                if not b: break
                o.write(b)
    os.replace(p + '.part', p)
    return p


def remove_from_sheet(vids):
    """중복으로 판정된 영상이 예전에 따로 올라갔으면(자동 상태일 때만) 시트에서 지움"""
    if not vids: return
    q = urllib.parse.urlencode({'action': 'all', 'token': S.SHEET_TOKEN})
    cur = json.load(urllib.request.urlopen(f'{S.SHEET_URL}?{q}', timeout=120))
    auto = {r['video_id'] for r in cur.get('rows', []) if r.get('status') == 'auto'}
    rm = sorted(set(vids) & auto)
    if not rm: return
    body = json.dumps({'token': S.SHEET_TOKEN, 'video_ids': rm, 'rows': []}).encode('utf-8')
    req = urllib.request.Request(S.SHEET_URL, data=body, headers={'Content-Type': 'text/plain;charset=utf-8'})
    json.load(urllib.request.urlopen(req, timeout=300))
    log(f'시트에서 중복 영상 {len(rm)}개 행 지움')


def cycle():
    files = list_folder()
    json.dump(files, open('drive_files.json', 'w', encoding='utf-8'), ensure_ascii=False)   # seq_autolabel이 drive_id 붙일 때 씀
    os.makedirs(VIDEOS, exist_ok=True)
    paths = []
    with cf.ThreadPoolExecutor(4) as ex:                            # 새 영상만 4개씩 받음 (이미 받은 건 바로 넘어감)
        futs = {ex.submit(download, f): f for f in files}
        for fut in cf.as_completed(futs):
            try: paths.append(fut.result())
            except Exception as e: log('받기 실패', futs[fut]['name'], e)
    done = json.load(open(DONE)) if os.path.exists(DONE) else {}
    kept, dups = S.dedup(paths, CACHE)
    if dups:
        with open(os.path.join(OUT, 'dups.csv'), 'w', encoding='utf-8-sig') as o:
            o.write('file_name,duplicate_of\n'); o.writelines(f'{os.path.basename(p)},{orig}\n' for p, orig in dups)
        keep_ids = {vid for _, vid in kept}   # 완전히 같은 파일은 ID가 남길 영상과 같으니 지우면 안 됨
        remove_from_sheet([v for v in {S.file_id(p) for p, _ in dups} if v not in keep_ids])
    todo = [p for p, vid in kept if done.get(vid) != ANALYSIS]
    log(f'폴더 {len(files)}개 · 중복 {len(dups)}개 · 남길 영상 {len(kept)}개 · 이번에 처리 {len(todo)}개')
    if not todo: return
    lst = os.path.join(OUT, 'watch_todo.txt'); open(lst, 'w', encoding='utf-8').write('\n'.join(todo))
    t0 = time.time()
    procs = [subprocess.Popen([sys.executable, '-u', '-W', 'ignore', 'seq_autolabel.py', '--list', lst, '--no-dedup', '--shard', f'{i}/{SHARDS}',
                               '--out', os.path.join(OUT, f'watch_auto_{i}.csv'), '--cache', CACHE, '--model', 'yolo11x-pose.pt',
                               '--upload', '--upload-every', '5'],
                              stdout=open(os.path.join(OUT, f'watch_run_{i}.log'), 'a'), stderr=subprocess.STDOUT) for i in range(SHARDS)]
    for p in procs: p.wait()
    for p, vid in kept:
        k = os.path.join(CACHE, vid + '.npz')   # 이번에 새로 분석된 영상만 완료로 기록
        if p in todo and os.path.exists(k) and os.path.getmtime(k) >= t0: done[vid] = ANALYSIS
    json.dump(done, open(DONE, 'w'))
    log(f'처리 끝: 누적 {sum(1 for v in done.values() if v == ANALYSIS)}개')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    while True:
        try: cycle()
        except Exception as e: log('오류', repr(e))
        time.sleep(600)
