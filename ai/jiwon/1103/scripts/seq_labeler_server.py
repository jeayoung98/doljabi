"""doljabi 라벨러 로컬 서버 + 구글 드라이브 중계·미리받기

브라우저가 drive.usercontent.google.com 을 직접 부르면 403(교차 사이트 차단)이라 이 서버가 대신 받음.
받은 영상은 out/drive_cache/<id> 에 저장해서, 다음부터는 디스크에서 바로 줌 (링크 공유된 파일만).

  /drive?id=ID            영상 (캐시에 없으면 받은 뒤 줌, Range 지원)
  /drive_cache?ids=a,b    백그라운드로 미리 받기 시작 (바로 응답)
  /drive_status?ids=a,b   {id: {state: queued|downloading|done|error, got, total}}

  python scripts/seq_labeler_server.py   →  http://localhost:8772/doljabi_kf_labeler.html
"""
import argparse, json, os, re, shutil, threading, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'out', 'drive_cache')
ID_RE = re.compile(r'[\w-]{10,100}')
STATE = {}                  # id → {state, got, total, error}
LOCK = threading.Lock()
POOL = ThreadPoolExecutor(3)   # 미리받기는 3개씩 (지금 보는 영상 요청은 따로 바로 받음)


def cache_path(fid): return os.path.join(CACHE, fid)


def download(fid):
    """드라이브 → 캐시 파일. 이미 있거나 받는 중이면 그걸 기다림"""
    p = cache_path(fid)
    with LOCK:
        if os.path.exists(p): return p
        st = STATE.get(fid)
        if st and st['state'] == 'downloading':
            ev = st['owner']            # 다른 스레드가 받는 중 → 기다림
        else:
            ev = None                   # 처음이거나 미리받기 대기 중이면 지금 바로 받음 (보고 있는 영상이 먼저)
            if not st or st['state'] == 'error': st = STATE[fid] = {'owner': threading.Event()}
            st.update(state='downloading', got=0, total=0)
    if ev:
        ev.wait(600)
        if os.path.exists(p): return p
        raise RuntimeError(STATE.get(fid, {}).get('error', 'download failed'))
    try:
        url = f'https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t'
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'doljabi-labeler'}), timeout=60) as r:
            if 'text/html' in r.headers.get('Content-Type', ''):
                raise RuntimeError('not shared (link sharing off?)')
            st['total'] = int(r.headers.get('Content-Length') or 0)
            os.makedirs(CACHE, exist_ok=True)
            tmp = p + '.part'
            with open(tmp, 'wb') as o:
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    o.write(b); st['got'] += len(b)
        os.replace(tmp, p)
        st['state'] = 'done'
        return p
    except Exception as e:
        st['state'] = 'error'; st['error'] = str(e)[:200]
        raise
    finally:
        st['owner'].set()


def queue(fid):
    with LOCK:
        if os.path.exists(cache_path(fid)) or (STATE.get(fid, {}).get('state') in ('queued', 'downloading')): return
        STATE[fid] = {'state': 'queued', 'got': 0, 'total': 0, 'owner': threading.Event()}
    def job():
        try: download(fid)
        except Exception: pass
    POOL.submit(job)


class Handler(SimpleHTTPRequestHandler):
    def ids(self, u):
        q = urllib.parse.parse_qs(u.query)
        return [i for i in ','.join(q.get('ids', q.get('id', ['']))).split(',') if ID_RE.fullmatch(i)]

    def send_json(self, o):
        b = json.dumps(o).encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b)))
        self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == '/drive_cache':
            for fid in self.ids(u): queue(fid)
            return self.send_json({'ok': True})
        if u.path == '/drive_status':
            out = {}
            for fid in self.ids(u):
                if os.path.exists(cache_path(fid)): out[fid] = {'state': 'done'}
                else:
                    st = STATE.get(fid) or {'state': 'none'}
                    out[fid] = {k: st[k] for k in ('state', 'got', 'total', 'error') if k in st}
            return self.send_json(out)
        if u.path != '/drive':
            return super().do_GET()
        fids = self.ids(u)
        if not fids: return self.send_error(400, 'bad id')
        try:
            p = download(fids[0])
        except Exception as e:
            return self.send_error(502, str(e)[:100])
        self.send_file(p)

    def send_file(self, p):
        size = os.path.getsize(p)
        a, b = 0, size - 1
        m = re.match(r'bytes=(\d*)-(\d*)', self.headers.get('Range') or '')
        if m and (m.group(1) or m.group(2)):   # 영상 탐색용 부분 요청
            if m.group(1): a = int(m.group(1)); b = int(m.group(2)) if m.group(2) else size - 1
            else: a = max(0, size - int(m.group(2)))
            b = min(b, size - 1)
            self.send_response(206); self.send_header('Content-Range', f'bytes {a}-{b}/{size}')
        else:
            self.send_response(200)
        self.send_header('Content-Type', 'video/mp4'); self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(b - a + 1)); self.end_headers()
        try:
            with open(p, 'rb') as f:
                f.seek(a); left = b - a + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk: break
                    self.wfile.write(chunk); left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass   # 브라우저가 탐색하면서 요청을 끊는 건 정상

    def log_message(self, fmt, *args):
        pass


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8772)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), partial(Handler, directory=ROOT))
    print(f'http://localhost:{a.port}/doljabi_kf_labeler.html  (영상 캐시: {CACHE})', flush=True)
    srv.serve_forever()
