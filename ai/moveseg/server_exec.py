"""서버(Jupyter)에서 셸 명령 실행 / 파일 올리기. 커널 하나를 띄워 subprocess로 돌리고 출력을 받아 온다.

  python seg/server_exec.py "nvidia-smi"                  # 명령 실행 (작업 폴더 = 서버 홈)
  python seg/server_exec.py --put 로컬파일 서버경로          # 파일 올리기 (텍스트·바이너리)
"""
import argparse, base64, json, os, sys, time, urllib.parse, urllib.request, uuid
import websocket

cfg = dict(l.strip().split('=', 1) for l in open(os.path.expanduser('~/.climbexp_jupyter'), encoding='utf-8') if '=' in l)
URL, TOKEN = cfg['JUPYTER_URL'].rstrip('/'), cfg['JUPYTER_TOKEN']


def api(method, path, body=None):
    req = urllib.request.Request(f'{URL}/api/{path}', method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={'Authorization': 'token ' + TOKEN, 'Content-Type': 'application/json'})
    r = urllib.request.urlopen(req, timeout=300).read()
    return json.loads(r) if r else None


def put(local, remote):
    data = open(local, 'rb').read()
    api('PUT', 'contents/' + urllib.parse.quote(remote), {'type': 'file', 'format': 'base64', 'content': base64.b64encode(data).decode()})
    print(f'올림 {local} → {remote} ({len(data)} bytes)')


def run(cmd, timeout=3600):
    k = api('POST', 'kernels', {'name': 'python3'})
    ws = websocket.create_connection(URL.replace('http', 'ws', 1) + f"/api/kernels/{k['id']}/channels", header=[f'Authorization: token {TOKEN}'], timeout=timeout)
    code = ('import subprocess, os; os.chdir(os.path.expanduser("~"))\n'
            f'p = subprocess.run({cmd!r}, shell=True, capture_output=True, text=True, executable="/bin/bash")\n'
            'print(p.stdout[-20000:]); print(p.stderr[-5000:]); print("EXIT", p.returncode)')
    mid = uuid.uuid4().hex
    ws.send(json.dumps({'header': {'msg_id': mid, 'username': 'x', 'session': uuid.uuid4().hex, 'msg_type': 'execute_request', 'version': '5.3'},
                        'parent_header': {}, 'metadata': {}, 'content': {'code': code, 'silent': False}, 'channel': 'shell'}))
    try:
        while True:
            m = json.loads(ws.recv())
            if m.get('parent_header', {}).get('msg_id') != mid: continue
            t, c = m['msg_type'], m['content']
            if t == 'stream': sys.stdout.write(c['text'])
            elif t == 'error': print('\n'.join(c['traceback']))
            elif t == 'status' and c['execution_state'] == 'idle': break
    finally:
        ws.close(); api('DELETE', f"kernels/{k['id']}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', nargs='?')
    ap.add_argument('--put', nargs=2, metavar=('LOCAL', 'REMOTE'))
    a = ap.parse_args()
    if a.put: put(*a.put)
    if a.cmd: run(a.cmd)
