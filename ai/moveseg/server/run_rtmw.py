"""(서버용) jobs.csv의 영상 전부를 seg_rtmw.py로 추출. 빈 GPU 여러 개에 나눠 동시에 돌린다.

  cd ~/pose_cmp/seg_rtmw
  ../venv/bin/python run_rtmw.py --gpus 3 --per-gpu 3               # 전부 (3번 GPU만)
  ../venv/bin/python run_rtmw.py --gpus 3 --only 1 --max-frames 300   # 시험: 영상 1개, 300장

- 서버에 없는 영상은 구글 드라이브(링크 공유 파일)에서 videos/ 로 받는다.
- 이미 out/<video_id>.npz 가 있으면 건너뛴다 (중간에 끊겨도 다시 실행하면 이어서).
- 진행 상황: run.log (영상마다 한 줄), 끝나면 '전부 끝' 출력.
"""
import argparse, csv, os, subprocess, sys, time, urllib.request
from types import SimpleNamespace

HOME = os.path.expanduser('~')
ap = argparse.ArgumentParser()
ap.add_argument('--gpus', default='3', help='우리 팀은 3번만 사용'); ap.add_argument('--per-gpu', type=int, default=2)
ap.add_argument('--only', type=int, default=0, help='앞에서 N개만 (시험용)')
ap.add_argument('--max-frames', type=int, default=0)
a = ap.parse_args()
os.makedirs('out', exist_ok=True); os.makedirs('videos', exist_ok=True)
jobs = [SimpleNamespace(**r) for r in csv.DictReader(open('jobs.csv', encoding='utf-8'))]   # 서버 venv에 pandas가 없음
if a.only: jobs = jobs[:a.only]


def video_path(r):
    if r.server_path and os.path.exists(os.path.join(HOME, r.server_path)): return os.path.join(HOME, r.server_path)
    p = os.path.join('videos', r.video_id + os.path.splitext(r.file_name)[1].lower())
    if not os.path.exists(p):
        print('드라이브에서 받는 중', r.file_name, flush=True)
        url = f'https://drive.usercontent.google.com/download?id={r.drive_id}&export=download&confirm=t'
        urllib.request.urlretrieve(url, p + '.part'); os.replace(p + '.part', p)
    return p


slots = [g for g in a.gpus.split(',') for _ in range(a.per_gpu)]
running = {}   # slot index -> (Popen, video_id, t0)
todo = [r for r in jobs if not os.path.exists(f'out/{r.video_id}.npz')]
print(f'할 영상 {len(todo)}개 / 전체 {len(jobs)}개, 동시 {len(slots)}개 (GPU {a.gpus})', flush=True)
t_start = time.time(); done = 0
log = open('run.log', 'a', encoding='utf-8')
while todo or running:
    for s, (p, vid, t0) in list(running.items()):
        if p.poll() is not None:
            done += 1; del running[s]
            print(f'[{done}/{len(jobs)}] {vid} 끝 ({time.time() - t0:.0f}초, 코드 {p.returncode}) 경과 {(time.time() - t_start) / 60:.1f}분', flush=True)
    for s in range(len(slots)):
        if s in running or not todo: continue
        r = todo.pop(0)
        try: vp = video_path(r)
        except Exception as e: print('영상 못 받음', r.file_name, e, flush=True); continue
        cmd = [sys.executable, 'seg_rtmw.py', vp, f'yolo/{r.video_id}.csv', f'out/{r.video_id}.npz', '--size', f'{r.width}x{r.height}']
        if a.max_frames: cmd += ['--max-frames', str(a.max_frames)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=slots[s], GLOG_minloglevel='2', ORT_LOGGING_LEVEL='3')
        running[s] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), r.video_id, time.time())
    time.sleep(2)
print(f'전부 끝: {(time.time() - t_start) / 60:.1f}분. 결과 out/*.npz, 영상별 속도는 run.log', flush=True)
