"""out/server_1026/hold_type_1026_depth.ipynb 생성 (실험 3: RGB + 깊이 4채널). 학습 설정·벽 나누기는 hold_type_1026.ipynb 실험 1과 같고,
RGB 결과는 results/runs.csv 의 exp='aug' 줄을 그대로 비교 대상으로 쓴다."""
import json

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# 실험 3 — 깊이 정보(Depth Anything) 넣기

홀드 crop 마다 **Depth Anything V2 Small** 로 상대 깊이(튀어나온 정도)를 추정해 RGB 에 4번째 채널로 붙인다. (이전 G05 실험: +2~3%p)

- 학습 설정·벽 나누기·step 수는 실험 1과 **완전히 같음**
- 비교 대상: 실험 1의 `base`(정답 사진만), `multi`(다른 각도 포함) → 여기서 `base+depth`, `multi+depth` 를 학습
- 결과는 같은 `results/runs.csv` 에 `exp='depth'` 로 저장, 다시 실행하면 끝난 학습은 건너뜀
""")

code("""
import os, time, numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torchvision
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, confusion_matrix
for f in ['Malgun Gothic', 'NanumGothic', 'AppleGothic']:
    if any(f in x.name for x in __import__('matplotlib').font_manager.fontManager.ttflist): plt.rcParams['font.family'] = f; break
plt.rcParams['axes.unicode_minus'] = False; plt.rcParams['figure.dpi'] = 110
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'; print('device:', DEV)
TYPES = ['jug', 'crimp', 'sloper', 'pinch', 'pocket', 'volume', 'chip']
KO = dict(jug='저그', crimp='크림프', sloper='슬로퍼', pinch='핀치', pocket='포켓', volume='볼륨', chip='코딱지'); RARE = ['chip', 'crimp', 'pinch', 'pocket']
z = np.load('hold_1026_crops.npz'); data, off = z['data'], z['offsets']
X = np.stack([cv2.imdecode(data[off[i]:off[i + 1]], cv2.IMREAD_COLOR) for i in range(len(off) - 1)])
D = np.load('hold_1026_depth.npz')['d']                        # (N,128,128) float16, crop 마다 평균0·표준편차1
meta = pd.read_csv('hold_1026_meta.csv'); Y = meta['type'].map(TYPES.index).values; WALLS = sorted(meta.wall.unique())
print(X.shape, D.shape)
""")

md("## 1. 깊이 지도 예시 — 유형마다 4개 (왼쪽 사진 / 오른쪽 깊이, 밝을수록 튀어나옴, 흰 선 = 등고선)")
code("""
rep = meta[meta.view == 'rep']; rng = np.random.default_rng(0)
fig, axs = plt.subplots(len(TYPES), 8, figsize=(13, 1.7 * len(TYPES)))
for r, t in enumerate(TYPES):
    ids = rng.choice(rep[rep.type == t].idx.values, 4, replace=False)
    for k, i in enumerate(ids):
        d = D[i].astype(np.float32)
        axs[r, 2 * k].imshow(X[i][..., ::-1]); axs[r, 2 * k + 1].imshow(d, cmap='inferno'); axs[r, 2 * k + 1].contour(d, levels=7, colors='white', linewidths=.5)
    for a in axs[r]: a.axis('off')
    axs[r, 0].set_title(KO[t], loc='left', fontsize=10)
plt.tight_layout(); plt.show()
""")

md("## 2. 유형별 '튀어나온 정도' 분포 — 깊이가 유형을 가르는 데 쓸모가 있나 (가운데 영역 깊이 − 가장자리 깊이)")
code("""
def relief(i):
    d = D[i].astype(np.float32); c = d[44:84, 44:84].mean(); e = np.concatenate([d[:16].ravel(), d[-16:].ravel(), d[:, :16].ravel(), d[:, -16:].ravel()]).mean(); return c - e
rep = rep.assign(relief=[relief(i) for i in rep.idx])
fig, ax = plt.subplots(figsize=(8, 3.5)); ax.boxplot([rep[rep.type == t].relief for t in TYPES], tick_labels=[KO[t] for t in TYPES])
ax.axhline(0, color='gray', lw=.5); ax.set_ylabel('가운데 − 가장자리 (표준편차 단위)'); ax.set_title('홀드가 벽에서 튀어나온 정도'); plt.show()
""")

md("## 3. 학습 (실험 1과 같은 설정, 입력만 RGB+깊이 4채널)")
code("""
STEPS, BS, LR, SEEDS = 600, 64, 1e-4, [0]
SIZE, INP = 128, 112
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def batch(idx, train):
    x = torch.from_numpy(X[idx][..., ::-1].copy()).to(DEV).permute(0, 3, 1, 2).float() / 255
    d = torch.from_numpy(D[idx].astype(np.float32)).to(DEV)[:, None]; n = len(idx)
    if train:
        f = torch.rand(n, 1, 1, 1, device=DEV) < 0.5; x = torch.where(f, x.flip(3), x); d = torch.where(f, d.flip(3), d)
        x = (x * (0.8 + 0.4 * torch.rand(n, 1, 1, 1, device=DEV))).clamp(0, 1); i, j = np.random.randint(0, SIZE - INP + 1, 2)
    else: i = j = (SIZE - INP) // 2
    x = (x[:, :, i:i + INP, j:j + INP] - MEAN.to(DEV)) / STD.to(DEV)
    return torch.cat([x, d[:, :, i:i + INP, j:j + INP]], 1)

def build():
    m = torchvision.models.resnet50(); m.fc = nn.Linear(m.fc.in_features, 12)
    m.load_state_dict(torch.load('holdcls_resnet50.pt', map_location='cpu')['state_dict']); m.fc = nn.Linear(m.fc.in_features, len(TYPES))
    w = m.conv1.weight.data; c = nn.Conv2d(4, 64, 7, 2, 3, bias=False); c.weight.data[:, :3] = w; c.weight.data[:, 3:] = w.mean(1, keepdim=True); m.conv1 = c   # 깊이 채널은 RGB 가중치 평균으로 시작
    return m.to(DEV)

def train(idx, seed, tag):
    torch.manual_seed(seed); np.random.seed(seed); m = build()
    cnt = np.bincount(Y[idx], minlength=len(TYPES)).clip(1); w = torch.tensor((cnt.max() / cnt) ** 0.5, dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.1)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05); scaler = torch.amp.GradScaler(enabled=DEV == 'cuda'); t0, run = time.time(), []
    for s in range(STEPS):
        b = np.random.choice(idx, BS, replace=len(idx) < BS); y = torch.from_numpy(Y[b]).to(DEV); m.train()
        with torch.autocast('cuda', enabled=DEV == 'cuda'): loss = lossf(m(batch(b, True)), y)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step(); run.append(loss.item())
        if (s + 1) % 100 == 0 or s + 1 == STEPS: print(f'   [{tag}] step {s + 1}/{STEPS}  loss {np.mean(run[-100:]):.3f}  {time.time() - t0:.0f}s', flush=True)
    return m

@torch.no_grad()
def predict(m, idx):
    m.eval(); return np.concatenate([m(batch(idx[k:k + 256], False)).argmax(1).cpu().numpy() for k in range(0, len(idx), 256)])

def scores(y, pr):
    rec = {t: (pr[y == i] == i).mean() if (y == i).any() else np.nan for i, t in enumerate(TYPES)}
    return dict(acc=(pr == y).mean(), macro_f1=f1_score(y, pr, average='macro', labels=range(len(TYPES)), zero_division=0),
                rare_recall=np.nanmean([rec[t] for t in RARE]), **{f'rec_{t}': rec[t] for t in TYPES})

RUNS = 'results/runs.csv'
def done(): return pd.read_csv(RUNS) if os.path.exists(RUNS) else pd.DataFrame()
def is_done(wall, cond, seed):
    d = done(); return (not d.empty) and ((d.exp == 'depth') & (d.wall == wall) & (d.cond == cond) & (d.seed == seed) & (d.steps == STEPS)).any()
PRED = {}
""")

code("""
for wall in WALLS:
    tr = meta.wall != wall; te = meta[(meta.wall == wall) & (meta.view == 'rep')].idx.values
    print(f'== 평가 벽 {wall}: 평가 홀드 {len(te)}개 ==')
    for cond in ['base', 'multi']:
        idx = meta[tr & ((meta.view == 'rep') if cond == 'base' else True)].idx.values; c = cond + '+depth'
        for seed in SEEDS:
            if is_done(wall, c, seed): print(f'   {c}: 이미 함 (건너뜀)'); continue
            m = train(idx, seed, f'{wall} {c}'); pr = predict(m, te); sc = scores(Y[te], pr); PRED[(wall, c, seed)] = (Y[te], pr)
            pd.concat([done(), pd.DataFrame([dict(exp='depth', wall=wall, cond=c, seed=seed, steps=STEPS, n_train=len(idx), n_test=len(te), **sc)])], ignore_index=True).to_csv(RUNS, index=False)
            print(f'   -> {c}: acc {sc["acc"]:.3f}  macro-F1 {sc["macro_f1"]:.3f}  드문유형 재현율 {sc["rare_recall"]:.3f}')
            del m; torch.cuda.empty_cache() if DEV == 'cuda' else None
""")

md("## 4. 결과 — RGB(실험 1) vs RGB+깊이")
code("""
r = done(); r = r[(r.steps == STEPS) & (r.exp.isin(['aug', 'depth'])) & (r.cond.isin(['base', 'multi', 'base+depth', 'multi+depth']))]
cols = ['acc', 'macro_f1', 'rare_recall'] + [f'rec_{t}' for t in TYPES]; order = ['base', 'base+depth', 'multi', 'multi+depth']
summ = r.groupby('cond')[cols].mean().reindex(order).round(3)
display(summ.rename(columns={f'rec_{t}': f'재현율 {KO[t]}' for t in TYPES}))
display(r.pivot_table(index='wall', columns='cond', values='acc').reindex(columns=order).round(3).rename_axis('벽별 정확도'))
fig, ax = plt.subplots(figsize=(11, 3.5)); xs = np.arange(len(TYPES)); wdt = 0.2
for k, c in enumerate(order):
    if c in summ.index and summ.loc[c].notna().any(): ax.bar(xs + (k - 1.5) * wdt, summ.loc[c, [f'rec_{t}' for t in TYPES]], wdt, label=c)
ax.set_xticks(xs); ax.set_xticklabels([KO[t] for t in TYPES]); ax.set_ylabel('재현율'); ax.legend(); ax.set_title('유형별 재현율 (5개 벽 평균)'); plt.show()
for a, b in [('base', 'base+depth'), ('multi', 'multi+depth')]:
    if {a, b} <= set(summ.dropna().index):
        d = summ.loc[b] - summ.loc[a]; print(f'{b} - {a}: 정확도 {d.acc:+.3f}, macro-F1 {d.macro_f1:+.3f}, 드문 유형 재현율 {d.rare_recall:+.3f}')
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]: c["source"] = [l + "\n" for l in c["source"].split("\n")]; c["source"][-1] = c["source"][-1].rstrip("\n")
json.dump(nb, open("out/server_1026/hold_type_1026_depth.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("cells", len(cells))
