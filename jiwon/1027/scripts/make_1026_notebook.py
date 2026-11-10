"""out/server_1026/hold_type_1026.ipynb 생성 (EDA + 실험 1: 증강 유무 + 실험 2: 드문 유형 라벨 수 곡선)."""
import json

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# 1026암장 홀드 유형: EDA + 증강 효과 + 라벨 수 효과

**데이터**: 현장 확인 정답 사진 7장 + 같은 벽 다른 각도 사진 101장에 자동으로 옮긴 라벨 → 홀드 crop 7,192개 (서로 다른 홀드 541개, 벽 5개)

| 실험 | 질문 |
|---|---|
| **실험 1** | 다른 각도 사진(증강)을 학습에 넣으면 드문 유형(코딱지·크림프·핀치·포켓)이 실제로 나아지나? |
| **실험 2** | 드문 유형 라벨을 더 모으면 얼마나 나아질까? (지금 있는 것의 25/50/75/100%만 써서 곡선을 그림) |

**평가 방식**: 벽 하나씩 빼고 학습 → 뺀 벽의 **정답 사진(현장 확인)** 으로 채점. 5개 벽을 돌아가며 평균.
같은 벽 사진이 학습과 평가에 동시에 들어가지 않으므로 '외운 홀드'로 점수가 부풀지 않는다.

**실행**: 위에서부터 차례로 실행(또는 Run All). 각 학습이 끝날 때마다 `results/runs.csv` 에 저장되고, 다시 실행하면 끝난 학습은 건너뛴다.
""")

md("## (처음 한 번) 올린 조각 파일 합쳐서 풀기")
code("""
import os, glob, zipfile
if not os.path.exists('hold_1026_crops.npz'):
    parts = sorted(glob.glob('hold_type_1026.zip.part*'))
    with open('hold_type_1026.zip', 'wb') as f:
        for q in parts: f.write(open(q, 'rb').read())
    zipfile.ZipFile('hold_type_1026.zip').extractall('.')
    for q in parts + ['hold_type_1026.zip']: os.remove(q)
print(sorted(os.listdir('.')))
""")

code("""
import os, io, json, time, math, numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torchvision
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, confusion_matrix
plt.rcParams['figure.dpi'] = 110
for f in ['Malgun Gothic', 'NanumGothic', 'NanumBarunGothic', 'AppleGothic']:
    if any(f in x.name for x in __import__('matplotlib').font_manager.fontManager.ttflist): plt.rcParams['font.family'] = f; break
plt.rcParams['axes.unicode_minus'] = False

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEV, torch.cuda.get_device_name(0) if DEV == 'cuda' else '(GPU 없음: 학습이 매우 느림 -> 아래 QUICK=True 권장)')
TYPES = ['jug', 'crimp', 'sloper', 'pinch', 'pocket', 'volume', 'chip']
KO = dict(jug='저그', crimp='크림프', sloper='슬로퍼', pinch='핀치', pocket='포켓', volume='볼륨', chip='코딱지')
RARE = ['chip', 'crimp', 'pinch', 'pocket']
os.makedirs('results', exist_ok=True)
""")

md("## 0. 데이터 불러오기")
code("""
z = np.load('hold_1026_crops.npz'); data, off = z['data'], z['offsets']
X = np.stack([cv2.imdecode(data[off[i]:off[i + 1]], cv2.IMREAD_COLOR) for i in range(len(off) - 1)])   # (N,128,128,3) BGR uint8
meta = pd.read_csv('hold_1026_meta.csv'); Y = meta['type'].map(TYPES.index).values
WALLS = sorted(meta.wall.unique())
print(X.shape, len(meta), 'walls:', WALLS)
meta.head()
""")

md("""
## 1. EDA
### 1-1. 서로 다른 홀드 수 (정답 사진 기준) — 벽 × 유형
학습에 실제로 쓰이는 '정보량'은 이 표다. 증강(다른 각도)은 이 수를 늘리지 않는다.
""")
code("""
rep = meta[meta.view == 'rep']
tab = rep.pivot_table(index='wall', columns='type', values='idx', aggfunc='count', fill_value=0)[TYPES]
tab.loc['합계'] = tab.sum(); tab['합계'] = tab.sum(1)
display(tab.rename(columns=KO))
fig, ax = plt.subplots(figsize=(7, 3))
s = rep.type.value_counts().reindex(TYPES)
ax.bar([KO[t] for t in TYPES], s.values, color=['#d62728' if t in RARE else '#4c72b0' for t in TYPES])
for i, v in enumerate(s.values): ax.text(i, v + 2, v, ha='center')
ax.set_title('서로 다른 홀드 수 (빨강 = 드문 유형)'); plt.show()
""")

md("### 1-2. 증강으로 늘어난 양 — 홀드 하나당 몇 장의 다른 각도 사진이 생겼나")
code("""
views = meta.groupby('hold_key').agg(type=('type', 'first'), wall=('wall', 'first'), n=('idx', 'count'))
display(pd.DataFrame({'서로 다른 홀드': views.groupby('type').size(), 'crop 총수(증강 포함)': meta.groupby('type').size(),
                      '홀드당 평균 장수': views.groupby('type').n.mean().round(1)}).reindex(TYPES).rename(index=KO))
fig, ax = plt.subplots(1, 2, figsize=(11, 3))
ax[0].hist(views.n, bins=range(1, views.n.max() + 2)); ax[0].set_title('홀드 하나당 crop 수'); ax[0].set_xlabel('장수')
c = meta.groupby(['wall', 'view']).size().unstack(fill_value=0); c.plot.bar(stacked=True, ax=ax[1]); ax[1].set_title('벽별 crop 수 (rep=정답 사진, prop=옮긴 사진)')
plt.tight_layout(); plt.show()
""")

md("### 1-3. 옮긴 라벨의 신뢰도 — 템플릿 매칭 점수(NCC)")
code("""
p = meta[meta.view == 'prop']
fig, ax = plt.subplots(1, 2, figsize=(11, 3))
ax[0].hist(pd.to_numeric(p.ncc, errors='coerce').dropna(), bins=40); ax[0].set_title('NCC 분포 (높을수록 잘 맞음)')
p.conf.value_counts().plot.bar(ax=ax[1]); ax[1].set_title('신뢰도 등급 (low 는 이미 제외)')
plt.tight_layout(); plt.show()
""")

md("### 1-4. 유형별 크기 — 사진 대비 홀드 면적 (로그)")
code("""
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.boxplot([np.log10(rep[rep.type == t].area_frac) for t in TYPES], labels=[KO[t] for t in TYPES])
ax.set_ylabel('log10(홀드 면적 / 사진 면적)'); ax.set_title('크기만으로 갈리는 유형(볼륨·코딱지)과 안 갈리는 유형'); plt.show()
""")

md("### 1-5. 유형별 crop 예시 (정답 사진에서 무작위 8개)")
code("""
rng = np.random.default_rng(0)
fig, axs = plt.subplots(len(TYPES), 8, figsize=(12, 1.6 * len(TYPES)))
for r, t in enumerate(TYPES):
    ids = rep[rep.type == t].idx.values; ids = rng.choice(ids, min(8, len(ids)), replace=False)
    for c in range(8):
        a = axs[r, c]; a.axis('off')
        if c < len(ids): a.imshow(X[ids[c]][..., ::-1])
    axs[r, 0].set_title(f'{KO[t]} ({(rep.type == t).sum()})', loc='left', fontsize=10)
plt.tight_layout(); plt.show()
""")

md("### 1-6. 같은 홀드, 다른 각도 — 증강이 실제로 보여주는 것")
code("""
pick = []
for t in ['pinch', 'crimp', 'pocket']:
    v = views[views.type == t].sort_values('n', ascending=False)
    if len(v): pick.append(v.index[0])
fig, axs = plt.subplots(len(pick), 10, figsize=(14, 1.6 * len(pick)))
for r, k in enumerate(pick):
    ids = meta[meta.hold_key == k].idx.values[:10]
    for c in range(10):
        a = axs[r, c]; a.axis('off')
        if c < len(ids): a.imshow(X[ids[c]][..., ::-1])
    axs[r, 0].set_title(f'{KO[views.loc[k, "type"]]}  {k}', loc='left', fontsize=9)
plt.tight_layout(); plt.show()
""")

md("### 1-7. 옮긴 라벨 겹침 그림 (벽마다 한 장)")
code("""
fs = sorted(os.listdir('overlays'))
fig, axs = plt.subplots((len(fs) + 1) // 2, 2, figsize=(14, 5.3 * ((len(fs) + 1) // 2)))
for a, f in zip(axs.ravel(), fs): a.imshow(cv2.imread(os.path.join('overlays', f))[..., ::-1]); a.set_title(f); a.axis('off')
for a in axs.ravel()[len(fs):]: a.axis('off')
plt.tight_layout(); plt.show()
""")

md("""
## 2. 학습 도구
- 모델: ResNet50, PanClimb 12클래스로 미리 학습한 가중치(`holdcls_resnet50.pt`)에서 출발 → 마지막 층만 7유형으로 바꿔 전체 미세조정 (이전 실험과 같음)
- 학습 중 증강(모든 조건 공통): 좌우 뒤집기, 밝기 ±20%, 128→112 무작위 자르기
- 클래스 불균형: 손실에 √(최빈/빈도) 가중치
- **조건끼리 공정하게 비교하려고 학습 횟수(step)를 같게 맞춘다** (데이터가 많은 쪽이 더 오래 학습해서 이기는 것을 막음)
""")
code("""
QUICK = False                       # True: 빠른 시험(step 1/4). GPU 없으면 True 권장
STEPS = 150 if QUICK else 600       # 조건마다 같은 학습 횟수
BS, LR, SEEDS = 64, 1e-4, [0]       # 시간 여유 있으면 SEEDS=[0,1,2] 로 흔들림까지 보기
SIZE, INP = 128, 112
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def to_t(x): return torch.from_numpy(x[..., ::-1].copy()).to(DEV).permute(0, 3, 1, 2).float() / 255
def prep(x, train):
    n = x.shape[0]
    if train:
        x = torch.where(torch.rand(n, 1, 1, 1, device=x.device) < 0.5, x.flip(3), x)
        x = (x * (0.8 + 0.4 * torch.rand(n, 1, 1, 1, device=x.device))).clamp(0, 1)
        i, j = np.random.randint(0, SIZE - INP + 1, 2); x = x[:, :, i:i + INP, j:j + INP]
    else:
        o = (SIZE - INP) // 2; x = x[:, :, o:o + INP, o:o + INP]
    return (x - MEAN.to(x.device)) / STD.to(x.device)

def build():
    m = torchvision.models.resnet50(); m.fc = nn.Linear(m.fc.in_features, 12)
    m.load_state_dict(torch.load('holdcls_resnet50.pt', map_location='cpu')['state_dict'])
    m.fc = nn.Linear(m.fc.in_features, len(TYPES)); return m.to(DEV)

def train(idx, seed, tag):
    torch.manual_seed(seed); np.random.seed(seed); m = build(); y_all = Y[idx]
    cnt = np.bincount(y_all, minlength=len(TYPES)).clip(1); w = torch.tensor((cnt.max() / cnt) ** 0.5, dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.1)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05); scaler = torch.amp.GradScaler(enabled=DEV == 'cuda')
    t0, run = time.time(), []
    for s in range(STEPS):
        b = np.random.choice(idx, BS, replace=len(idx) < BS); x = prep(to_t(X[b]), True); y = torch.from_numpy(Y[b]).to(DEV)
        m.train()
        with torch.autocast('cuda', enabled=DEV == 'cuda'): loss = lossf(m(x), y)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step(); run.append(loss.item())
        if (s + 1) % 100 == 0 or s + 1 == STEPS:
            print(f'   [{tag}] step {s + 1}/{STEPS}  loss {np.mean(run[-100:]):.3f}  {time.time() - t0:.0f}s', flush=True)
    return m

@torch.no_grad()
def probs(m, idx):
    m.eval(); out = []
    for k in range(0, len(idx), 256): out.append(m(prep(to_t(X[idx[k:k + 256]]), False)).float().softmax(1).cpu().numpy())
    return np.concatenate(out)

def scores(y, pr):
    rec = {t: (pr[y == i] == i).mean() if (y == i).any() else np.nan for i, t in enumerate(TYPES)}
    return dict(acc=(pr == y).mean(), macro_f1=f1_score(y, pr, average='macro', labels=range(len(TYPES)), zero_division=0),
                rare_recall=np.nanmean([rec[t] for t in RARE]), **{f'rec_{t}': rec[t] for t in TYPES})

RUNS = 'results/runs.csv'
def done(): return pd.read_csv(RUNS) if os.path.exists(RUNS) else pd.DataFrame()
def save_run(row):
    d = pd.concat([done(), pd.DataFrame([row])], ignore_index=True); d.to_csv(RUNS, index=False)
def is_done(**k):
    d = done()
    if d.empty: return False
    q = np.ones(len(d), bool)
    for a, b in k.items(): q &= (d[a].astype(str) == str(b)).values if a in d else False
    return q.any()
PRED = {}   # (실험, 벽, 조건, seed) -> (정답, 예측) : 혼동행렬용
""")

md("""
## 3. 실험 1 — 증강(다른 각도 사진)을 넣으면 나아지나?
| 조건 | 학습 데이터 |
|---|---|
| `base` | 학습 벽들의 **정답 사진 crop만** (홀드당 1장) |
| `multi` | 정답 사진 + **옮긴 사진 crop** (홀드당 평균 13장) |

채점: 뺀 벽의 정답 사진 crop. 추가로 `multi_vote` = 뺀 벽의 **모든 각도 사진**에서 예측을 평균해 홀드 하나에 답 하나(여러 장 찍으면 나아지나?)
""")
code("""
for wall in WALLS:
    tr = meta.wall != wall; te_rep = meta[(meta.wall == wall) & (meta.view == 'rep')].idx.values
    print(f'== 평가 벽 {wall}: 평가 홀드 {len(te_rep)}개 ==')
    for cond in ['base', 'multi']:
        idx = meta[tr & ((meta.view == 'rep') if cond == 'base' else True)].idx.values
        for seed in SEEDS:
            if is_done(exp='aug', wall=wall, cond=cond, seed=seed, steps=STEPS): print(f'   {cond} seed{seed}: 이미 함 (건너뜀)'); continue
            m = train(idx, seed, f'{wall} {cond}'); p = probs(m, te_rep); pr = p.argmax(1); sc = scores(Y[te_rep], pr)
            PRED[('aug', wall, cond, seed)] = (Y[te_rep], pr)
            save_run(dict(exp='aug', wall=wall, cond=cond, seed=seed, steps=STEPS, n_train=len(idx), n_test=len(te_rep), **sc))
            print(f'   -> {cond}: 학습 {len(idx)}장  acc {sc["acc"]:.3f}  macro-F1 {sc["macro_f1"]:.3f}  드문유형 재현율 {sc["rare_recall"]:.3f}')
            if cond == 'multi':                                     # 여러 각도 평균 투표
                te_all = meta[meta.wall == wall]; pa = probs(m, te_all.idx.values)
                g = pd.DataFrame(pa).groupby(te_all.hold_key.values).mean(); keys = meta.loc[te_rep, 'hold_key'].values
                pv = g.loc[keys].values.argmax(1); sv = scores(Y[te_rep], pv)
                save_run(dict(exp='aug', wall=wall, cond='multi_vote', seed=seed, steps=STEPS, n_train=len(idx), n_test=len(te_rep), **sv))
                print(f'   -> multi_vote: acc {sv["acc"]:.3f}  macro-F1 {sv["macro_f1"]:.3f}  드문유형 재현율 {sv["rare_recall"]:.3f}')
            del m; torch.cuda.empty_cache() if DEV == 'cuda' else None
""")

md("### 3-1. 실험 1 결과")
code("""
r = done(); r = r[(r.exp == 'aug') & (r.steps == STEPS)]
cols = ['acc', 'macro_f1', 'rare_recall'] + [f'rec_{t}' for t in TYPES]
summ = r.groupby('cond')[cols].mean().reindex(['base', 'multi', 'multi_vote']).round(3)
display(summ.rename(columns={f'rec_{t}': f'재현율 {KO[t]}' for t in TYPES}))
display(r.pivot_table(index='wall', columns='cond', values='rare_recall').round(3).rename_axis('벽별 드문 유형 재현율'))
fig, ax = plt.subplots(figsize=(10, 3.5)); xs = np.arange(len(TYPES)); wdt = 0.27
for k, c in enumerate(['base', 'multi', 'multi_vote']):
    if c in summ.index: ax.bar(xs + (k - 1) * wdt, summ.loc[c, [f'rec_{t}' for t in TYPES]], wdt, label=c)
ax.set_xticks(xs); ax.set_xticklabels([KO[t] for t in TYPES]); ax.set_ylabel('재현율'); ax.legend(); ax.set_title('유형별 재현율 (5개 벽 평균)'); plt.show()
""")
code("""
# 혼동행렬 (이번 실행에서 학습한 것만; 다시 실행해 건너뛴 학습은 빠짐)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
for a, c in zip(axs, ['base', 'multi']):
    ks = [k for k in PRED if k[0] == 'aug' and k[2] == c]
    if not ks: a.axis('off'); continue
    y = np.concatenate([PRED[k][0] for k in ks]); p = np.concatenate([PRED[k][1] for k in ks])
    cm = confusion_matrix(y, p, labels=range(len(TYPES))); a.imshow(cm, cmap='Blues')
    for i in range(len(TYPES)):
        for j in range(len(TYPES)): a.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=8)
    a.set_xticks(range(len(TYPES))); a.set_xticklabels([KO[t] for t in TYPES], rotation=45); a.set_yticks(range(len(TYPES))); a.set_yticklabels([KO[t] for t in TYPES])
    a.set_xlabel('예측'); a.set_ylabel('정답'); a.set_title(c)
plt.tight_layout(); plt.show()
""")

md("""
## 4. 실험 2 — 드문 유형 라벨을 더 모으면 얼마나 나아질까?
학습 벽에 있는 드문 유형(코딱지·크림프·핀치·포켓) **서로 다른 홀드**를 25 / 50 / 75 / 100%만 남기고(그 홀드의 다른 각도 사진도 같이 빠짐) `multi` 조건으로 학습.
나머지 유형은 그대로. 곡선이 아직 오르고 있으면 → 라벨을 더 모을 가치가 있다.
""")
code("""
FRACS = [0.25, 0.5, 0.75, 1.0]
for wall in WALLS:
    print(f'== 평가 벽 {wall} ==')
    te_rep = meta[(meta.wall == wall) & (meta.view == 'rep')].idx.values; trm = meta[meta.wall != wall]
    for seed in SEEDS:
        rng = np.random.default_rng(100 + seed); keep = set()
        for t in RARE:
            ks = trm[trm.type == t].hold_key.unique(); rng.shuffle(ks); keep |= {(t, k, i) for i, k in enumerate(ks)}
        nk = {t: len(trm[trm.type == t].hold_key.unique()) for t in RARE}
        for f in FRACS:
            if is_done(exp='curve', wall=wall, frac=f, seed=seed, steps=STEPS): print(f'   {f:.0%}: 이미 함'); continue
            if f == 1.0 and is_done(exp='aug', wall=wall, cond='multi', seed=seed, steps=STEPS):   # 100% = 실험 1 multi 와 같음
                b = done(); b = b[(b.exp == 'aug') & (b.wall == wall) & (b.cond == 'multi') & (b.seed == seed) & (b.steps == STEPS)].iloc[0].to_dict()
                b.update(exp='curve', frac=1.0, n_rare_holds=sum(nk.values())); save_run(b); print('   100%: 실험 1 multi 결과 재사용'); continue
            drop = {k for t, k, i in keep if i >= math.ceil(nk[t] * f)}
            idx = trm[~trm.hold_key.isin(drop)].idx.values; nr = sum(math.ceil(nk[t] * f) for t in RARE)
            m = train(idx, seed, f'{wall} {f:.0%}'); pr = probs(m, te_rep).argmax(1); sc = scores(Y[te_rep], pr)
            save_run(dict(exp='curve', wall=wall, frac=f, seed=seed, steps=STEPS, n_train=len(idx), n_test=len(te_rep), n_rare_holds=nr, **sc))
            print(f'   -> {f:.0%} (드문 유형 홀드 {nr}개): 드문유형 재현율 {sc["rare_recall"]:.3f}  macro-F1 {sc["macro_f1"]:.3f}')
            del m; torch.cuda.empty_cache() if DEV == 'cuda' else None
""")

md("### 4-1. 실험 2 결과 — 라벨 수 곡선과 '30~50개 더 모으면?' 추정")
code("""
r = done(); r = r[(r.exp == 'curve') & (r.steps == STEPS)]
g = r.groupby('frac')[['n_rare_holds', 'rare_recall', 'macro_f1'] + [f'rec_{t}' for t in RARE]].mean()
display(g.round(3).rename(columns={f'rec_{t}': f'재현율 {KO[t]}' for t in RARE}))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(g.n_rare_holds, g.rare_recall, 'o-', label='드문 유형 평균')
for t in RARE: ax[0].plot(g.n_rare_holds, g[f'rec_{t}'], '.--', alpha=.6, label=KO[t])
ax[0].set_xlabel('학습에 쓴 드문 유형 홀드 수(서로 다른 홀드, 벽 4개 기준)'); ax[0].set_ylabel('재현율'); ax[0].legend(fontsize=8); ax[0].set_title('라벨 수 곡선')
# log 곡선으로 외삽: recall = a + b*log(n)
if len(g) >= 3:
    b, a = np.polyfit(np.log(g.n_rare_holds), g.rare_recall, 1); n0 = g.n_rare_holds.max()
    xs = np.linspace(g.n_rare_holds.min(), n0 + 200, 100)
    ax[1].plot(g.n_rare_holds, g.rare_recall, 'o', label='측정'); ax[1].plot(xs, a + b * np.log(xs), '-', label='log 맞춤(추정)')
    for add in [30, 50, 100, 200]:
        ax[1].axvline(n0 + add, color='gray', lw=.5); ax[1].text(n0 + add, a + b * np.log(n0 + add), f'+{add}: {a + b * np.log(n0 + add):.2f}', fontsize=8)
    ax[1].set_xlabel('드문 유형 홀드 수'); ax[1].set_title('더 모으면? (추정, 과신 금지)'); ax[1].legend()
    print(f'지금({n0:.0f}개) 드문 유형 재현율 ≈ {a + b * np.log(n0):.3f}')
    for add in [30, 50, 100, 200]: print(f'  +{add}개 → 약 {a + b * np.log(n0 + add):.3f}  (+{b * np.log((n0 + add) / n0):.3f})')
plt.tight_layout(); plt.show()
""")

md("""
## 5. 요약
""")
code("""
r = done()
a = r[(r.exp == 'aug') & (r.steps == STEPS)].groupby('cond')[['acc', 'macro_f1', 'rare_recall']].mean()
print('[실험 1] 5개 벽 평균'); print(a.round(3).to_string())
if {'base', 'multi'} <= set(a.index):
    d = a.loc['multi'] - a.loc['base']
    print(f"\\n증강(multi) - 없음(base): acc {d.acc:+.3f}, macro-F1 {d.macro_f1:+.3f}, 드문 유형 재현율 {d.rare_recall:+.3f}")
c = r[(r.exp == 'curve') & (r.steps == STEPS)].groupby('frac')['rare_recall'].mean()
if len(c): print('\\n[실험 2] 드문 유형 재현율 (드문 홀드 비율별):', ', '.join(f'{k:.0%} {v:.3f}' for k, v in c.items()))
print('\\n참고: 사람끼리(같은 사람 두 번) 유형 일치율 ≈ 0.75~0.78. 평가 벽 하나당 드문 유형은 몇 개뿐이라 벽별 수치는 많이 흔들린다.')
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]: c["source"] = [l + "\n" for l in c["source"].split("\n")]; c["source"][-1] = c["source"][-1].rstrip("\n")
json.dump(nb, open("out/server_1026/hold_type_1026.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("cells", len(cells))
