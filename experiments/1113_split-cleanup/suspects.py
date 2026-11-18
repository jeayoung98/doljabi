"""Every pair of problems the machine finds even slightly suspicious, for a person to judge (11/13).
Sources: same_wall_all.json (SIFT wall match, any colour) and find_same.json (hold layout only). Loose on purpose.
Also rewrites colour.html so that a person can tie any two videos together by typing the same number on them
(for pairs no matching can find: the same problem filmed from the side and from behind).
Run from Desktop/label-pose-20261106 (json only). -> run/problem_check/pairs.html, colour.html (port 8774)"""
import json, pathlib, collections

P = json.loads(pathlib.Path("run/problems.json").read_text(encoding="utf-8"))["videos"]
R = json.loads(pathlib.Path("run/holds_route.json").read_text(encoding="utf-8"))
test = set(pathlib.Path("run/test_v2_videos.txt").read_text().split()); exc = set(pathlib.Path("run/test_v2_excluded.txt").read_text().split())
side = lambda v: "test" if v in test else "testx" if v in exc else "train"
img = {}
for d in ("holdclick", "holdclick_train", "holdclick_new", "holdclick_new2", "holdclick_noprob"):
    for f in pathlib.Path(d).glob("v*.jpg"): img.setdefault(f.stem, f"/{d}/{f.name}")
rows = collections.Counter()
import csv
for r in csv.DictReader(open("run/moves.csv", encoding="utf-8")):
    if r["ok_label"] == "True": rows[r["video_id"]] += 1
tile = lambda v: dict(v=v, img=img[v], p=P[v]["problem"], w=P[v]["wall"], c=P[v].get("colour") or "", side=side(v), n=rows[v], h=[[round(h[0], 4), round(h[1], 4)] for h in R[v]["holds"]])

A = json.load(open("run/problem_check/same_wall_all.json", encoding="utf-8")); B = json.load(open("run/problem_check/find_same.json", encoding="utf-8"))
G = {}
def add(a, b, why, score):
    pa, pb = P[a]["problem"], P[b]["problem"]
    if pa == pb: return
    k = tuple(sorted((pa, pb))); g = G.setdefault(k, dict(score=0, why=set(), a=a, b=b, best=-1))
    g["why"].add(why); g["score"] = max(g["score"], score)
    if score > g["best"]: g["best"], g["a"], g["b"] = score, a, b
for x in A:
    ov, one, n, ok = x["ov"] or 0, x["ov_one"] or 0, x["inliers"], x["colour_ok"]
    if ov >= 0.2: add(x["a"], x["b"], f"벽 대조(특징점 {n}), 홀드 겹침 {ov}", 2 + ov + min(n, 500) / 1000)
    elif n >= 60 and ok: add(x["a"], x["b"], f"같은 벽(특징점 {n}), 색이 같거나 비슷", 1 + min(n, 500) / 1000)
    elif one >= 0.6 and ok and n >= 20: add(x["a"], x["b"], f"약한 벽 대조(특징점 {n}), 한쪽 겹침 {one}", 0.8 + one / 10)
for x in B:
    if x["sim"] >= 0.72: add(x["a"], x["b"], f"홀드 배치 닮음 {x['sim']} (벽 사진 없이)", 0.5 + x["sim"] / 10)
L = []
for (pa, pb), g in G.items():
    a, b = g["a"], g["b"]; cross = (side(a) == "train") != (side(b) == "train")
    if side(a) == "train" and side(b) != "train": a, b = b, a                    # the test side on the left
    L.append(dict(k=f"{pa}~{pb}", cross=cross, score=round(g["score"], 3), why=" · ".join(sorted(g["why"])), a=tile(a), b=tile(b)))
L.sort(key=lambda x: (not x["cross"], -x["score"]))
CSS = """body{font-family:sans-serif;background:#111;color:#eee;margin:16px}h3{margin:26px 0 4px}h4{margin:10px 0 4px;font-weight:normal;color:#bbb}.row{display:flex;flex-wrap:wrap;gap:6px}
.t{border:3px solid #444;padding:2px}.t.test{border-color:#e33}.t.testx{border-color:#e90}.t.train{border-color:#39c}.t .im{position:relative}.t img{width:100%;display:block}
.t i{position:absolute;width:7px;height:7px;margin:-4px 0 0 -4px;border-radius:50%;background:#f33;border:1px solid #fff}.cap{font-size:12px;margin-top:2px;line-height:1.3}.cap b{font-size:14px}
#bar{position:sticky;top:0;background:#111;padding:8px 0;z-index:5;border-bottom:1px solid #333}button{font-size:15px;padding:6px 12px}textarea{width:100%;height:60px}li{margin:3px 0}
.r{display:flex;gap:6px;margin:6px 0;align-items:center}.r label{padding:7px 14px;border:1px solid #555;border-radius:4px;cursor:pointer;font-size:14px}.r input{display:none}
.r label:has(input:checked).same{background:#9a2222}.r label:has(input:checked).diff{background:#1d7a3a}.r label:has(input:checked).unsure{background:#8a6a00}.why{color:#aaa;font-size:13px}.x{color:#fc6}"""
TILE = """const SIDE={test:'테스트',testx:'테스트 문제(제외)',train:'학습'};
const tile=a=>`<div class="t ${a.side}" style="width:${TW}px"><div class=im><img loading=lazy src="${a.img}">${a.h.map(h=>`<i style="left:${h[0]*100}%;top:${h[1]*100}%"></i>`).join('')}</div><div class=cap><b>${a.p}</b> ${a.c||'색 없음'} · ${SIDE[a.side]} · ${a.w} · ${a.n}줄<br>${a.v}</div>${EXTRA(a)}</div>`;"""
pairs = f"""<!doctype html><meta charset=utf-8><title>의심 쌍 판정</title><style>{CSS}</style>
<h2>같은 문제일 수 있는 쌍 — {len(L)}쌍 (테스트 ↔ 학습 {sum(x['cross'] for x in L)}쌍이 먼저)</h2>
<p>기계가 조금이라도 의심한 문제 쌍을 전부 모았습니다. 문턱을 일부러 낮게 잡아 대부분은 다른 문제일 것입니다. 쌍마다 대표 영상 하나씩을 나란히 놓았습니다(같은 번호의 다른 영상은 색별 페이지에 있습니다).</p><ul>
<li>테두리: <span style="color:#e33">빨강 = 테스트 채점</span>, <span style="color:#e90">주황 = 테스트 문제라 학습에서 뺀 것</span>, <span style="color:#39c">파랑 = 학습</span>. 빨간 점 = 클릭한 문제 홀드.</li>
<li><span class=x>테스트 ↔ 학습</span> 쌍에서 <b>같은 문제</b>가 나오면 누수입니다. 그 아래는 학습끼리의 쌍입니다(검증 묶음에 영향).</li>
<li>쌍마다 <b>같은 문제 / 다른 문제 / 모르겠음</b>을 고르고, 다 보면 <b>내보내기</b>를 눌러 나온 글자를 복사해 주세요. 중간에 내보내도 됩니다.</li>
<li>기계가 못 찾는 쌍(같은 문제를 옆과 뒤에서 찍은 것 등)은 여기에 없습니다. 그런 것은 <a href="colour.html" style="color:#8cf">색별 페이지</a>에서 영상에 같은 숫자를 적어 묶어 주세요.</li></ul>
<div id=bar><button onclick="exp()">내보내기</button> <span id=cnt></span><textarea id=out readonly placeholder="내보내기를 누르면 여기에 결과가 나옵니다"></textarea></div><div id=body></div>
<script>const L=__DATA__,K='pairs_check',TW=300,EXTRA=a=>'';{TILE}
body.innerHTML=L.map((x,i)=>`<h3 class="${{x.cross?'x':''}}">${{i+1}}. ${{x.k}}${{x.cross?' · 테스트 ↔ 학습':' · 학습끼리'}}</h3><div class=why>${{x.why}}</div>
<div class=r data-k="${{x.k}}"><label class=same><input type=radio name="p${{i}}" value=same> 같은 문제</label><label class=diff><input type=radio name="p${{i}}" value=diff> 다른 문제</label><label class=unsure><input type=radio name="p${{i}}" value=unsure> 모르겠음</label></div>
<div class=row>${{tile(x.a)}}${{tile(x.b)}}</div>`).join('');
function get(){{const o={{}};document.querySelectorAll('.r').forEach(r=>{{const e=r.querySelector('input:checked');if(e)o[r.dataset.k]=e.value}});return o}}
function show(){{const o=get();cnt.textContent='판정 '+Object.keys(o).length+' / '+L.length+' · 같은 문제 '+Object.values(o).filter(v=>v=='same').length}}
function exp(){{out.value=JSON.stringify(get());out.select()}}
try{{const s=JSON.parse(localStorage.getItem(K)||'{{}}');document.querySelectorAll('.r').forEach(r=>{{const v=s[r.dataset.k];if(v)r.querySelector(`input[value=${{v}}]`).checked=true}})}}catch(e){{}}
document.addEventListener('change',()=>{{try{{localStorage.setItem(K,JSON.stringify(get()))}}catch(e){{}};show()}});show()</script>"""
out = pathlib.Path("run/problem_check"); (out / "pairs.html").write_text(pairs.replace("__DATA__", json.dumps(L, ensure_ascii=False)), encoding="utf-8")

# colour page: families of colours that get confused sit together; a number typed on two tiles ties them
FAM = [("빨강·주황·핑크", {"빨강", "주황", "핑크"}), ("검정", {"검정"}), ("파랑·하늘", {"파랑", "하늘"}), ("노랑", {"노랑"}), ("보라", {"보라"}), ("초록·연두", {"초록", "연두"}), ("흰색·회색", {"흰색", "회색"}), ("색 없음", {""})]
C = []
for name, cs in FAM:
    vs = [tile(v) for v in P if v in img and v in R and (P[v].get("colour") or "") in cs]
    key = lambda a: (a["w"], a["p"], a["v"])
    C.append(dict(c=name, test=sorted([a for a in vs if a["side"] != "train"], key=key), train=sorted([a for a in vs if a["side"] == "train"], key=key)))
colour = f"""<!doctype html><meta charset=utf-8><title>색별 문제 확인</title><style>{CSS}
.g{{width:100%;box-sizing:border-box;margin-top:3px;padding:5px;background:#222;color:#fff;border:1px solid #666;font-size:15px}}.g.on{{background:#7a1d1d;border-color:#f66}}</style>
<h2>색별 문제 확인 — 영상 {sum(len(c['test']) + len(c['train']) for c in C)}개</h2>
<p>기계 대조가 못 찾는 같은 문제(옆에서 찍은 것과 뒤에서 찍은 것 등)를 사람이 묶는 페이지입니다.</p><ul>
<li>헷갈리는 색끼리 한 묶음으로 모았습니다. 묶음마다 위 줄 = 테스트 쪽(<span style="color:#e33">빨강 = 채점</span>, <span style="color:#e90">주황 = 학습에서 뺀 것</span>), 아래 줄 = <span style="color:#39c">학습</span>.</li>
<li><b>같은 문제인 영상들의 아래 칸에 같은 숫자를 적어 주세요.</b> 예: 옆에서 찍은 영상에 1, 뒤에서 찍은 영상에도 1. 다른 묶음은 2, 3 … 숫자는 페이지 전체에서 통합니다(색이 달라도 같은 숫자면 같은 문제).</li>
<li>이미 같은 번호(P…)인 영상끼리는 적지 않아도 됩니다. <b>번호가 다른데 같은 문제</b>인 것만 적으면 됩니다.</li>
<li>다 보면 <b>내보내기</b>를 눌러 나온 글자를 복사해 주세요.</li></ul>
<div id=bar><button onclick="exp()">내보내기</button> <span id=cnt></span><textarea id=out readonly placeholder="내보내기를 누르면 여기에 결과가 나옵니다"></textarea></div><div id=body></div>
<script>const C=__DATA__,K='colour_groups',TW=180,EXTRA=a=>`<input class=g data-v="${{a.v}}" data-p="${{a.p}}" placeholder="같은 문제 숫자">`;{TILE}
body.innerHTML=C.map(c=>`<h3>${{c.c}} — 테스트 쪽 ${{c.test.length}}개, 학습 ${{c.train.length}}개</h3><h4>테스트 쪽</h4><div class=row>${{c.test.map(tile).join('')||'없음'}}</div><h4>학습</h4><div class=row>${{c.train.map(tile).join('')||'없음'}}</div>`).join('');
function get(){{const o={{}};document.querySelectorAll('.g').forEach(e=>{{const v=e.value.trim();e.classList.toggle('on',!!v);if(v)(o[v]=o[v]||[]).push(e.dataset.v+' '+e.dataset.p)}});return o}}
function show(){{const o=get();cnt.textContent='묶음 '+Object.keys(o).length+'개 · 숫자 적은 영상 '+Object.values(o).reduce((s,x)=>s+x.length,0)+'개'}}
function exp(){{out.value=JSON.stringify(get());out.select()}}
try{{const s=JSON.parse(localStorage.getItem(K)||'{{}}');const m={{}};for(const g in s)s[g].forEach(x=>m[x.split(' ')[0]]=g);document.querySelectorAll('.g').forEach(e=>{{if(m[e.dataset.v])e.value=m[e.dataset.v]}})}}catch(e){{}}
document.addEventListener('input',()=>{{try{{localStorage.setItem(K,JSON.stringify(get()))}}catch(e){{}};show()}});show()</script>"""
(out / "colour.html").write_text(colour.replace("__DATA__", json.dumps(C, ensure_ascii=False)), encoding="utf-8")
print(len(L), "suspect problem pairs;", sum(x["cross"] for x in L), "test side vs train;", " | colour families:", " ".join(f"{c['c']} {len(c['test'])}+{len(c['train'])}" for c in C))
