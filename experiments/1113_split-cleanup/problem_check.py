"""Page to check the automatic wall / problem groups by eye. Run from Desktop/label-pose-20261106 (json only).
-> run/problem_check/index.html, served from the label-pose folder (port 8774): /run/problem_check/index.html"""
import json, pathlib, collections

P = json.loads(pathlib.Path("run/problems.json").read_text(encoding="utf-8"))["videos"]
R = json.loads(pathlib.Path("run/holds_route.json").read_text(encoding="utf-8"))
test = set(pathlib.Path("run/test_v2_videos.txt").read_text().split()); exc = set(pathlib.Path("run/test_v2_excluded.txt").read_text().split())
img = {}
for d in ("holdclick", "holdclick_train", "holdclick_new", "holdclick_new2", "holdclick_noprob"):
    for f in pathlib.Path(d).glob("v*.jpg"): img.setdefault(f.stem, f"/{d}/{f.name}")
walls = collections.defaultdict(list)
for v, x in P.items():
    if v in img and v in R:
        walls[x["wall"]].append(dict(v=v, img=img[v], p=x["problem"], c=x.get("colour", ""), side="test" if v in test else "testx" if v in exc else "train",
                                     h=[[round(h[0], 4), round(h[1], 4)] for h in R[v]["holds"]]))
W = []
for w, vs in walls.items():
    if len(vs) < 2: continue
    vs.sort(key=lambda a: (a["p"], a["v"])); sides = {a["side"] != "train" for a in vs}
    W.append(dict(w=w, mixed=len(sides) == 2, n=len(vs), np=len({a["p"] for a in vs}), vs=vs))
W.sort(key=lambda a: (not a["mixed"], -a["n"]))
single = sum(len(vs) == 1 for vs in walls.values())
html = """<!doctype html><meta charset=utf-8><title>벽·문제 묶음 확인</title><style>
body{font-family:sans-serif;background:#111;color:#eee;margin:16px}h3{margin:26px 0 6px}.row{display:flex;flex-wrap:wrap;gap:8px}
.t{width:200px;border:3px solid #444;padding:3px;position:relative}.t.test{border-color:#e33}.t.testx{border-color:#e90}.t.train{border-color:#39c}
.t .im{position:relative}.t img{width:100%;display:block}.t i{position:absolute;width:7px;height:7px;margin:-4px 0 0 -4px;border-radius:50%;background:#f33;border:1px solid #fff}
.cap{font-size:12px;margin-top:3px;line-height:1.35}.cap b{font-size:14px}.r{display:flex;gap:6px;margin:8px 0;align-items:center}
.r label{padding:6px 12px;border:1px solid #555;border-radius:4px;cursor:pointer;font-size:14px}.r input[type=radio]{display:none}
.r label:has(input:checked).ok{background:#1d7a3a}.r label:has(input:checked).bad{background:#9a2222}.r input[type=text]{flex:1;max-width:600px;padding:6px;background:#222;color:#eee;border:1px solid #555}
#bar{position:sticky;top:0;background:#111;padding:8px 0;z-index:5;border-bottom:1px solid #333}button{font-size:15px;padding:6px 12px}textarea{width:100%;height:60px}.mixed{color:#fc6}li{margin:3px 0}
</style><h2>벽·문제 묶음 확인 — 영상이 2개 이상인 벽 __NW__개</h2>
<p>벽 대조와 홀드 겹침으로 <b>자동으로</b> 정한 묶음입니다. 같은 벽으로 묶인 영상을 나란히 놓았습니다. 빨간 점은 그 영상에서 클릭한 문제 홀드입니다.</p><ul>
<li>테두리: <span style="color:#e33">빨강 = 테스트 v2 채점 영상</span>, <span style="color:#e90">주황 = 테스트 문제의 다른 시도(학습에서 뺌)</span>, <span style="color:#39c">파랑 = 학습 영상</span></li>
<li><b>볼 것 ①</b> 같은 문제 번호(P…)끼리 정말 같은 문제인가(같은 색 홀드, 같은 배치).</li>
<li><b>볼 것 ②</b> <span class=mixed>테스트와 학습이 같이 있는 벽</span>에서, 빨강·주황 영상과 <b>같은 문제인데 번호가 다른 파랑 영상</b>이 있는가. 있으면 그것이 누수입니다. 이런 벽을 맨 위에 두었습니다.</li>
<li>벽마다 <b>맞음</b> 또는 <b>틀린 것 있음</b>을 고르고, 틀리면 어느 영상인지 적어 주세요. 다 보면 <b>내보내기</b>를 눌러 나온 글자를 복사해 주세요.</li>
<li>영상이 하나뿐인 벽 __SINGLE__개는 비교할 상대가 없어 여기에 없습니다.</li></ul>
<div id=bar><button onclick="exp()">내보내기</button> <span id=cnt></span><textarea id=out readonly placeholder="내보내기를 누르면 여기에 결과가 나옵니다"></textarea></div><div id=body></div>
<script>const W=__DATA__,K='problem_check',SIDE={test:'테스트',testx:'테스트 문제(제외)',train:'학습'};
body.innerHTML=W.map(w=>`<h3 class="${w.mixed?'mixed':''}">${w.w} — 영상 ${w.n}개, 문제 ${w.np}개${w.mixed?' · 테스트와 학습이 같이 있음':''}</h3>
<div class=r data-w="${w.w}"><label class=ok><input type=radio name="${w.w}" value=ok> 맞음</label><label class=bad><input type=radio name="${w.w}" value=bad> 틀린 것 있음</label><input type=text placeholder="틀린 것: 영상 앞 몇 글자와 이유"></div>
<div class=row>${w.vs.map(a=>`<div class="t ${a.side}"><div class=im><img loading=lazy src="${a.img}">${a.h.map(h=>`<i style="left:${h[0]*100}%;top:${h[1]*100}%"></i>`).join('')}</div>
<div class=cap><b>${a.p}</b> ${a.c} · ${SIDE[a.side]}<br>${a.v}</div></div>`).join('')}</div>`).join('');
function get(){const o={};document.querySelectorAll('.r').forEach(r=>{const e=r.querySelector('input:checked'),t=r.querySelector('input[type=text]').value;if(e||t)o[r.dataset.w]={v:e?e.value:'',note:t}});return o}
function show(){cnt.textContent='표시 '+Object.values(get()).filter(x=>x.v).length+' / '+W.length}
function exp(){out.value=JSON.stringify(get());out.select()}
try{const s=JSON.parse(localStorage.getItem(K)||'{}');document.querySelectorAll('.r').forEach(r=>{const x=s[r.dataset.w];if(!x)return;if(x.v)r.querySelector(`input[value=${x.v}]`).checked=true;r.querySelector('input[type=text]').value=x.note||''})}catch(e){}
document.addEventListener('input',()=>{try{localStorage.setItem(K,JSON.stringify(get()))}catch(e){};show()});show()</script>"""
out = pathlib.Path("run/problem_check"); out.mkdir(exist_ok=True)
(out / "index.html").write_text(html.replace("__NW__", str(len(W))).replace("__SINGLE__", str(single)).replace("__DATA__", json.dumps(W, ensure_ascii=False)), encoding="utf-8")
print(len(W), "walls with 2+ videos,", sum(w["mixed"] for w in W), "with test and train together,", sum(w["n"] for w in W), "videos;", single, "single-video walls")
