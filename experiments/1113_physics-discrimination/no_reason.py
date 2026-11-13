"""Page to tag the reason of every card judged "no" in the precision review (11/13, S15P31A203-441).

The labels of 437 only say ok / meh / no. "no" mixes moves the physics could reject (out of reach, cannot stay on) with
dabs (the limb lands on a hold of another problem: neither the candidate model nor the physics knows those holds), so
phys_disc.py cannot say how well the physics separates the cards it could separate. Here the judge tags the 33 "no"
cards again; no new judgement of ok / meh / no.
Reasons (more than one may be ticked): reach = cannot get there without jumping, stay = gets there but cannot stay on
the wall, dab = a hold of another problem, other.
Input (in run/): tf_misses/prec_review{,_allholds}/cards.json, the label files and the card images of 437.
Usage (from run/, R = <repo>; no numpy): python $R/experiments/1113_physics-discrimination/no_reason.py
  -> run/tf_misses/no_reason.html (the "tf-misses" preview, port 8771: http://localhost:8771/no_reason.html)
  Choices stay in the browser (localStorage "no_reason"); 내보내기 gives JSON {"<set>:<card n>": [reasons]}.
  Save it as run/tf_misses/no_reasons_jjy.json; phys_disc.py then adds its section 4.
"""
import json, pathlib

SETS = (("e", "", "labels_1111_jjy.json", "쓴 홀드 조건"), ("r", "_allholds", "labels_1112_jjy.json", "문제 홀드 전부 조건"))    # keys as phys_disc.py
WHY = (("reach", "닿지 않음"), ("stay", "버틸 수 없음"), ("dab", "댑"), ("other", "그 밖"))

if __name__ == "__main__":
    cards = []
    for key, tag, lab, name in SETS:
        C = json.load(open(f"tf_misses/prec_review{tag}/cards.json", encoding="utf-8")); L = json.load(open(f"tf_misses/prec_review{tag}/{lab}"))
        cards += [dict(id=f"{key}:{c['n']}", img=f"prec_review{tag}/cards/{c['n']}.jpg", row=c["row"], name=name, wall=c["kind"] == "wall") for c in C if L.get(str(c["n"])) == "no"]
    G = {}
    for c in sorted(cards, key=lambda c: (c["row"], c["id"])): G.setdefault(c["row"], []).append(c)
    card = lambda c: (f'<div class=card data-id="{c["id"]}"><img loading=lazy src="{c["img"]}"><div class=cap>{c["name"]} · {"발 벽 선택지" if c["wall"] else "홀드 후보"}</div><div class=r>'
                      + "".join(f'<label class={k}><input type=checkbox value={k}> {t}</label>' for k, t in WHY) + "</div></div>")
    body = "".join(f"<h3>자세 {g + 1} / {len(G)}</h3><div class=row>{''.join(card(c) for c in cs)}</div>" for g, cs in enumerate(G.values()))
    html = ("<!doctype html><meta charset=utf-8><title>아님 사유 표시</title><style>body{font-family:sans-serif;background:#111;color:#eee;margin:16px;max-width:1900px}"
            ".row{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:26px}.card{border:2px solid #444;padding:5px;width:320px}.card.done{border-color:#2a6}"
            ".card img{width:100%;display:block}.cap{font-size:12px;color:#aaa;margin-top:4px}.r{display:flex;gap:4px;margin-top:5px}"
            ".r label{flex:1;text-align:center;padding:7px 0;border:1px solid #555;border-radius:4px;cursor:pointer;font-size:13px}.r input{display:none}"
            ".r label:has(input:checked).reach,.r label:has(input:checked).stay{background:#9a2222}.r label:has(input:checked).dab{background:#2b5fa8}.r label:has(input:checked).other{background:#666}"
            "#bar{position:sticky;top:0;background:#111;padding:8px 0;z-index:2;border-bottom:1px solid #333}button{font-size:15px;padding:6px 12px}textarea{width:100%;height:70px}li{margin:3px 0}</style>"
            f"<h2>\"아님\" 카드의 사유 — 카드 {len(cards)}개, 자세 {len(G)}개</h2>"
            "<p>전에 <b>아님</b>으로 표시한 카드만 모았습니다. 쓸 만함 / 애매 / 아님은 다시 고르지 않습니다. <b>왜 아님이었는지</b>만 고릅니다. 여러 개를 함께 골라도 됩니다.</p><ul>"
            "<li><b>그림:</b> 흰 선 = 지금 자세, 노란 화살표 = 옮기는 손발과 도착점(동그라미 = 홀드, 네모 = 벽, X = 허공), 빨간 선 = 옮긴 뒤의 예상 자세</li>"
            "<li><b>닿지 않음:</b> 뛰지 않고는 그 자리에 손발이 가지 않는다</li><li><b>버틸 수 없음:</b> 닿기는 하지만 옮긴 뒤 벽에 붙어 있을 수 없다</li>"
            "<li><b>댑:</b> 도착점이 다른 문제의 홀드 위다 (그 문제의 홀드가 아닌 것을 밟거나 잡는다)</li><li><b>그 밖:</b> 위 셋이 아니거나 기억나지 않는다</li>"
            "<li>고른 값은 이 브라우저에 저장됩니다. 다 고르면 <b>내보내기</b>를 눌러 나온 글자를 전부 복사해 주세요.</li></ul>"
            "<div id=bar><button onclick=\"exp()\">내보내기</button> <span id=cnt></span><textarea id=out readonly placeholder='내보내기를 누르면 여기에 결과가 나옵니다'></textarea></div>"
            f"{body}"
            "<script>const K='no_reason';"
            "function get(){const o={};document.querySelectorAll('.card').forEach(c=>{const v=[...c.querySelectorAll('input:checked')].map(e=>e.value);if(v.length)o[c.dataset.id]=v});return o}"
            "function show(){const o=get();document.querySelectorAll('.card').forEach(c=>c.classList.toggle('done',c.dataset.id in o));"
            "cnt.textContent='표시 '+Object.keys(o).length+' / '+document.querySelectorAll('.card').length}"
            "function exp(){out.value=JSON.stringify(get());out.select()}"
            "try{const s=JSON.parse(localStorage.getItem(K)||'{}');document.querySelectorAll('.card').forEach(c=>(s[c.dataset.id]||[]).forEach(v=>{const e=c.querySelector(`input[value=${v}]`);if(e)e.checked=true}))}catch(e){}"
            "document.addEventListener('change',()=>{try{localStorage.setItem(K,JSON.stringify(get()))}catch(e){};show()});show()</script>")
    pathlib.Path("tf_misses/no_reason.html").write_text(html, encoding="utf-8")
    print(len(cards), "cards judged no,", len(G), "stances,", sum(c["wall"] for c in cards), "foot wall options -> tf_misses/no_reason.html")
