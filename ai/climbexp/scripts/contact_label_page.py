"""Write index.html next to contact_label_kit.py's items.json: one item at a time, keys to answer, saved in the
browser (localStorage), CSV export. Usage: python scripts/contact_label_page.py data/contact_label"""
import json
import sys
from pathlib import Path

PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>손 접촉 라벨링</title>
<style>
body{font-family:sans-serif;margin:16px;background:#f4f4f4;color:#222}
#img{max-width:100%;border:1px solid #999}
.keys span{display:inline-block;margin:2px 6px 2px 0;padding:4px 8px;background:#fff;border:1px solid #bbb;border-radius:4px;cursor:pointer}
#ans{font-weight:bold;color:#c00}
textarea{width:100%;height:120px}
</style></head><body>
<div><b id="pos"></b> &nbsp; <span id="meta"></span> &nbsp; 현재 답: <span id="ans"></span> <span id="flag"></span></div>
<p class="keys">
<span data-k="1">1</span><span data-k="2">2</span><span data-k="3">3</span><span data-k="4">4</span>
<span data-k="5">5</span><span data-k="6">6</span><span data-k="7">7</span><span data-k="8">8</span>
<span data-k="0">0 잡은 홀드에 번호 없음</span><span data-k="n">n 홀드에 안 닿음(벽, 허공)</span>
<span data-k="m">m 모름</span><span data-k="d">d 외곽선 문제 표시(토글)</span>
<span data-k="ArrowLeft">← 이전</span><span data-k="ArrowRight">→ 다음</span>
</p>
<p>하늘색 십자 = 손 중심(손목, 검지, 새끼, 엄지 평균), 하늘색 점 = 손목. 번호는 손에서 가까운 순. 왼쪽 = 손 주변 확대, 오른쪽 = 전체 화면(하늘색 상자 = 확대 영역).</p>
<img id="img">
<p><button id="dl">CSV 저장</button> <button id="show">결과 보기</button></p>
<textarea id="out" readonly></textarea>
<script>
const ITEMS = __ITEMS__;
const KEY = "contact_label_v1";
let st = {}; try { st = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
let i = ITEMS.findIndex(it => !(it.item in st)); if (i < 0) i = 0;
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} };
function draw() {
  const it = ITEMS[i], a = st[it.item] || {};
  document.getElementById("img").src = "img/" + encodeURIComponent(it.item) + ".jpg";
  document.getElementById("pos").textContent = (i + 1) + " / " + ITEMS.length + " (완료 " + Object.keys(st).filter(k => st[k].a !== undefined).length + ")";
  document.getElementById("meta").textContent = it.video + " " + (it.limb == "LH" ? "왼손" : "오른손") + " frame " + it.frame + " 후보 " + it.candidates.length + "개";
  document.getElementById("ans").textContent = a.a === undefined ? "-" : a.a;
  document.getElementById("flag").textContent = a.d ? "[외곽선 문제]" : "";
}
function csv() {
  const rows = ["item,video,frame,limb,assigned,answer,answer_hold,outline_flag,candidates"];
  for (const it of ITEMS) {
    const a = st[it.item]; if (!a || a.a === undefined) continue;
    const n = parseInt(a.a), hold = n >= 1 && n <= it.candidates.length ? it.candidates[n - 1] : "";
    rows.push([it.item, it.video, it.frame, it.limb, it.assigned, a.a, hold, a.d ? 1 : 0, it.candidates.join("|")].join(","));
  }
  return rows.join("\\n");
}
function key(k) {
  const it = ITEMS[i];
  if (k == "ArrowLeft") { i = Math.max(0, i - 1); return draw(); }
  if (k == "ArrowRight") { i = Math.min(ITEMS.length - 1, i + 1); return draw(); }
  if (k == "d") { st[it.item] = Object.assign(st[it.item] || {}, {d: !(st[it.item] || {}).d}); save(); return draw(); }
  const n = parseInt(k);
  if ((n >= 1 && n <= it.candidates.length) || k == "0" || k == "n" || k == "m") {
    st[it.item] = Object.assign(st[it.item] || {}, {a: k}); save();
    i = Math.min(ITEMS.length - 1, i + 1); draw();
  }
}
document.addEventListener("keydown", e => key(e.key));
document.querySelectorAll(".keys span").forEach(s => s.onclick = () => key(s.dataset.k));
document.getElementById("show").onclick = () => document.getElementById("out").value = csv();
document.getElementById("dl").onclick = () => {
  const u = URL.createObjectURL(new Blob([csv()], {type: "text/csv"}));
  const l = document.createElement("a"); l.href = u; l.download = "contact_labels.csv"; l.click();
};
draw();
</script></body></html>"""

d = Path(sys.argv[1])
items = json.loads((d / "items.json").read_text(encoding="utf-8"))
(d / "index.html").write_text(PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)), encoding="utf-8")
print(f"{d / 'index.html'}: {len(items)} items")
