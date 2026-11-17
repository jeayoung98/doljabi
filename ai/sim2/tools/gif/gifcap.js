// Runs inside the viewer page (index.html): renders chosen items frame by frame (two views + caption) and POSTs a GIF to the server.
import { GIFEncoder, quantize, applyPalette } from "https://cdn.jsdelivr.net/npm/gifenc@1.0.3/+esm";

export const ITEMS = [];
export const OPT = { footer: "2번 캡슐 시뮬 · 벽 1102-01 · 재영 체형 · 성인 기준+cos (서버 11/15) · 파랑=잡은 홀드 · 도착 홀드=판정 색 · 부하 1=사람 한도" };

const W = 960, HEAD = 128, PW = 480, PH = 520, FOOT = 30, H = HEAD + PH + FOOT;
const FONT = '"Apple SD Gothic Neo", "Malgun Gothic", system-ui, sans-serif';
const sleep = ms => new Promise(r => setTimeout(r, ms));

function wrap(ctx, text, maxW) {
  const out = []; let line = "";
  for (const ch of text) {
    if (ctx.measureText(line + ch).width > maxW && line) { out.push(line); line = ch.trimStart(); } else line += ch;
  }
  if (line) out.push(line);
  return out;
}

let FIT = null;                                  // {c: center, d: distance} for the loaded item
function fitItem() {
  const P = [];
  frames.forEach(f => { for (let n = 0; 7 * n + 2 < f.g.length; n++) P.push([f.g[7 * n], f.g[7 * n + 1], f.g[7 * n + 2]]); });
  (data.marks.lines || []).forEach(([a, b]) => P.push(a, b));
  (data.marks.pts || []).forEach(p => P.push(p));
  const to = String(data.to || ""); if (holdCenter[to]) P.push(holdCenter[to]);
  const lo = [0, 1, 2].map(i => Math.min(...P.map(p => p[i]))), hi = [0, 1, 2].map(i => Math.max(...P.map(p => p[i])));
  const c = new THREE.Vector3((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
  const zh = (hi[2] - lo[2]) / 2 + 0.3, xh = Math.hypot(hi[0] - lo[0], hi[1] - lo[1]) / 2 + 0.3;
  const tv = Math.tan(19 * Math.PI / 180), th = tv * PW / PH;
  FIT = { c, d: Math.max(3.6, zh / tv, xh / th) };
}
function camAt(k) {
  const dir = { back: out.clone(), side: side.clone().multiplyScalar(.92).addScaledVector(out, .38) }[k].normalize();
  camera.position.copy(FIT.c).addScaledVector(dir, FIT.d);
  controls.target.copy(FIT.c); camera.lookAt(FIT.c); controls.update();
}

async function loadItem(id) {
  select(id);
  for (let i = 0; i < 100; i++) { if (data && data.id === id && frames.length) { fitItem(); return; } await sleep(100); }
  throw new Error("no data " + id);
}

function drawFrame(ctx, k, note) {
  show(k, true);
  const f = frames[k], v = VERDICT[data.verdict];
  ctx.fillStyle = "#eef1f6"; ctx.fillRect(0, 0, W, H);
  for (const [i, vk, ko] of [[0, "back", "뒤에서"], [1, "side", "옆에서"]]) {
    camAt(vk);
    renderer.render(scene, camera);
    ctx.drawImage(renderer.domElement, 0, 0, PW, PH, i * PW, HEAD, PW, PH);
    ctx.fillStyle = "rgba(255,255,255,.85)"; ctx.fillRect(i * PW + 8, HEAD + 8, 62, 22);
    ctx.fillStyle = "#5b6577"; ctx.font = `600 13px ${FONT}`; ctx.fillText(ko, i * PW + 16, HEAD + 24);
  }
  ctx.fillStyle = "#c9cfda"; ctx.fillRect(PW - 1, HEAD, 2, PH);
  // header
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, W, HEAD);
  ctx.fillStyle = "#d9dee7"; ctx.fillRect(0, HEAD - 1, W, 1);
  ctx.fillStyle = "#1c2330"; ctx.font = `700 19px ${FONT}`;
  const title = data.label;
  ctx.fillText(title, 16, 30);
  let x = 16 + ctx.measureText(title).width + 12;
  const badge = v ? v[0] + (data.effort != null ? " " + data.effort : "") : "채점 안 함";
  ctx.font = `700 14px ${FONT}`;
  const bw = ctx.measureText(badge).width + 20;
  ctx.fillStyle = v ? v[1] : "#8a93a3";
  ctx.beginPath(); ctx.roundRect(x, 13, bw, 24, 12); ctx.fill();
  ctx.fillStyle = "#fff"; ctx.fillText(badge, x + 10, 30);
  ctx.font = `600 14px ${FONT}`; ctx.fillStyle = "#1747b8";
  let y = 54;
  for (const l of wrap(ctx, "▶ " + note, W - 32).slice(0, 2)) { ctx.fillText(l, 16, y); y += 19; }
  ctx.font = `13px ${FONT}`; ctx.fillStyle = "#5b6577";
  const why = (data.why || "").replace(/ · 순서 2가지를 시도한 것 중 가장 나은 결과/, "");
  if (why) { for (const l of wrap(ctx, "판정 이유: " + why, W - 32).slice(0, 1)) { ctx.fillText(l, 16, y); y += 18; } }
  const t = f.t == null ? "∞" : f.t.toFixed(2);
  const load = (k === 0 ? "현재 자세" : (f.phase || "")) + ` · 부하 ${t}${f.worst ? " (" + f.worst + ")" : ""} · 손발 이탈 ${f.drift} cm` + (f.hit ? ` · 겹침: ${f.hit}` : "");
  ctx.fillStyle = "#1c2330"; ctx.font = `13px ${FONT}`;
  ctx.fillText(`프레임 ${k + 1}/${frames.length} · ${load}`, 16, Math.max(y, 112));
  // footer
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, HEAD + PH, W, FOOT);
  ctx.fillStyle = "#5b6577"; ctx.font = `12px ${FONT}`;
  ctx.fillText(OPT.footer, 16, HEAD + PH + 20);
}

export async function makeOne(id, name, note) {
  setPlay(false);
  await loadItem(id);
  renderer.setPixelRatio(1); renderer.setSize(PW, PH, false);
  camera.aspect = PW / PH; camera.updateProjectionMatrix();
  const cv = document.createElement("canvas"); cv.width = W; cv.height = H;
  const ctx = cv.getContext("2d", { willReadFrequently: true });
  const gif = GIFEncoder();
  const n = frames.length;
  for (let k = 0; k < n; k++) {
    drawFrame(ctx, k, note);
    const rgba = ctx.getImageData(0, 0, W, H).data;
    const pal = quantize(rgba, 256);
    const idx = applyPalette(rgba, pal);
    const delay = k === 0 ? 1200 : k === n - 1 ? 2200 : 260;
    gif.writeFrame(idx, W, H, { palette: pal, delay });
  }
  gif.finish();
  const bytes = gif.bytes();
  const r = await fetch("/save?name=" + encodeURIComponent(name), { method: "POST", body: bytes });
  return `${await r.text()} (${n} frames)`;
}

export async function makeAll(only) {
  const res = [];
  for (const [id, name, note] of ITEMS) { if (only && !only.includes(id)) continue; res.push(await makeOne(id, name, note)); }
  fit();
  return res;
}

export async function still(id, k, name) {      // one composed frame as PNG, for checking
  setPlay(false);
  await loadItem(id);
  renderer.setPixelRatio(1); renderer.setSize(PW, PH, false);
  camera.aspect = PW / PH; camera.updateProjectionMatrix();
  const cv = document.createElement("canvas"); cv.width = W; cv.height = H;
  const ctx = cv.getContext("2d");
  const note = ITEMS.find(x => x[0] === id)[2];
  drawFrame(ctx, k < 0 ? frames.length + k : k, note);
  const blob = await new Promise(r => cv.toBlob(r, "image/png"));
  const r = await fetch("/save?name=" + encodeURIComponent(name), { method: "POST", body: blob });
  fit();
  return r.text();
}

// One GIF for a whole route (run_route.py): every item of the group in order, each with its own title and verdict badge.
// every: keep one frame in `every` inside a step (the first and last frame of a step are always kept).
export async function makeRoute(group, name, every = 3) {
  setPlay(false);
  const ids = manifest.items.filter(x => x.group === group).map(x => x.id);
  renderer.setPixelRatio(1); renderer.setSize(PW, PH, false);
  camera.aspect = PW / PH; camera.updateProjectionMatrix();
  const cv = document.createElement("canvas"); cv.width = W; cv.height = H;
  const ctx = cv.getContext("2d", { willReadFrequently: true });
  const gif = GIFEncoder();
  let total = 0;
  await loadItem(ids[0]); const a = FIT;                  // one camera for the whole route: first and last pose in view
  await loadItem(ids[ids.length - 1]); const b = FIT;
  const ROUTE_FIT = { c: a.c.clone().add(b.c).multiplyScalar(.5), d: Math.max(a.d, b.d, a.c.distanceTo(b.c) / (2 * Math.tan(19 * Math.PI / 180)) + 1) };
  for (const [s, id] of ids.entries()) {
    await loadItem(id); FIT = ROUTE_FIT;
    const n = frames.length;
    for (let k = 0; k < n; k++) {
      if (k && k < n - 1 && k % every) continue;
      drawFrame(ctx, k, `${s === 0 ? "시작" : "단계 " + s}/${ids.length - 1}`);
      const rgba = ctx.getImageData(0, 0, W, H).data;
      const pal = quantize(rgba, 256);
      gif.writeFrame(applyPalette(rgba, pal), W, H, { palette: pal, delay: k === n - 1 ? 1100 : k === 0 ? 500 : 220 });
      total++;
    }
  }
  gif.finish();
  const r = await fetch("/save?name=" + encodeURIComponent(name), { method: "POST", body: gif.bytes() });
  fit();
  return `${await r.text()} (${ids.length} items, ${total} frames)`;
}
