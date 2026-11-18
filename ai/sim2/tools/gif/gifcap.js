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
  for (let i = 0; i < 100; i++) { if (data && (data.id === id || (window.PV && data === PV[id])) && frames.length) { fitItem(); return; } await sleep(100); }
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

// A whole route as one smooth climb (for showing, not checking): the steps' saved frames are played back to back with no stop
// and no cut, poses eased between the saved frames (each body piece: position lerp + quaternion slerp, one ease-in-out per
// step), the camera rising with the torso. The step and its verdict sit small in a corner and change only when the step does.
// size: square GIF side in px. per: output frames per saved segment (at least 10 per step). ms: delay per output frame.
// Hold colours of the flow GIF, away from the limb colours (left arm blue, right arm red, left leg green, right leg purple):
// OTHER = not this problem's, OK = this problem's holds (can be used), GOAL = the hold the moving limb goes to in this step.
export const FLOW = { OTHER: 0xa7abb3, OK: 0xe9c46a, GOAL: 0x16d6d0, skinOpacity: 0.8 };
function flowColors() {
  const tg = new Set(data.targets || []), a = frames[0].contacts || {}, b = frames[frames.length - 1].contacts || {};
  const goal = new Set(Object.keys(b).filter(l => b[l] !== a[l]).map(l => String(b[l])));
  Object.entries(holds).forEach(([n, hs]) => hs.forEach(o => o.mat.color.set(goal.has(n) ? FLOW.GOAL : tg.has(n) ? FLOW.OK : FLOW.OTHER)));
  skinMeshes.forEach(({ mat }) => { mat.opacity = Math.min(mat.opacity, FLOW.skinOpacity); mat.transparent = true; mat.depthWrite = false; mat.needsUpdate = true; });
}
export async function makeFlow(group, name, { size = 440, per = 1.5, ms = 90, dist = 5, title = group, peek = [] } = {}) {
  setPlay(false);
  const ids = manifest.items.filter(x => x.group === group).map(x => x.id);
  renderer.setPixelRatio(1); renderer.setSize(size, size, false);
  camera.aspect = 1; camera.updateProjectionMatrix();
  const cv = document.createElement("canvas"); cv.width = size; cv.height = size;
  const ctx = cv.getContext("2d", { willReadFrequently: true });
  const gif = GIFEncoder();
  const torso = skinMeshes.map((s, n) => s.part === "T" ? n : -1).filter(n => n >= 0);
  const ease = u => u < .5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2;
  const qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
  const dir = out.clone().multiplyScalar(.97).addScaledVector(side, .25).normalize();
  let camT = null, total = 0, pal = null, lastG = null;
  const peeks = [];
  function pose(ga, gb, a) {
    skinMeshes.forEach(({ mesh }, n) => {
      const i = 7 * n;
      mesh.position.set(ga[i] + a * (gb[i] - ga[i]), ga[i + 1] + a * (gb[i + 1] - ga[i + 1]), ga[i + 2] + a * (gb[i + 2] - ga[i + 2]));
      qa.set(ga[i + 4], ga[i + 5], ga[i + 6], ga[i + 3]); qb.set(gb[i + 4], gb[i + 5], gb[i + 6], gb[i + 3]);
      mesh.quaternion.copy(qa.slerp(qb, a));
    });
    const c = new THREE.Vector3();
    torso.forEach(n => c.add(skinMeshes[n].mesh.position)); c.multiplyScalar(1 / Math.max(1, torso.length));
    return c;
  }
  function shot(c, text) {
    camT = camT ? camT.lerp(c, .08) : c.clone();
    camera.position.copy(camT).addScaledVector(dir, dist); controls.target.copy(camT); camera.lookAt(camT);
    renderer.render(scene, camera);
    ctx.drawImage(renderer.domElement, 0, 0, size, size, 0, 0, size, size);
    ctx.font = `600 13px ${FONT}`;
    const w = Math.max(ctx.measureText(text).width, ctx.measureText(title).width) + 16;
    ctx.fillStyle = "rgba(255,255,255,.82)"; ctx.fillRect(8, size - 50, w, 42);
    ctx.fillStyle = "#5b6577"; ctx.fillText(title, 16, size - 33);
    ctx.fillStyle = "#1c2330"; ctx.fillText(text, 16, size - 15);
    const key = [["문제 홀드", FLOW.OK], ["이번에 잡을 홀드", FLOW.GOAL]];      // small colour key, top left
    ctx.font = `12px ${FONT}`; let kx = 10;
    for (const [lab, c] of key) { const lw = ctx.measureText(lab).width;
      ctx.fillStyle = "rgba(255,255,255,.82)"; ctx.fillRect(kx - 2, 8, lw + 24, 20);
      ctx.fillStyle = "#" + c.toString(16).padStart(6, "0"); ctx.fillRect(kx + 3, 13, 10, 10);
      ctx.fillStyle = "#1c2330"; ctx.fillText(lab, kx + 17, 23); kx += lw + 30; }
    const rgba = ctx.getImageData(0, 0, size, size).data;
    pal = pal || quantize(rgba, 256);                // one palette for the whole GIF: smaller, and no colour flicker
    gif.writeFrame(applyPalette(rgba, pal), size, size, total ? { delay: ms } : { palette: pal, delay: ms });
    if (peek.includes(total)) peeks.push(new Promise(r => cv.toBlob(b => r(fetch("/save?name=" + encodeURIComponent(name.replace(/\.gif$/, `_${total}.png`)), { method: "POST", body: b })), "image/png")));
    total++;
  }
  for (const [s, id] of ids.entries()) {
    await loadItem(id);
    show(0, true); flowColors();                     // hold colours of this step, see-through mannequin
    const v = VERDICT[data.verdict], badge = v ? v[0] + (data.effort != null ? " " + data.effort : "") : "채점 안 함";
    const text = (s === 0 ? data.label : data.label.replace(/ \(실패 → 이어 붙임\)/, "")) + "  ·  " + badge + (/이어 붙임/.test(data.label) ? " (이어 붙임)" : "");
    const G = [];                                    // drop repeated poses (an IK bridge saves 8 copies of its end pose): glide instead
    for (const f of frames) { const p = G[G.length - 1]; if (!p || f.g.some((v, i) => i % 7 < 3 && Math.abs(v - p[i]) > .005)) G.push(f.g); }
    const seg = G.length - 1;
    if (seg <= 0) { if (lastG) for (let j = 1; j <= 8; j++) shot(pose(lastG, G[0], ease(j / 8)), text); else for (let j = 0; j < 8; j++) shot(pose(G[0], G[0], 0), text); lastG = G[0]; continue; }
    if (lastG) {                                     // the step before ended elsewhere (moves judged one by one): glide over
      let gap = 0;
      skinMeshes.forEach((_, n) => { gap = Math.max(gap, Math.hypot(lastG[7 * n] - G[0][7 * n], lastG[7 * n + 1] - G[0][7 * n + 1], lastG[7 * n + 2] - G[0][7 * n + 2])); });
      const T = gap > .01 ? Math.min(12, 4 + Math.round(gap / .05)) : 0;
      for (let j = 1; j <= T; j++) shot(pose(lastG, G[0], ease(j / T)), text);
    }
    lastG = G[seg];
    let path = 0;                                    // how far the body goes in this step: long glides get more frames (about 5 cm a frame)
    for (let k = 1; k <= seg; k++) { let m = 0; skinMeshes.forEach((_, n) => { m = Math.max(m, Math.hypot(G[k][7 * n] - G[k - 1][7 * n], G[k][7 * n + 1] - G[k - 1][7 * n + 1], G[k][7 * n + 2] - G[k - 1][7 * n + 2])); }); path += m; }
    const M = Math.max(8, Math.round(per * seg), Math.min(24, Math.round(path / .05)));
    for (let j = s === 0 ? 0 : 1; j <= M; j++) {    // j = 0 of a later step = where the step before ended
      const u = ease(j / M) * seg, k = Math.min(Math.floor(u), seg - 1);
      shot(pose(G[k], G[k + 1], u - k), text);
    }
  }
  for (let j = 0; j < 14; j++) shot(pose(frames[frames.length - 1].g, frames[frames.length - 1].g, 0), "탑 도착");
  gif.finish();
  await Promise.all(peeks);
  const r = await fetch("/save?name=" + encodeURIComponent(name), { method: "POST", body: gif.bytes() });
  fit();
  return `${await r.text()} (${ids.length} steps, ${total} frames)`;
}
