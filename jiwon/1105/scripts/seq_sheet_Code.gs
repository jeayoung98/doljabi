/**
 * 돌잡이 동작 라벨러 ↔ 구글 시트 연결 스크립트 (v1 동작 시퀀스 + v2 대표 동작)
 * - v1(doljabi_seq_labeler.html): 탭 '전체', '<작업자>'          (요청에 ns 없음)
 * - v2(doljabi_kf_labeler.html):  탭 'v2_전체', 'v2_<작업자>'    (요청에 ns=v2)
 * v3: v1 저장은 자기 영상만 + 받아온 뒤 시트가 바뀐 영상은 덮어쓰지 않음 (옛날 탭·다른 사람 것 덮어쓰기 방지)
 * 고친 뒤: 저장 → 배포 → 배포 관리 → ✏️ → 버전: 새 버전 → 배포 (URL 그대로)
 */
const TOKEN = 'SET_TEAM_SHEET_TOKEN';
const KIND = 'seq';
const VERSION = 3;
const WORKERS = ['주하', '재영', '지원', '유진', '효정'];
const NS = {
  '':   { prefix: '',    all: '전체',    header: ["row_id","video_id","file_name","worker","status","source","move_no","from_frame","to_frame","n_frames","moved","lh","rh","lf","rf","kf_count","end_type","flag","fps","total_frames","note"] },
  'v2': { prefix: 'v2_', all: 'v2_전체', header: ["row_id","video_id","file_name","worker","status","source","kf_no","frame","kf_count","fps","total_frames","drive_id","note"] },
};
const TEXT_COLS = ['row_id', 'video_id', 'file_name', 'worker', 'status', 'source', 'moved', 'end_type', 'flag', 'drive_id', 'note'];
const OLD_CLIENT = '라벨러가 옛날 버전이에요 → 새 검수툴(zip)로 바꾸고, 열려 있는 라벨러 탭을 전부 닫았다가 하나만 다시 여세요';
const ns_ = function (k) { return NS[k || ''] || NS['']; };

function setup() {
  const ss = SpreadsheetApp.getActive();
  Object.keys(NS).forEach(function (k) {
    const cfg = NS[k];
    WORKERS.forEach(function (w) {
      const sh = tab_(ss, cfg.prefix + w, cfg);
      if (sh.getLastRow() <= 1) { sh.clear(); tab_(ss, cfg.prefix + w, cfg); }
      else ensureHeader_(sh, cfg.header);
    });
    rebuildAll_(ss, cfg);
  });
  ['Sheet1', '시트1'].forEach(function (n) {
    const s = ss.getSheetByName(n);
    if (s && s.getLastRow() === 0 && ss.getSheets().length > 1) ss.deleteSheet(s);
  });
}

function doGet(e) {
  try {
    const p = (e && e.parameter) || {};
    if (p.token !== TOKEN) return out_({ ok: false, error: '팀 비밀번호가 달라요' });
    const ss = SpreadsheetApp.getActive();
    const cfg = ns_(p.ns);
    if (p.action === 'ping') return out_({ ok: true, kind: KIND, version: VERSION, name: ss.getName(), tabs: workerTabs_(ss, cfg).map(function (s) { return s.getName(); }) });
    const rows = [];
    workerTabs_(ss, cfg).forEach(function (sh) { rows.push.apply(rows, rowObjs_(readTab_(sh))); });
    return out_({ ok: true, kind: KIND, version: VERSION, rows: rows });
  } catch (err) { return out_({ ok: false, error: String(err) }); }
}

function doPost(e) {
  try {
    const b = JSON.parse(e.postData.contents);
    if (b.token !== TOKEN) return out_({ ok: false, error: '팀 비밀번호가 달라요' });
    const cfg = ns_(b.ns);
    // v1 동작 시퀀스: 작업자는 자기 영상(또는 아직 아무도 안 가져간 영상)만, 받아온 버전 그대로일 때만 저장
    const guard = !b.ns && !b.admin;
    if (guard && !(b.client >= 3 && b.worker)) return out_({ ok: false, error: OLD_CLIENT });
    const lock = LockService.getScriptLock();
    lock.waitLock(25000);
    try {
      const ss = SpreadsheetApp.getActive();
      const ids = {};
      (b.video_ids || []).forEach(function (id) { ids[String(id)] = true; });
      let rows = b.rows || [];
      const rejected = {}, current = {};
      if (guard) {
        const cur = {};
        workerTabs_(ss, cfg).forEach(function (sh) {
          rowObjs_(readTab_(sh)).forEach(function (o) { if (ids[o.video_id]) (cur[o.video_id] = cur[o.video_id] || []).push(o); });
        });
        const base = b.base || {}, force = b.force || {};
        Object.keys(ids).forEach(function (id) {
          const rs = cur[id];
          if (!rs) return;
          const owner = rs[0].worker;
          const at = Math.max.apply(null, rs.map(function (o) { return Number(o.edited_at) || 0; }));
          let why = '';
          if (owner && owner !== '자동' && owner !== b.worker) why = 'owner';
          else if (!force[id] && at !== (Number(base[id]) || 0)) why = 'stale';
          if (why) { rejected[id] = why; current[id] = rs; delete ids[id]; }
        });
        // 저장은 항상 보낸 사람 탭으로
        rows = rows.filter(function (r) { return r.values && ids[String(r.values.video_id)]; })
                   .map(function (r) { r.values.worker = b.worker; return { tab: b.worker, values: r.values }; });
      }
      if (!Object.keys(ids).length) return out_({ ok: true, kind: KIND, version: VERSION, written: 0, removed: 0, accepted: [], rejected: rejected, current: current });
      const byTab = {};
      rows.forEach(function (r) { const t = cfg.prefix + (r.tab || '미지정'); (byTab[t] = byTab[t] || []).push(r.values); });
      Object.keys(byTab).forEach(function (t) { tab_(ss, t, cfg); });
      const cols = cfg.header.slice();   // 툴이 새 열을 보내면 자동으로 열 추가
      rows.forEach(function (r) { Object.keys(r.values || {}).forEach(function (k) { if (cols.indexOf(k) < 0) cols.push(k); }); });
      workerTabs_(ss, cfg).forEach(function (sh) { ensureHeader_(sh, cols); });
      let written = 0, removed = 0;
      workerTabs_(ss, cfg).forEach(function (sh) {
        const t = readTab_(sh);
        const vi = t.hdr.indexOf('video_id');
        const keep = t.vals.filter(function (r) { return String(r[vi]) !== '' && !ids[String(r[vi])]; });
        const add = (byTab[sh.getName()] || []).map(function (o) {
          return t.hdr.map(function (h) { return o[h] === undefined || o[h] === null ? '' : o[h]; });
        });
        removed += t.vals.length - keep.length;
        if (keep.length === t.vals.length && !add.length) return;
        written += add.length;
        writeTab_(sh, t.hdr, keep.concat(add), t.vals.length);
      });
      rebuildAll_(ss, cfg);
      SpreadsheetApp.flush();
      return out_({ ok: true, kind: KIND, version: VERSION, written: written, removed: removed, accepted: Object.keys(ids), rejected: rejected, current: current });
    } finally { lock.releaseLock(); }
  } catch (err) { return out_({ ok: false, error: String(err) }); }
}

function rowObjs_(t) {
  const rows = [];
  t.vals.forEach(function (r) {
    const o = {};
    t.hdr.forEach(function (h, i) { o[h] = r[i] === true ? 'TRUE' : r[i] === false ? 'FALSE' : String(r[i]); });
    if (o.video_id) rows.push(o);
  });
  return rows;
}
function tab_(ss, name, cfg) {
  let sh = ss.getSheetByName(name);
  if (!sh) sh = ss.insertSheet(name);
  if (sh.getLastRow() === 0) {
    sh.getRange(1, 1, 1, cfg.header.length).setValues([cfg.header]).setFontWeight('bold');
    sh.setFrozenRows(1);
    TEXT_COLS.forEach(function (c) {
      const i = cfg.header.indexOf(c);
      if (i >= 0) sh.getRange(2, i + 1, sh.getMaxRows() - 1, 1).setNumberFormat('@');
    });
  }
  return sh;
}
// '전체' 탭: 작업자 탭을 열 이름 기준으로 모아서 값으로 다시 씀
function rebuildAll_(ss, cfg) {
  const all = ss.getSheetByName(cfg.all) || ss.insertSheet(cfg.all, cfg.prefix ? ss.getSheets().length : 0);
  const tabs = workerTabs_(ss, cfg).map(readTab_);
  const H = cfg.header.slice();
  tabs.forEach(function (t) { t.hdr.forEach(function (h) { if (h && H.indexOf(h) < 0) H.push(h); }); });
  const vi = H.indexOf('video_id'), fi = H.indexOf('file_name'), ri = H.indexOf('row_id');
  const out = [];
  tabs.forEach(function (t) {
    const idx = H.map(function (h) { return t.hdr.indexOf(h); });
    t.vals.forEach(function (r) {
      const row = idx.map(function (i) { return i < 0 ? '' : r[i]; });
      if (String(row[vi]) !== '') out.push(row);
    });
  });
  out.sort(function (a, b) { return String(a[fi]).localeCompare(String(b[fi])) || String(a[ri]).localeCompare(String(b[ri])); });
  all.clear();
  const needC = H.length - all.getMaxColumns();
  if (needC > 0) all.insertColumnsAfter(all.getMaxColumns(), needC);
  all.getRange(1, 1, 1, H.length).setValues([H]).setFontWeight('bold');
  all.setFrozenRows(1);
  const need = out.length + 1 - all.getMaxRows();
  if (need > 0) all.insertRowsAfter(all.getMaxRows(), need);
  TEXT_COLS.forEach(function (c) {
    const i = H.indexOf(c);
    if (i >= 0) all.getRange(2, i + 1, all.getMaxRows() - 1, 1).setNumberFormat('@');
  });
  if (out.length) all.getRange(2, 1, out.length, H.length).setValues(out);
}
function ensureHeader_(sh, cols) {
  const n = sh.getLastColumn();
  const hdr = n ? sh.getRange(1, 1, 1, n).getValues()[0].map(String) : [];
  const miss = cols.filter(function (h) { return hdr.indexOf(h) < 0; });
  if (!miss.length) return;
  const need = hdr.length + miss.length - sh.getMaxColumns();
  if (need > 0) sh.insertColumnsAfter(sh.getMaxColumns(), need);
  sh.getRange(1, hdr.length + 1, 1, miss.length).setValues([miss]).setFontWeight('bold');
}
// 이 ns의 작업자 탭: 1행 첫 칸이 row_id 이고, 이름이 이 ns의 접두어로 시작 (v1은 다른 ns 접두어가 없는 탭)
function workerTabs_(ss, cfg) {
  const others = Object.keys(NS).map(function (k) { return NS[k].prefix; }).filter(function (p) { return p && p !== cfg.prefix; });
  return ss.getSheets().filter(function (sh) {
    const n = sh.getName();
    if (n === cfg.all || sh.getLastRow() < 1 || sh.getRange(1, 1).getValue() !== 'row_id') return false;
    if (cfg.prefix) return n.indexOf(cfg.prefix) === 0;
    return !others.some(function (p) { return n.indexOf(p) === 0; });
  });
}
function readTab_(sh) {
  const hdr = sh.getRange(1, 1, 1, sh.getLastColumn()).getValues()[0].map(String);
  const n = sh.getLastRow() - 1;
  const vals = n > 0 ? sh.getRange(2, 1, n, hdr.length).getValues() : [];
  return { hdr: hdr, vals: vals };
}
function writeTab_(sh, hdr, vals, oldN) {
  if (oldN > 0) sh.getRange(2, 1, oldN, hdr.length).clearContent();
  if (!vals.length) return;
  const need = vals.length + 1 - sh.getMaxRows();
  if (need > 0) sh.insertRowsAfter(sh.getMaxRows(), need);
  const fi = hdr.indexOf('file_name'), ri = hdr.indexOf('row_id');
  vals.sort(function (a, b) { return String(a[fi]).localeCompare(String(b[fi])) || String(a[ri]).localeCompare(String(b[ri])); });
  sh.getRange(2, 1, vals.length, hdr.length).setValues(vals);
}
function out_(o) {
  return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON);
}
