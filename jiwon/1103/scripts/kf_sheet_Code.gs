/**
 * 돌잡이 대표 동작 라벨러 v2 (doljabi_kf_labeler.html) ↔ 구글 시트 연결 스크립트
 * 탭: '전체'(보기용, 저장할 때마다 다시 채움) + 작업자별 탭. 행 하나 = 대표 동작 하나
 * 1) 저장 후 setup 실행 (처음 한 번)  2) 배포 → 새 배포 → 웹 앱 / 실행: 나 / 액세스: 모든 사용자
 * 고친 뒤: 배포 → 배포 관리 → ✏️ → 버전: 새 버전 → 배포 (URL 그대로)
 */
const TOKEN = 'SET_TEAM_SHEET_TOKEN';
const KIND = 'kf';
const VERSION = 1;
const WORKERS = ['주하', '재영', '지원', '유진', '효정'];
const HEADER = ["row_id","video_id","file_name","worker","status","source","kf_no","frame","kf_count","fps","total_frames","drive_id","note"];
const ALL_TAB = '전체';
const TEXT_COLS = ['row_id', 'video_id', 'file_name', 'worker', 'status', 'source', 'drive_id', 'note'];

function setup() {
  const ss = SpreadsheetApp.getActive();
  WORKERS.forEach(function (w) {
    const sh = tab_(ss, w);
    if (sh.getLastRow() <= 1) { sh.clear(); tab_(ss, w); }
    else ensureHeader_(sh, HEADER);
  });
  rebuildAll_(ss);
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
    if (p.action === 'ping') return out_({ ok: true, kind: KIND, version: VERSION, name: ss.getName(), tabs: workerTabs_(ss).map(function (s) { return s.getName(); }) });
    const rows = [];
    workerTabs_(ss).forEach(function (sh) {
      const t = readTab_(sh);
      t.vals.forEach(function (r) {
        const o = {};
        t.hdr.forEach(function (h, i) { o[h] = r[i] === true ? 'TRUE' : r[i] === false ? 'FALSE' : String(r[i]); });
        if (o.video_id) rows.push(o);
      });
    });
    return out_({ ok: true, kind: KIND, version: VERSION, rows: rows });
  } catch (err) { return out_({ ok: false, error: String(err) }); }
}

function doPost(e) {
  try {
    const b = JSON.parse(e.postData.contents);
    if (b.token !== TOKEN) return out_({ ok: false, error: '팀 비밀번호가 달라요' });
    const lock = LockService.getScriptLock();
    lock.waitLock(25000);
    try {
      const ss = SpreadsheetApp.getActive();
      const ids = {};
      (b.video_ids || []).forEach(function (id) { ids[String(id)] = true; });
      const byTab = {};
      (b.rows || []).forEach(function (r) { const t = r.tab || '미지정'; (byTab[t] = byTab[t] || []).push(r.values); });
      Object.keys(byTab).forEach(function (t) { tab_(ss, t); });
      const cols = HEADER.slice();   // 툴이 새 열을 보내면 자동으로 열 추가
      (b.rows || []).forEach(function (r) { Object.keys(r.values || {}).forEach(function (k) { if (cols.indexOf(k) < 0) cols.push(k); }); });
      workerTabs_(ss).forEach(function (sh) { ensureHeader_(sh, cols); });
      let written = 0, removed = 0;
      workerTabs_(ss).forEach(function (sh) {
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
      rebuildAll_(ss);
      SpreadsheetApp.flush();
      return out_({ ok: true, kind: KIND, version: VERSION, written: written, removed: removed });
    } finally { lock.releaseLock(); }
  } catch (err) { return out_({ ok: false, error: String(err) }); }
}

function tab_(ss, name) {
  let sh = ss.getSheetByName(name);
  if (!sh) sh = ss.insertSheet(name);
  if (sh.getLastRow() === 0) {
    sh.getRange(1, 1, 1, HEADER.length).setValues([HEADER]).setFontWeight('bold');
    sh.setFrozenRows(1);
    TEXT_COLS.forEach(function (c) {
      const i = HEADER.indexOf(c);
      if (i >= 0) sh.getRange(2, i + 1, sh.getMaxRows() - 1, 1).setNumberFormat('@');
    });
  }
  return sh;
}
// '전체' 탭: 작업자 탭을 열 이름 기준으로 모아서 값으로 다시 씀
function rebuildAll_(ss) {
  const all = ss.getSheetByName(ALL_TAB) || ss.insertSheet(ALL_TAB, 0);
  const tabs = workerTabs_(ss).map(readTab_);
  const H = HEADER.slice();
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
function workerTabs_(ss) {
  return ss.getSheets().filter(function (sh) {
    return sh.getName() !== ALL_TAB && sh.getLastRow() >= 1 && sh.getRange(1, 1).getValue() === 'row_id';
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
