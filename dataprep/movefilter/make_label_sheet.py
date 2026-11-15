"""Build the contact labeling sheet from moves_kept.csv.

One row per stable stance (scene). Labelers fill 왼손/오른손/왼발/오른발 with 홀드/벽/허공.
Limbs that did not move keep the previous scene's value and are pre-filled with "=".
A chain restarts (all four limbs to fill) at the first move of a segment and after any gap.

usage: python make_label_sheet.py <moves_kept.csv> <out_dir>
"""
import csv
import os
import sys
import zipfile
from collections import defaultdict
from xml.sax.saxutils import escape

WORKERS = ["주하", "재영", "지원", "유진", "효정"]
LIMBS = [("왼손", "왼손"), ("오른손", "오른손"), ("왼발", "왼발"), ("오른발", "오른발")]
VALUES = "홀드,벽,허공"
COLS = ["scene_id", "담당", "file_name", "clip_name", "drive_id", "stance_no", "frame", "영상 시간", "클립 안 시간",
        "직전에 움직인 손발", "왼손", "오른손", "왼발", "오른발", "메모"]


def mmss(sec):
    return f"{int(sec // 60)}:{sec % 60:05.2f}"


def build_scenes(rows):
    by_seg = defaultdict(list)
    for r in rows:
        by_seg[r["seg_id"]].append(r)
    scenes = []
    for seg_id, moves in by_seg.items():
        moves.sort(key=lambda r: int(r["move_no"]))
        seg_start = int(moves[0]["seg_start"])  # clip_name starts at the human segment start
        prev_to, prev_no = None, None
        for m in moves:
            fps = float(m["fps"])
            gap = prev_to is None or int(m["from_frame"]) != prev_to or int(m["move_no"]) != prev_no + 1
            if gap:  # chain (re)starts: label all four limbs at the stance before this move
                f = int(m["from_frame"])
                scenes.append(dict(m, stance_no=0 if prev_to is None else "재시작", frame=f, moved_into="(시작 자세)",
                                   fill=[True] * 4, t=f / fps, tc=(f - seg_start) / fps))
            f = int(m["to_frame"])
            scenes.append(dict(m, stance_no=int(m["move_no"]), frame=f, moved_into=m["moved"],
                               fill=[name in m["moved"] for _, name in LIMBS], t=f / fps, tc=(f - seg_start) / fps))
            prev_to, prev_no = f, int(m["move_no"])
    return scenes


def assign(scenes):
    """Whole videos to workers, balancing the number of cells to fill."""
    load = defaultdict(int)
    for s in scenes:
        load[s["video_id"]] += sum(s["fill"])
    owner, tot = {}, {w: 0 for w in WORKERS}
    for v in sorted(load, key=load.get, reverse=True):
        w = min(tot, key=tot.get)
        owner[v] = w
        tot[w] += load[v]
    return owner, tot


def col_letter(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def sheet_xml(rows, validate=True):
    out = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
           '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
           '<sheetData>']
    for ri, row in enumerate(rows, 1):
        cells = []
        for ci, v in enumerate(row):
            if v == "" or v is None:
                continue
            ref = f"{col_letter(ci)}{ri}"
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                cells.append(f'<c r="{ref}"><v>{v}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{escape(str(v))}</t></is></c>')
        out.append(f'<row r="{ri}">{"".join(cells)}</row>')
    out.append("</sheetData>")
    if validate and len(rows) > 1:
        a, b = col_letter(COLS.index("왼손")), col_letter(COLS.index("오른발"))
        out.append(f'<dataValidations count="1"><dataValidation type="list" allowBlank="1" showErrorMessage="1" '
                   f'sqref="{a}2:{b}{len(rows)}"><formula1>"{VALUES},="</formula1></dataValidation></dataValidations>')
    out.append("</worksheet>")
    return "".join(out)


def write_xlsx(path, sheets):
    """Minimal xlsx writer (stdlib only): sheets = [(name, rows, validate)]."""
    ct = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="xml" ContentType="application/xml"/>'
          '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>']
    wb = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>']
    rels = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">']
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for i, (name, rows, validate) in enumerate(sheets, 1):
            z.writestr(f"xl/worksheets/sheet{i}.xml", sheet_xml(rows, validate))
            ct.append(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
            wb.append(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>')
            rels.append(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>')
        z.writestr("[Content_Types].xml", "".join(ct) + "</Types>")
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml", "".join(wb) + "</sheets></workbook>")
        z.writestr("xl/_rels/workbook.xml.rels", "".join(rels) + "</Relationships>")


GUIDE = [
    ["손발 접촉 라벨링 안내"],
    [""],
    ["1. 자기 이름 탭만 채운다. 영상은 drive_id(구글 드라이브) 또는 clip_name 파일로 연다."],
    ["2. '영상 시간'(원본 기준) 또는 '클립 안 시간'(잘린 클립 기준) 근처에서 몸이 멈춘 순간을 본다."],
    ["3. 손발 칸 중 비어 있는 칸만 채운다: 홀드 / 벽 / 허공. 드롭다운에서 고른다."],
    ["   - 홀드: 손발이 홀드 위에 있다 (볼륨 포함)"],
    ["   - 벽: 홀드가 아닌 벽면을 짚거나 딛고 있다"],
    ["   - 허공: 아무 데도 닿지 않았다 (플래깅, 매달린 발)"],
    ["4. '=' 칸은 이전 장면과 같다는 뜻이다. 다르게 보이면 고쳐도 된다."],
    ["5. 애매하면 비워 두고 메모에 이유를 적는다. 빈칸 장면은 학습에서 뺀다."],
    ["6. stance_no 0 또는 '재시작'은 시작 자세다. 손발 4개를 모두 채운다."],
]


def main():
    rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")))
    out_dir = sys.argv[2]
    scenes = build_scenes(rows)
    owner, tot = assign(scenes)
    scenes.sort(key=lambda s: (WORKERS.index(owner[s["video_id"]]), s["video_id"], s["seg_id"], s["frame"]))

    table = []
    for i, s in enumerate(scenes, 1):
        limbs = ["" if need else "=" for need in s["fill"]]
        table.append([f"s{i:05d}", owner[s["video_id"]], s["file_name"], s["clip_name"], s["drive_id"], s["stance_no"],
                      s["frame"], mmss(s["t"]), mmss(s["tc"]), s["moved_into"], *limbs, ""])

    with open(os.path.join(out_dir, "label_contacts.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        w.writerows(table)
    sheets = [("안내", GUIDE, False)]
    sheets += [(wk, [COLS] + [r for r in table if r[1] == wk], True) for wk in WORKERS]
    write_xlsx(os.path.join(out_dir, "label_contacts.xlsx"), sheets)

    cells = sum(sum(s["fill"]) for s in scenes)
    starts = sum(1 for s in scenes if s["moved_into"] == "(시작 자세)")
    print(f"scenes {len(scenes)}, chain starts {starts}, cells to fill {cells}")
    print("per worker cells:", tot, "videos:", {w: sum(1 for v in owner.values() if v == w) for w in WORKERS})

    # self-check: every cell is either to-fill or '=', starts fill all four, moved limbs are to-fill
    assert all(all(s["fill"]) for s in scenes if s["moved_into"] == "(시작 자세)")
    assert all(any(s["fill"]) for s in scenes if s["moved_into"] != "(시작 자세)")
    assert cells == sum(tot.values())


if __name__ == "__main__":
    main()
