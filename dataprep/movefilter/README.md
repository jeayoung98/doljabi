# movefilter — 동작 시퀀스 거르기·접촉 라벨링 시트

Jira: S15P31A203-346. 팀 엑셀(자동 동작 분할 `돌잡이 동작 시퀀스.xlsx`, 사람 구간 `돌잡이_영상_라벨링.xlsx`)에서
학습에 쓸 동작만 남기고, 손발 접촉(홀드/벽/허공) 라벨링 시트를 만든다. 표준 라이브러리만 쓴다.
엑셀과 만든 csv·xlsx 는 커밋하지 않는다.

```bash
python xlsx_dump.py <파일.xlsx> [행 수]                                  # 시트 이름·크기·앞 행 보기
python move_filter.py <동작 시퀀스.xlsx> <영상_라벨링.xlsx> out .      # 마지막 인자 = xlsx_dump.py 가 있는 폴더
python make_label_sheet.py out/moves_kept.csv out                        # 라벨링 시트
```

- `move_filter.py`: 사람 `move` 구간 밖, trash·중복 영상, 손에 들고 찍은 영상, 짧음·포즈 놓침 flag 를 뺀다.
  출력 `moves_kept.csv`, 검수 표본 `review_50.csv`, `summary.txt`. 11/04 결과: 2,344개 → 1,132개(영상 91개).
- `make_label_sheet.py`: 안정 자세(장면) 하나가 한 행. 움직이지 않은 손발은 직전 장면 값을 `=` 로 미리 채운다.
  구간의 첫 동작과 끊긴 뒤에는 네 손발을 다 채운다. 출력 `label_contacts.csv`, `label_contacts.xlsx`(담당자별 탭, 드롭다운).
