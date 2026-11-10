# 외부 클라이밍 3D/데이터 수집 결과 (2026-11-02)

미리보기 이미지: `_확인결과/`

## 받은 것

| 폴더 | 내용 | 확인 결과 | 라이선스 |
|---|---|---|---|
| `MakiAi_wall/` | 실제 암장 벽 1면 스캔 `model.fbx` + 4K diffuse/normal 텍스처 | 삼각형 100만 개, 단위 m, 폭 2.8 × 높이 3.7 × 깊이 0.8 m, 홀드 약 150개가 붙은 수직벽. 포토그래메트리라서 벽과 홀드가 한 메쉬로 붙어 있음 | README에 명시 없음 |
| `setrsoft_climbing-holds/` | 개별 홀드 스캔 30개 (`hold.glb`, `hold.blend`, 텍스처, 360° 미리보기, `metadata.json`) | GLB는 모두 열림. 정점 2~14k, watertight 아님(뒷면 열림). 크기 0.15~1.0 m로 일부는 홀드치고 너무 커서 **스케일 신뢰 불가**. 제조사 식별 13개, 나머지 unknown. 데이터셋 스스로 "구축 중인 raw scan"이라고 밝힘 | CC-BY-SA 4.0 |
| `remeshy_hold_set/` | AI가 생성한 "홀드 세트" STL 1개 | 1.17 × 1.17 × 0.14 (단위 불명), 한 덩어리 원판 장식물. 실제 홀드가 아니라서 **시뮬용으로는 쓸모없음** | 사이트 무료 |
| `boardlib_kilter_tension/` | Kilter, Tension 보드 공식 앱 DB (sqlite) | Kilter: 문제 34.4만 개, 각도별 난이도/완등수, 홀 3,294개 (x, y 인치), 레이아웃 8종. Tension: 문제 15.2만 개, 홀 1,177개. 문제는 `frames` 문자열(`p<placement>r<role>`)로 저장되고 좌표로 복원되는 것까지 확인함 (`_확인결과/kilter_layout_top_climb.jpg`) | 앱 DB, 재배포 금지로 보는 게 안전 |

## 못 받은 것

| 대상 | 이유 |
|---|---|
| CIMI4D (CVPR'23) | 이메일 신청제. **벽 포인트클라우드와 메쉬(.ply/.pcd) 포함**, 홀드 형상은 제조사 반대로 비공개(추출 코드만 제공). 비상업 연구 전용 |
| AscendMotion / ClimbingCap (CVPR'25) | 이메일 신청제. **정합된 벽 씬 메쉬와 초고정밀 포인트클라우드**, IMU bvh, SMPL 동작 포함. 비상업 전용 |
| CGTrader Full Send Set, Climbing Wall | 유료 |
| Thingiverse 홀드 1개 | 미러 사이트가 Cloudflare 봇 차단으로 막힘. 단일 홀드라 가치 낮음 |
| MoonBoard PointGrade (Columbia) | 논문 페이지와 arXiv 어디에도 메쉬나 코드 공개 링크 없음 |

## 신청 메일 초안 (CIMI4D + AscendMotion 공통, 수신: yanmnn@stu.xmu.edu.cn)

```
Subject: Dataset request – CIMI4D and AscendMotion

Dear Dr. Yan,

I would like to request access to the CIMI4D and AscendMotion datasets.

- Title / Name: <직함 / 이름>
- Organization: <소속, 예: Samsung SW Academy For Youth (SSAFY)>
- Country: Republic of Korea
- Purpose: Non-commercial academic project on next-move / pose recommendation
  for indoor bouldering. We plan to use the registered wall scenes and climber
  motions to study hold-reachability and body-pose transitions.

I have read and accept the dataset license (non-commercial research only).

Best regards,
<이름>
```
