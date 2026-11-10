# 지원_ai실험 — 홀드 검출·클래스·당김 방향 (10/26~30)

실험 계획: 프로젝트 문서 `claude/실험계획_홀드_방향_검출_1025.md`

## 폴더
```
labels/   schema.json(클래스·방향 정의, 효정 schema.py 와 동일 이름), cvat_labels_v2.json(CVAT 라벨 import, 4방향), guide_direction_v2.md(방향 가이드, 현행), guide_holdtype_v3.md(유형 가이드, 현행: 규칙 volume·pinch 먼저, 나머지 사람). v1 파일은 기록용
scripts/  prelabel.py(공개 YOLO+SAM 초벌 → COCO), check_dataset.py(EXIF·요약), split_eval.py(벽 단위 분할), agreement.py(파일럿 일치도)
          cvat_to_coco.py(CVAT XML → COCO, 방향 4방향 변환), auto_direction.py(외곽선 축 → 가장 강한 방향 auto_dir8, 라벨 아님)
          lip_shading_check.py(입술 위/아래 밝기 규칙 검증 — PanClimb 결과 AUC≈0.7, 규칙으로는 부족)
          rule_preclass.py(규칙 제안: 상대 크기<=0.3 -> chip(코딱지), 나머지 rest. pinch·volume 규칙은 10/26 제거, volume 은 Mask R-CNN auto_volume.
            13장: chip 184. 사람 확인 267개 기준 미리 채움 volume 정밀도 0.40·재현율 0.78, chip 0.57·0.81)
          holdcls_finetune.py(유형 7클래스 v3 미세조정 + 평가 벽 채점). 10/26 G05(134개, 3시드 평균):
            전부 sloper acc 0.36·F1 0.08 / 새 규칙(volume·chip)+sloper acc 0.40·F1 0.22 / PanClimb만 0.39·0.39 / 053만 0.48·0.41 /
            PanClimb+053 0.49·0.46(kappa 0.37) → weights/holdcls_types_v3_both.pt (시드 0). 가장 큰 오류: sloper→jug, pinch→jug
            + G01 추가(053+G01 248개, data/labels/train_types_v3.json): 우리만 0.46·0.40 / PanClimb+우리 0.47·0.45(kappa 0.34)
            → weights/holdcls_types_v3_053G01.pt. 053 만일 때와 차이가 시드 흔들림(±0.02~0.05) 안. pinch 는 36번 중 1번만 맞힘
            G05 jug/sloper 재확인(10/26, guide v3 2-1 기준, 78개 중 60개 확인): 18개 바뀜(jug->홀드 아님 7, sloper<->jug 6, 기타 5).
            정리된 G05(126개)에서 053G01 모델(시드 0) acc 0.50·F1 0.49, 053 모델 0.47·0.43, 전부 sloper 0.33
            + Kaggle Spaziani 섞기(10/26~27, 3시드, G05 126 / 합의 96, out/holdcls_spz_1026.log 는 다른 실행과 겹쳐 써져 일부만 남음):
              both(PanClimb+053G01) acc 0.476±0.017·F1 0.458·합의 0.573 / +Spaziani 실사진 14,734 crop 0.471±0.019·0.457·0.549 /
              +실사진+합성 15,000 0.450±0.004·0.438·0.517 → 도움 안 됨, 합성은 오히려 나쁨(sloper 재현율 0.36->0.29).
              실사진은 crimp·jug 위주(pocket 199, chip 없음)라 jug·crimp 재현율만 조금 오르고 pocket 은 내림. pinch 는 그대로 0.03~0.08
              → weights/holdcls_types_v3_spz.pt(both+spz 시드 0)는 쓰지 말 것
          holdcls_semi.py(준지도: Kaggle 원본 2,273장 hold 149,425개를 053G01 모델이 예측, 확신>=0.9 를 유형별 1,500개씩 10,500개 의사 라벨. 10/26, 3시드):
            base(PanClimb+053+G01) G05 acc 0.476·F1 0.458·합의96 0.573 / +의사 라벨 0.468·0.464·0.562 → 효과 없음(시드 흔들림 안)
          holdcls_depth.py(깊이 실험, Depth Anything V2 Small 로 홀드 crop 별 상대 깊이 → RGB+깊이 4채널. 10/26, PanClimb+053+G01, 3시드):
            RGB 만 G05 acc 0.474·F1 0.451·합의96 0.562 / RGB+깊이 0.495·0.466·0.594. 시드 3개 모두 깊이 쪽이 +0.02~0.06 → 작지만 일관된 향상.
            등고선 그림 out/depth_contours.jpg (튀어나온 덩어리는 보이나 입술·파인 깊이 같은 세부는 128px crop 에서 잘 안 보임)
          hold_labeler.py + hold_labeler.html(사진 올리기 -> Mask R-CNN 외곽선 -> 바로 유형 라벨링 웹 페이지, http://127.0.0.1:8766. 10/26):
            AI 제안 = Mask R-CNN volume -> 규칙 chip -> 053G01 분류기. 빠진 홀드는 클릭하면 MobileSAM 외곽선. 자동 저장 data/labels/web_labeler/<사진>.json
            (COCO, category 1 + hold_type, 사람이 고른 것만 type_confirmed true, 홀드 아님은 빠짐), 사진 data/raw/web_uploads/
          public_merge.py(10/27): 공개 3종을 우리 형식 하나로 → data/public/merged/(merged.json + images/, 298장·홀드 20,606).
            tomasslama 19장(유형 없음, volume 만 제안) / PanClimb 원본 119장(증강 사본 뺌, tape 뺌, jib->chip, ledge·undercling·sidepull·downhold 는 제안 없음) /
            Spaziani 실사진 160장(박스 -> 네모 외곽선). 원본 라벨은 제안(type_confirmed false)일 뿐, /review 위 "공개 데이터" 목록에서 우리 기준으로 확정.
            검토본 data/labels/public_review/, 합치기 --collect → data/labels/public_reviewed.json
          전문가 검증(10/26, out/expert_quiz/hold_type_expert_quiz.html, 200문제 = G05 151 + 053/G01 희귀유형 49):
            답 data/pilot/expert/ (A 200개, B 62개, C 42개, 이름 없음) → hold attributes.expert 에 붙임.
            G05 일치율: 나 vs A 0.77(kappa 0.72), 사람끼리 0.58~0.81 / 모델 vs 사람 0.50~0.58. 나와 A 가 같은 96개에서 모델 0.60.
            jug/sloper 끼리는 나 vs A 0.89 일치. 어긋남은 코딱지·crimp·pinch 쪽(chip->sloper, crimp->pinch 등)
          holdvol_maskrcnn.py(hold·volume Mask R-CNN, Kaggle 19장 + 053, COCO 사전학습. 10/26 24 epoch → weights/holdvol_maskrcnn.pt, out/holdvol/).
            G05 확인 hold 중 사람 volume 9개: 모델 정밀도 0.45·재현율 0.56 / 규칙 0.38·0.56(규칙은 G05 보고 기준값을 골라 유리).
            hold 목록에 없던 큰 삼각·사다리꼴 볼륨도 잡음(숫자로는 못 잼, 그림으로 확인).
            apply --out-coco data/labels/rule_preclass.json: hold 179개에 auto_volume, 목록에 없던 볼륨 69개를 category 2(source=maskrcnn)로 추가
          holdcls_train.py / holdcls_apply.py(PanClimb 12클래스 홀드 crop 분류기, ResNet50). 10/25 결과: PanClimb 평가 acc 0.59·macro-F1 0.54,
            우리 053 사람 U 9개 중 undercling 예측 0개 → 우리 벽에는 아직 못 씀. auto_holdcls.json 은 실험 기록용data/labels/           사람 라벨(COCO, v2) + auto_direction.json(자동 속성 포함)
data/raw/empty_walls   10/20 빈 벽 15장 (정재영 PC 에서 받기, 파일명에 G01~G15 포함)
data/raw/climb_frames  가림 적은 등반 프레임 20~30장 (연속 프레임 제외, 파일명에 G번호)
data/public/           Roboflow holds&volumes v12, panclimb(받음: v7, 784x1024 늘림, train 은 원본 110장 x 밝기 증강 3)
                       kaggle_hold_seg(받음 10/26, tomasslama Indoor Climbing Gym Hold And Route Segmentation, CC BY-SA 4.0):
                         사람 라벨 19장(bh 15·bh-phone 2·sm 2)만 풀어 둠 → coco_holds_volumes.json (hold 1597, volume 91, 우리와 같은 category 1/2).
                         bh-phone 2장은 EXIF 회전 + 절반 해상도에서 라벨돼 있어 scripts/via_to_coco.py 가 세우고 x2 함.
                         model/ 에 원저자 Detectron2 Mask R-CNN(hold·volume, 평가 segm AP volume 58.6 / 다른 체육관 sm 16.8). 원본 zip 은 프로젝트 폴더 archive.zip(12GB)
                       kaggle_spaziani(받음 10/26, diegospaziani Indoor Climbing Gym Hold Classification, CC BY-SA 4.0): YOLO 박스 6클래스
                         id 0~5 = crimp/jug/pinch/pocket/sloper/volume. Final_Dataset = 실사진 160장(파일명 날짜) + 합성(image_*, 색 배경에 홀드 합성, Roboflow 증강 사본 다수)
data/prelabel/         초벌 COCO json → CVAT import
data/eval/             평가 벽 분할 결과
weights/               yolov8n-freeclimbs.onnx, mobile_sam.pt
out/                   학습·평가 결과
```

## 1단계 체크리스트 (10/26)
- [ ] `pip install -r requirements.txt`
- [ ] weights/ 에 공개 YOLO onnx 받기 — https://huggingface.co/jwlarocque/yolov8n-freeclimbs-detect-2 (Windows 브라우저에서 직접. 이 VM 에서는 HF 차단)
- [ ] weights/ 에 MobileSAM 받기 — https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt , `pip install git+https://github.com/ChaoningZhang/MobileSAM.git torch`
- [ ] data/public/ 에 Roboflow v12 (CC BY, COCO 형식) — https://universe.roboflow.com/blackcreed-xpgxh/climbing-holds-and-volumes (계정·API 키 필요, 브라우저에서)
- [ ] data/public/ 에 panclimb (퍼블릭 도메인, 12유형) — Roboflow 검색 "panclimb"
- [ ] `python scripts/check_dataset.py --images data/public/roboflow_v12/train --coco .../_annotations.coco.json` → EXIF 회전 이미지 목록 확인 (climbML 보고 오류)
- [ ] data/raw/empty_walls 에 빈 벽 15장 (정재영 `Pictures\클라이밍\analysis` 의 문제별 빈 벽 이미지. 가능하면 720px 가 아닌 원본 해상도)
- [ ] `python scripts/prelabel.py --images data/raw/empty_walls --onnx weights/yolov8n-freeclimbs.onnx --sam weights/mobile_sam.pt --out data/prelabel/empty_walls.json`
- [ ] CVAT: 프로젝트 생성 → Labels 에서 `labels/cvat_labels.json` raw import → Task 생성(빈 벽 이미지) → Upload annotations (COCO 1.0, `data/prelabel/empty_walls.json`)
- [ ] 평가 벽 3개 결정 → `labels/schema.json` eval_walls 에 기록 → `python scripts/split_eval.py ...`

## 2단계 (10/26 오후) 파일럿
- 두 사람이 같은 빈 벽 2장을 CVAT 에서 독립 라벨링(서로 안 보기). 시간 기록.
- 각자 COCO export → `python scripts/agreement.py --a A.json --b B.json`
- Jaccard<0.70 → 4방향 축소 / kappa<0.6 → 클래스 기준표 재작성 → guide v2

## 환경 메모
- 학습(5·6단계)은 GPU 필요: SSAFY GPU 또는 Colab T4. 이 폴더의 Claude VM 은 CPU 2코어·4GB 라 초벌·점검·일치도 계산만.
- 모델 후보: RT-DETR(HF transformers, Apache-2.0) / Faster R-CNN(torchvision, BSD). Ultralytics 는 AGPL 이라 기준선 전용.
