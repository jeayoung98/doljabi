# 시스템 아키텍처

| 파일 | 내용 |
|---|---|
| [system-architecture.html](system-architecture.html) | 구성도 (브라우저로 열기). 확대·라이트/다크·이미지 내보내기 가능 |
| [system-architecture.archify.json](system-architecture.archify.json) | 그림 원본. 고칠 때는 이 파일을 고쳐서 HTML 을 다시 만든다 |

- v1 (10/19, 초안): 메인 서버(SSAFY EC2)와 별도 AI 서버(EC2 `c6g.xlarge`, 교보재)의 구성요소·포트, 앱 요청·로그인·배포·웹훅 흐름을 담았어요.
  - 루트 추천(정답지 선로드 후 폰 안에서 처리)과 다음 자세 추천(BE → AI 서버 분석, 명세 601)이 지나는 길을 나눠 적었어요. 기준은 요구사항 명세서 v0.4, 기능·API 명세서, backend/dev 코드예요.
  - 빨간 점선은 보안 경계를 넘는 길(BE → AI 서버, GitLab 웹훅 → Jenkins), 보라색 점선은 아직 정하지 않은 부분이에요.
  - 미정: 홀드 검출 위치(폰/서버), AI 서버가 S3 영상을 직접 읽는지, 영상 저장소(S3/EC2 디스크), AI 모델 라이브러리. 정해지면 다음 버전으로 고쳐요.
- 10/22: 배포 흐름 문구를 공용 `dev` → `master` 브랜치 구조로 고쳤어요 ("master 에 머지되면 바뀐 파트만 배포", S15P31A203-198).
- 다시 만들기: [archify](https://github.com/tt-a1i/archify) 의 `node bin/archify.mjs finalize architecture system-architecture.archify.json system-architecture.html --quality showcase`
- 노션: 01. 개발 설계 문서 > 시스템 아키텍처 (Jira S15P31A203-30)
