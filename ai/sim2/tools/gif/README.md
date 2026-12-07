# 결과보기 화면에서 GIF·손 클로즈업 만들기

`gifsrv.py <보기 폴더> <이 폴더> <저장 폴더> <포트>`로 보기 폴더를 띄우고(GIF를 POST로 저장), 그 페이지에서
`const g = await import("/gifcap.js"); await g.makeOne("<항목 id>", "<파일이름.gif>", "<한 줄 설명>")` 을 실행한다.
`g.ITEMS`에 `[id, 파일이름, 설명]`을 넣으면 `g.still(id, 프레임, "이름.png")`로 한 장면 PNG.
맥 Downloads 폴더는 서버 프로세스가 못 읽는 경우가 있어 보기 폴더를 임시 폴더로 복사해 띄웠다(11/15).
손 클로즈업(돌 반투명 + 턱 선·dir·바깥 법선)은 같은 페이지에서 grips.js(P2.sim.json의 grips)를 읽어 그렸다 — 00_먼저_읽기.md 참고.
