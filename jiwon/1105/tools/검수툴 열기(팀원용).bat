@echo off
chcp 65001 >nul
title 돌잡이 검수툴 서버 (이 창을 닫으면 영상이 안 열려요)
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py -3
start "" cmd /c "timeout /t 2 >nul & start http://localhost:8772/doljabi_seq_labeler.html"
%PY% -X utf8 scripts\seq_labeler_server.py --port 8772
echo.
echo 서버가 꺼졌어요. 파이썬이 없으면 https://www.python.org 에서 설치할 때 "Add python.exe to PATH"를 체크하고 다시 실행하세요.
pause
