@echo off
chcp 65001 >nul
title 돌잡이 검수툴 서버 (이 창을 닫으면 검수툴의 드라이브 영상이 안 열려요)
cd /d "%~dp0"
start "" http://localhost:8772/doljabi_seq_labeler.html
"C:\Users\SSAFY\miniforge3\envs\computer_vision\python.exe" -X utf8 scripts\seq_labeler_server.py --port 8772
pause
