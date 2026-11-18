@echo off
chcp 65001 >nul
title 돌잡이 대표동작 검수툴 v2 서버 (이 창을 닫으면 드라이브 영상이 안 열려요)
cd /d "%~dp0"
start "" http://localhost:8772/doljabi_kf_labeler.html
rem 서버가 이미 켜져 있으면(다른 검수툴 창) 아래는 포트 사용 중 오류가 나도 괜찮아요
"C:\Users\SSAFY\miniforge3\envs\computer_vision\python.exe" -X utf8 scripts\seq_labeler_server.py --port 8772
pause
