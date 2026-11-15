@echo off
chcp 65001 >nul
title 돌잡이 동작 자동추출
cd /d "%~dp0"
echo 영상 폴더를 고르면 포즈 추정으로 동작 장면을 자동으로 찾아서 팀 시트(자동 탭)에 올려요.
echo 폴더를 이 파일 위로 끌어다 놓아도 돼요. 영상 1개에 약 1분.
echo.
"C:\Users\SSAFY\miniforge3\envs\computer_vision\python.exe" -X utf8 -W ignore scripts\seq_autolabel.py %* --upload
echo.
pause
