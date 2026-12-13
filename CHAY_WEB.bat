@echo off
chcp 65001 >nul
title LungScan AI - chay tren may
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set PY=.venv\Scripts\python.exe
if exist "%PY%" goto kiem
echo Lan dau chay: tao moi truong Python va cai numpy + scipy (can Internet, khoang 1-3 phut)...
py -3 -m venv .venv >> cai_dat.log 2>&1
if not exist "%PY%" python -m venv .venv >> cai_dat.log 2>&1
if not exist "%PY%" if exist "%USERPROFILE%\idc-venv\Scripts\python.exe" "%USERPROFILE%\idc-venv\Scripts\python.exe" -m venv .venv >> cai_dat.log 2>&1
if not exist "%PY%" (
  echo KHONG TAO DUOC MOI TRUONG PYTHON. Neu may chua co Python, cai Python 3.10+ tu https://www.python.org roi chay lai. Chi tiet: cai_dat.log
  pause & exit /b 1
)
:kiem
"%PY%" -c "import numpy, scipy" >nul 2>nul && goto chay
echo Dang cai numpy + scipy ...
"%PY%" -m pip install --upgrade pip >> cai_dat.log 2>&1
"%PY%" -m pip install numpy scipy >> cai_dat.log 2>&1
"%PY%" -c "import numpy, scipy" >nul 2>nul || (
  echo Cai numpy/scipy that bai - kiem tra Internet, xem cai_dat.log
  pause & exit /b 1
)
:chay
echo.
echo Dang bat LungScan AI ... trinh duyet se tu mo http://127.0.0.1:8765
echo Giu cua so nay mo trong luc dung web. Dong cua so = tat web.
echo.
"%PY%" may_chu.py
pause
