@echo off
setlocal
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
python -m finetune_fit --ui %*
if errorlevel 1 pause
