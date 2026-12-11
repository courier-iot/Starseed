@echo off
rem Usage: scripts\train_windows.bat [preset] [extra train args]
rem Prepares TinyStories once, then trains. Safe to close and re-run: it resumes.
cd /d "%~dp0.."
call .venv\Scripts\activate.bat

set PRESET=%1
if "%PRESET%"=="" set PRESET=ember

if not exist data\tinystories\meta.json (
  python -m starseed prepare --out data/tinystories || goto :error
)
python -m starseed train --data data/tinystories --preset %PRESET% %2 %3 %4 %5 %6 %7 %8 %9 || goto :error
pause
exit /b 0

:error
echo Training stopped with an error.
pause
exit /b 1
