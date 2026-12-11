@echo off
rem Runs Starseed's model server for StellAI (the ladder's champion, on the CPU, port 8093).
rem StellAI v0.59+ can start this itself (Settings > Starseed > its folder); use this to run it by hand.
cd /d "%~dp0.."
call .venv\Scripts\activate.bat
python -m starseed serve %*
