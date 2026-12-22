@echo off
rem  Usage : zik2.cmd "mon_morceau.mp3" [options]
rem  Exemple: zik2.cmd "creep.mp3" --title "Creep" --bpm 92 --formats txt,svg,pdf
cd /d "%~dp0"
"C:\pitchshift_gui\demucs_portable\python.exe" -m zik2grille %*
echo.
pause
