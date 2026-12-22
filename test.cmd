@echo off
rem  Lance les tests Zik2Grille avec le Python portable. Double-clic possible.
cd /d "%~dp0"
"C:\pitchshift_gui\demucs_portable\python.exe" -m pytest tests/ -q -p no:warnings %*
echo.
pause
