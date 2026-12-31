@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe ( echo Lancez dabord 1_INSTALLER.bat & pause & exit /b 1 )
echo RocheNet demarre : le navigateur va souvrir sur http://localhost:8501
echo Pour arreter RocheNet, fermez cette fenetre.
.venv\Scripts\python.exe -m streamlit run dashboard_rochenet.py --browser.gatherUsageStats false
pause
