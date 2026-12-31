@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe ( echo Lancez dabord 1_INSTALLER.bat & pause & exit /b 1 )
echo ============================================
echo   RocheNet - entrainement des modeles
echo ============================================
echo  1 = complet (de 30 minutes a plusieurs heures sans carte graphique)
echo  2 = rapide  (environ 15 minutes, modeles peu precis, pour verifier)
echo  3 = roches seulement (apres avoir ajoute des types ou des photos de roches)
set /p CHOIX=Votre choix (1, 2 ou 3) : 
if "%CHOIX%"=="2" ( .venv\Scripts\python.exe entrainer_modeles.py --rapide & goto fin )
if "%CHOIX%"=="3" ( .venv\Scripts\python.exe entrainer_modeles.py --seulement roches & goto fin )
.venv\Scripts\python.exe entrainer_modeles.py
:fin
echo.
echo Etape suivante : double-cliquez sur 3_LANCER_ROCHENET.bat
pause
