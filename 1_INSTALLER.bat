@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo   RocheNet - installation (une seule fois)
echo ============================================
set PY=
for %%v in (3.12 3.11 3.13) do (
  if not defined PY ( py -%%v -c "import sys" >nul 2>&1 && set PY=%%v )
)
if not defined PY (
  echo.
  echo Python 3.11, 3.12 ou 3.13 est introuvable.
  echo Installez Python 3.12 depuis python.org en cochant "Add python.exe to PATH",
  echo puis relancez ce fichier.
  pause
  exit /b 1
)
echo Python %PY% trouve.
if not exist .venv\Scripts\python.exe (
  echo Creation de lenvironnement .venv ...
  py -%PY% -m venv .venv
)
echo Installation des modules (plusieurs minutes, TensorFlow est volumineux) ...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Linstallation a echoue : envoyez une capture de cette fenetre.
  pause
  exit /b 1
)
echo.
echo Installation terminee.
echo Etape suivante : double-cliquez sur 2_ENTRAINER_MODELES.bat
pause
