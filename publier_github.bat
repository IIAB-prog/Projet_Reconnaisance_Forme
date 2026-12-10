@echo off
rem ======================================================================
rem  Projet C5 : envoie le projet sur GitHub (https://github.com/IIAB-prog/Projet_Reconnaisance_Forme)
rem  A lancer dans Anaconda Prompt ou par double-clic :  publier_github.bat
rem  Au premier envoi, Git ouvre une fenetre de connexion GitHub : connectez-vous.
rem ======================================================================
cd /d "%~dp0"
where git >nul 2>nul
if errorlevel 1 (
  echo Git est introuvable. Installez-le depuis https://git-scm.com/downloads
  pause
  exit /b 1
)
if not exist .git git init -b main
git config user.name "IIAB-prog"
git config user.email "IIAB-prog@users.noreply.github.com"
git remote get-url origin >nul 2>nul
if errorlevel 1 git remote add origin https://github.com/IIAB-prog/Projet_Reconnaisance_Forme.git
set "MSG=%~1"
if "%MSG%"=="" set "MSG=Projet C5 GTSRB : code, notebooks executes, resultats, application et rapport"
echo.
echo Fichiers envoyes :
git add -A
git status --short
git commit -m "%MSG%"
echo.
echo Envoi vers GitHub...
git push -u origin main
if errorlevel 1 (
  echo.
  echo  ECHEC de l'envoi. Verifiez que le depot IIAB-prog/Projet_Reconnaisance_Forme existe sur GitHub
  echo  et que vous etes connecte. Revenez dans la conversation avec Claude.
) else (
  echo.
  echo  Envoi termine : https://github.com/IIAB-prog/Projet_Reconnaisance_Forme
)
pause
