@echo off
rem ======================================================================
rem  Projet C5 - Installe PyTorch GPU (CUDA) puis relance tout le projet.
rem  Dans Anaconda Prompt :  installer_gpu.bat     (sans "python" devant)
rem ======================================================================
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
if not exist logs mkdir logs
call :activer
echo.
echo  ==========================================================
echo   Projet C5 : installation de PyTorch pour le GPU NVIDIA
echo   NE FERMEZ PAS cette fenetre.
echo  ==========================================================
python installer_gpu.py
if errorlevel 1 (
  echo.
  echo  PyTorch GPU non installe. Revenez dans la conversation avec Claude.
  pause
  exit /b 1
)
echo.
echo  PyTorch GPU pret. Lancement du projet sur le GPU...
call lancer_projet.bat %1
exit /b

:activer
if defined CONDA_PREFIX goto :eof
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\Anaconda3" "%LOCALAPPDATA%\anaconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\Anaconda3" "C:\anaconda3" "D:\anaconda3" "%USERPROFILE%\miniconda3") do (
  if exist "%%~P\Scripts\activate.bat" (
    call "%%~P\Scripts\activate.bat" "%%~P"
    goto :eof
  )
)
goto :eof
