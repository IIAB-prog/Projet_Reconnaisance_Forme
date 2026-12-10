@echo off
rem Etape 1 : verifie l'environnement Python (Anaconda) et telecharge le logo de l'universite
cd /d "%~dp0"
if not exist logs mkdir logs
echo Debut %date% %time% > logs\env.log
call :activer
where python >> logs\env.log 2>&1
python verifier_env.py logo >> logs\env.log 2>&1
nvidia-smi >> logs\env.log 2>&1
echo FIN >> logs\env.log
exit /b

:activer
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\Anaconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\Continuum\anaconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\Anaconda3" "C:\anaconda3" "D:\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\miniconda3") do (
  if exist "%%~P\Scripts\activate.bat" (
    echo CONDA=%%~P >> logs\env.log
    call "%%~P\Scripts\activate.bat" "%%~P"
    goto :eof
  )
)
echo Anaconda introuvable dans les emplacements habituels >> logs\env.log
goto :eof
