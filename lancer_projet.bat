@echo off
rem ======================================================================
rem  Projet C5 - GTSRB : verification de l'environnement, entrainement et
rem  evaluation, avec affichage en direct dans cette fenetre.
rem  A lancer par double-clic, ou dans Anaconda Prompt :  lancer_projet.bat
rem  (sans "python" devant). Reprendre au notebook 2 :  lancer_projet.bat 2
rem ======================================================================
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
if not exist logs mkdir logs
echo.
echo  ==========================================================
echo   Projet C5 (GTSRB) : execution en cours
echo   NE FERMEZ PAS cette fenetre et laissez le PC allume.
echo  ==========================================================
echo.
echo Debut %date% %time% > logs\env.log
call :activer
where python >> logs\env.log 2>&1

echo [1/3] Verification de l'environnement Python...
python verifier_env.py logo

python -c "import torch, torchvision" 2>nul
if errorlevel 1 (
  echo TORCH_MANQUANT >> logs\env.log
  echo  PyTorch est absent : revenez dans la conversation avec Claude.
  goto :fin
)

python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>nul
if errorlevel 1 (
  echo.
  echo  ATTENTION : PyTorch ne voit pas le GPU NVIDIA [version CPU installee].
  echo  Pour utiliser la carte graphique : Ctrl+C, puis tapez installer_gpu.bat
  echo  Sinon, l'entrainement continuera sur le CPU dans 15 secondes.
  timeout /t 15
) else (
  echo  GPU NVIDIA detecte : l'entrainement utilisera la carte graphique.
)

echo.
echo [2/3] Installation des paquets manquants (onnx, onnxruntime, onnxscript, gradio)...
python -c "import onnx" 2>nul || pip install onnx
python -c "import onnxruntime" 2>nul || pip install onnxruntime
python -c "import onnxscript" 2>nul || pip install onnxscript
python -c "import nbconvert, ipykernel" 2>nul || pip install nbconvert ipykernel
python -c "import gradio" 2>nul || pip install gradio
echo ENV_OK >> logs\env.log

echo.
echo [3/3] Exploration, entrainement des 6 modeles et evaluation (notebooks 01 a 03)...
echo       Chaque epoque s'affiche ci-dessous ; la derniere ligne montre l'avancement en direct.
python lancer_tout.py %1
pip freeze > logs\pip_freeze.txt 2>&1
python verifier_env.py > logs\env_final.log 2>&1

:fin
echo FIN %date% %time% >> logs\env.log
echo.
echo  Termine. Vous pouvez fermer cette fenetre.
pause
exit /b

:activer
if defined CONDA_PREFIX goto :eof
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\Anaconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\Continuum\anaconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\Anaconda3" "C:\anaconda3" "D:\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\miniconda3") do (
  if exist "%%~P\Scripts\activate.bat" (
    echo CONDA=%%~P >> logs\env.log
    call "%%~P\Scripts\activate.bat" "%%~P"
    goto :eof
  )
)
echo Anaconda introuvable dans les emplacements habituels >> logs\env.log
goto :eof
