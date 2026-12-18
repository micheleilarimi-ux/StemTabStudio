@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONSTARTUP="
set "VIRTUAL_ENV="

if not exist "core\launcher.py" (
    echo ERRORE: cartella "core" non trovata! Estrai PRIMA tutto lo ZIP in C:\StemTabStudio.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\pythonw.exe" goto :do_install
if not exist ".venv\.setup_v3_ok" goto :do_install
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0core\launcher.py"
exit /b 0

:do_install
echo ====================================================================
echo   STEM ^& TAB STUDIO v3.2 PRO - INSTALLAZIONE MODULARE
echo ====================================================================
echo.

set "PY_EXE="
set "PY_ARG="
call :find_python
if not "!PY_EXE!"=="" goto :python_ok

echo [1/6] Installazione Python 3.11 tramite winget...
winget install -e --id Python.Python.3.11 --accept-package-agreements --accept-source-agreements
call :find_python
if not "!PY_EXE!"=="" goto :python_ok
echo Riavvia Avvia_StemTabStudio.bat per completare l'installazione.
pause
exit /b 0

:python_ok
echo [1/6] Python 3.11 rilevato: !PY_EXE! !PY_ARG!

set "FF_FOUND=0"
where ffmpeg >nul 2>&1
if !errorlevel! equ 0 set "FF_FOUND=1"
if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links\ffmpeg.exe" set "FF_FOUND=1"
if exist "C:\ffmpeg\bin\ffmpeg.exe" set "FF_FOUND=1"
if "!FF_FOUND!"=="1" goto :ffmpeg_ok
for /d %%D in ("%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*") do (
    if exist "%%D" set "FF_FOUND=1"
)
if "!FF_FOUND!"=="1" goto :ffmpeg_ok
echo [2/6] Installazione FFmpeg tramite winget...
winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
goto :ffmpeg_done

:ffmpeg_ok
echo [2/6] FFmpeg gia' presente.

:ffmpeg_done

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m pip --version >nul 2>&1
    if !errorlevel! equ 0 goto :venv_ok
    rmdir /s /q ".venv" >nul 2>&1
)

echo [3/6] Creazione ambiente virtuale isolato .venv...
"!PY_EXE!" !PY_ARG! -m venv --copies .venv
if !errorlevel! equ 0 goto :venv_done

if exist ".venv" rmdir /s /q ".venv" >nul 2>&1
"!PY_EXE!" !PY_ARG! -m venv --copies --without-pip .venv
if !errorlevel! neq 0 goto :err_venv
powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile '.venv\get-pip.py'"
if !errorlevel! neq 0 goto :err_venv
".venv\Scripts\python.exe" ".venv\get-pip.py"
if !errorlevel! neq 0 goto :err_venv
del /q ".venv\get-pip.py" >nul 2>&1
goto :venv_done

:venv_ok
echo [3/6] Ambiente virtuale .venv gia' pronto.

:venv_done

set "TORCH_INDEX=https://download.pytorch.org/whl/cu124"
set "TORCH_PKGS=torch==2.5.1 torchaudio==2.5.1"
nvidia-smi --query-gpu=name --format=csv,noheader 2>nul | findstr /I "RTX 50" >nul
if !errorlevel! equ 0 (
    set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
    set "TORCH_PKGS=torch torchaudio"
)

".venv\Scripts\python.exe" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
if !errorlevel! equ 0 (
    echo [4/6] PyTorch CUDA gia' installato - salto il download.
    goto :torch_done
)

echo [4/6] Installazione PyTorch CUDA...
".venv\Scripts\python.exe" -m pip install --upgrade pip wheel setuptools
".venv\Scripts\python.exe" -m pip install !TORCH_PKGS! --index-url !TORCH_INDEX!
if !errorlevel! neq 0 goto :err_torch

:torch_done

echo [5/6] Installazione motori AI (modulare)...
".venv\Scripts\python.exe" -m pip install soundfile librosa pretty_midi fastapi uvicorn python-multipart qrcode "yt-dlp[default]" pystray pillow tqdm einops soxr rotary-embedding-torch resampy mir-eval --extra-index-url !TORCH_INDEX!
if !errorlevel! neq 0 goto :err_deps

".venv\Scripts\python.exe" -m pip install "audio-separator[gpu]" --extra-index-url !TORCH_INDEX!
if !errorlevel! neq 0 (
    ".venv\Scripts\python.exe" -m pip install audio-separator onnxruntime-gpu --extra-index-url !TORCH_INDEX!
)
".venv\Scripts\python.exe" -m pip install demucs --extra-index-url !TORCH_INDEX!
".venv\Scripts\python.exe" -m pip install muscriptor --extra-index-url !TORCH_INDEX!
".venv\Scripts\python.exe" -m pip install --no-deps https://github.com/CPJKU/beat_this/archive/refs/heads/main.zip
".venv\Scripts\python.exe" -m pip install --no-deps basic-pitch==0.4.0

".venv\Scripts\python.exe" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
if !errorlevel! neq 0 (
    ".venv\Scripts\python.exe" -m pip install --force-reinstall --no-deps !TORCH_PKGS! --index-url !TORCH_INDEX!
)
".venv\Scripts\python.exe" -m pip install "numpy==1.26.4" --force-reinstall --no-deps

echo [6/6] Verifica GPU CUDA e creazione icona Desktop...
".venv\Scripts\python.exe" -c "import torch; print('CUDA Attivo :', torch.cuda.is_available()); print('Scheda Video:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
".venv\Scripts\python.exe" -c "import sys; sys.path.insert(0, 'core'); import launcher; launcher.ensure_ico_file()"

powershell -NoProfile -Command "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\Stem & Tab Studio.lnk'); $s.TargetPath = '%~dp0.venv\Scripts\pythonw.exe'; $s.Arguments = '\"%~dp0core\launcher.py\"'; $s.WorkingDirectory = '%~dp0'; if (Test-Path '%~dp0core\app_icon.ico') { $s.IconLocation = '%~dp0core\app_icon.ico' }; $s.Save()"

echo ok > ".venv\.setup_v3_ok"
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0core\launcher.py"
exit /b 0

:find_python
if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" -c "import venv" >nul 2>&1
    if !errorlevel! equ 0 (
        set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
        set "PY_ARG="
        exit /b 0
    )
)
if exist "C:\Program Files\Python311\python.exe" (
    "C:\Program Files\Python311\python.exe" -c "import venv" >nul 2>&1
    if !errorlevel! equ 0 (
        set "PY_EXE=C:\Program Files\Python311\python.exe"
        set "PY_ARG="
        exit /b 0
    )
)
py -3.11 -c "import venv" >nul 2>&1
if !errorlevel! equ 0 (
    set "PY_EXE=py"
    set "PY_ARG=-3.11"
    exit /b 0
)
exit /b 0

:err_venv
echo ERRORE creazione .venv.
pause
exit /b 1

:err_torch
echo ERRORE installazione PyTorch CUDA.
pause
exit /b 1

:err_deps
echo ERRORE installazione dipendenze base.
pause
exit /b 1
