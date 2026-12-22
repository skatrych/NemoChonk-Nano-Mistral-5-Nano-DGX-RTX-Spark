@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem NemoChonk Nano for Windows RTX Spark (GB10 / SM121) — end-to-end launcher.
rem Runs the native Linux/CUDA 13 nemochonk-engine inside WSL2 (Ubuntu),
rem auto-installing missing OS/Python deps, downloading the model, building
rem the CUDA binary + PCA-256 draft head, and serving on http://0.0.0.0:8888.
rem
rem Usage:
rem   start.bat              Bootstrap (if needed), download, build, and start
rem   start.bat restart      Restart engine + HTTP server
rem   start.bat status       Show service status, /health, and /metrics summary
rem   start.bat banner       Preview the animated startup banner
rem   start.bat stop         Stop engine + HTTP server
rem   start.bat help         Show this help
rem
rem Optional environment overrides:
rem   set WSL_DISTRO=Ubuntu
rem   set HOST=0.0.0.0
rem   set PORT=8888
rem   set MAX_SEQ_LEN=524288
rem   set MAX_SLOTS=8
rem   set GDP_QUANT=mxfp8
rem   set TRUNK_QUANT=mxfp8
rem   set LM_HEAD_QUANT=mxfp8
rem   set MTP_STEPS=3
rem   set HTTP_WORKERS=4
rem   set AUTO_INSTALL_CUDA=1
rem   set HF_TOKEN=...
rem   set DRY_RUN=1

set "CMD=%~1"
if "%CMD%"=="" set "CMD=start"

if /i "%CMD%"=="-h" goto :usage
if /i "%CMD%"=="--help" goto :usage
if /i "%CMD%"=="help" goto :usage

rem Defaults matching scripts\config.sh
if "%HOST%"=="" set "HOST=0.0.0.0"
if "%PORT%"=="" set "PORT=8888"
if "%MAX_SEQ_LEN%"=="" set "MAX_SEQ_LEN=524288"
if "%MAX_SLOTS%"=="" set "MAX_SLOTS=8"

rem 1. Verify WSL2 is installed
where wsl.exe >nul 2>nul
if errorlevel 1 (
  echo [ERROR] WSL2 ^(wsl.exe^) is not installed.
  echo         Open PowerShell as Administrator and run:
  echo           wsl --install -d Ubuntu
  echo         Then reboot Windows and re-run start.bat.
  exit /b 1
)

rem 2. Select WSL distro (WSL_DISTRO override, else Ubuntu if present, else default)
set "DISTRO_ARG="
if not "%WSL_DISTRO%"=="" (
  set "DISTRO_ARG=-d %WSL_DISTRO%"
) else (
  wsl.exe -d Ubuntu -- true >nul 2>nul
  if not errorlevel 1 set "DISTRO_ARG=-d Ubuntu"
)

rem Verify chosen distro starts cleanly
wsl.exe %DISTRO_ARG% -- true >nul 2>nul
if errorlevel 1 (
  echo [ERROR] No working WSL2 Linux distro found.
  echo         Install Ubuntu via: wsl --install -d Ubuntu
  echo         Or set WSL_DISTRO to an existing distro name ^(see: wsl -l -v^).
  exit /b 1
)

rem 3. Convert repo root (%~dp0) to WSL path
set "WIN_ROOT=%~dp0"
if "%WIN_ROOT:~-1%"=="\" set "WIN_ROOT=%WIN_ROOT:~0,-1%"
set "WSL_ROOT="
for /f "usebackq delims=" %%I in (`wsl.exe %DISTRO_ARG% -- wslpath -u "%WIN_ROOT%"`) do set "WSL_ROOT=%%I"
if "%WSL_ROOT%"=="" (
  echo [ERROR] Could not convert "%WIN_ROOT%" to a WSL path.
  exit /b 1
)

rem 4. Forward safe configuration variables into WSL2 via WSLENV
rem    Note: pass MODEL_DIR as a Linux/WSL path (e.g. /home/<user>/models/hf/...).
set "NC_FORWARD=HOST:PORT:MAX_SEQ_LEN:MAX_SLOTS:GDP_QUANT:TRUNK_QUANT:LM_HEAD_QUANT:MTP_STEPS:HTTP_WORKERS:MODEL_DIR:HF_REPO_ID:HF_TOKEN:DRY_RUN:SMOKE_TEST:NO_ANIM:NO_COLOR:ANIM_FRAMES:ENGINE_TIMEOUT:HTTP_TIMEOUT:NC_KV_POOL_PAGES:AUTO_INSTALL_CUDA:ALLOW_LOW_RAM:ALLOW_LOW_DISK:SKIP_PCA:API_KEY:NC_API_KEY:NC_ALLOW_LOCAL_IMAGES:NC_ALLOW_REMOTE_IMAGES"
if "%WSLENV%"=="" (
  set "WSLENV=%NC_FORWARD%"
) else (
  set "WSLENV=%WSLENV%:%NC_FORWARD%"
)

rem 5. Dispatch subcommands
if /i "%CMD%"=="status" (
  wsl.exe %DISTRO_ARG% -- bash -c "cd '%WSL_ROOT%' && ./start.sh status"
  exit /b %ERRORLEVEL%
)
if /i "%CMD%"=="banner" (
  wsl.exe %DISTRO_ARG% -- bash -c "cd '%WSL_ROOT%' && ./start.sh banner"
  exit /b %ERRORLEVEL%
)
if /i "%CMD%"=="stop" (
  wsl.exe %DISTRO_ARG% -- bash -c "cd '%WSL_ROOT%' && ./stop.sh"
  exit /b %ERRORLEVEL%
)

if /i not "%CMD%"=="start" if /i not "%CMD%"=="restart" (
  echo [ERROR] Unknown command: %CMD%
  goto :usage_err
)

rem 6. Bootstrap WSL2 deps (GPU, apt packages, CUDA Toolkit, .venv) then launch ./start.sh
echo [start.bat] Using WSL2 distro: %DISTRO_ARG% ^(%WSL_ROOT%^)
wsl.exe %DISTRO_ARG% -- bash -c "cd '%WSL_ROOT%' && (chmod +x start.sh stop.sh scripts/*.sh 2>/dev/null || true) && ./scripts/setup_wsl.sh && ./start.sh %CMD%"
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo [ERROR] Launcher exited with code %RC%.
  exit /b %RC%
)

if "%DRY_RUN%"=="1" exit /b 0
echo.
echo [start.bat] Ready! Local URL: http://127.0.0.1:%PORT%
echo [start.bat] Tip for LAN access on Windows ^(default WSL2 NAT needs mirroring or portproxy^):
echo             Option A ^(recommended^): set networkingMode=mirrored in %%USERPROFILE%%\.wslconfig, then wsl --shutdown
echo             Option B ^(NAT^): netsh interface portproxy add v4tov4 listenport=%PORT% listenaddress=0.0.0.0 connectport=%PORT% connectaddress=^<WSL_IP^>
echo             Then allow port: New-NetFirewallRule -DisplayName "NemoChonk %PORT%" -Direction Inbound -Protocol TCP -LocalPort %PORT% -Action Allow
exit /b 0

:usage
echo Usage: start.bat [start^|restart^|status^|banner^|stop^|help]
echo.
echo Runs nemochonk-engine end-to-end on Windows RTX Spark via WSL2 ^(Ubuntu^):
echo   - Checks GPU pass-through and WSL2 memory budget
echo   - Installs missing build/Python packages and creates .venv
echo   - Checks CUDA Toolkit ^(set AUTO_INSTALL_CUDA=1 to auto-install on WSL2^)
echo   - Downloads NemoChonk-Nano ^(59 GiB^), builds engine + PCA-256 head
echo   - Launches engine + OpenAI HTTP server on http://0.0.0.0:8888
echo.
echo Common overrides: WSL_DISTRO, HOST, PORT, MAX_SEQ_LEN, MAX_SLOTS, GDP_QUANT,
echo   TRUNK_QUANT, LM_HEAD_QUANT, MTP_STEPS, HTTP_WORKERS, HF_TOKEN, DRY_RUN=1
exit /b 0

:usage_err
echo Run "start.bat help" for usage.
exit /b 2
