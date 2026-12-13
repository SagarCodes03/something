@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

set IMAGE_NAME=house-price-app
set CONTAINER_NAME=house-price-app
set PORT=8501

echo ============================================
echo  House Price Predictor - Direct Deployment
echo ============================================
echo.

where docker >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker CLI not found in PATH. Please install Docker Desktop.
    pause
    exit /b 1
)

docker info >nul 2>&1
if errorlevel 1 (
    echo [INFO] Docker daemon is not running. Attempting to start Docker Desktop...
    if exist "%LOCALAPPDATA%\Programs\DockerDesktop\Docker Desktop.exe" (
        start "" "%LOCALAPPDATA%\Programs\DockerDesktop\Docker Desktop.exe"
    ) else if exist "%ProgramFiles%\Docker\Docker\Docker Desktop.exe" (
        start "" "%ProgramFiles%\Docker\Docker\Docker Desktop.exe"
    ) else (
        echo [ERROR] Could not locate Docker Desktop. Please start it manually and re-run.
        pause
        exit /b 1
    )

    set /a WAIT_COUNT=0
    :wait_docker
    timeout /t 3 /nobreak >nul
    docker info >nul 2>&1
    if not errorlevel 1 goto docker_ready
    set /a WAIT_COUNT+=1
    if !WAIT_COUNT! GEQ 20 (
        echo [ERROR] Timed out waiting for Docker daemon. Ensure Docker Desktop is running.
        pause
        exit /b 1
    )
    echo [INFO] Waiting for Docker engine... (!WAIT_COUNT!/20)
    goto wait_docker
)

:docker_ready
echo [1/3] Building Docker image "%IMAGE_NAME%"...
docker build -t %IMAGE_NAME% .
if errorlevel 1 (
    echo [ERROR] Docker build failed.
    pause
    exit /b 1
)

echo [2/3] Stopping any existing "%CONTAINER_NAME%" container...
docker rm -f %CONTAINER_NAME% >nul 2>&1

echo [3/3] Starting "%CONTAINER_NAME%" on http://localhost:%PORT% ...
docker run -d --name %CONTAINER_NAME% -p %PORT%:8501 %IMAGE_NAME%
if errorlevel 1 (
    echo [ERROR] Failed to start container.
    pause
    exit /b 1
)

timeout /t 3 /nobreak >nul
start "" "http://localhost:%PORT%"

echo.
echo [SUCCESS] App is running at http://localhost:%PORT%
echo   Logs: docker logs -f %CONTAINER_NAME%
echo   Stop: docker stop %CONTAINER_NAME%
echo.
pause
