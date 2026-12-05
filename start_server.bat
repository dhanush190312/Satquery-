@echo off
title SatQuery AI - Local & LAN Server
echo ===================================================
echo           SatQuery AI Server Starting
echo ===================================================
echo.
echo Local Access:     http://127.0.0.1:8000
echo API Docs:         http://127.0.0.1:8000/docs
echo.
echo To access from other devices on your Wi-Fi:
echo Find your local IP address by typing 'ipconfig' in another command prompt.
echo Access via: http://YOUR_IP_ADDRESS:8000
echo.
echo Press Ctrl+C to stop the server.
echo ===================================================
echo.

if exist "C:\Program Files\Python311\python.exe" (
    "C:\Program Files\Python311\python.exe" -m satquery.cli serve --host 0.0.0.0 --port 8000
) else (
    python -m satquery.cli serve --host 0.0.0.0 --port 8000
)

if errorlevel 1 (
    echo.
    echo Server failed to start.
    echo.
    pause
)
