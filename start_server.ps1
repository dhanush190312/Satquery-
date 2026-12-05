# SatQuery AI - Local & LAN Server Launcher
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "          SatQuery AI Server Starting" -ForegroundColor Cyan
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Local Access:     http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "API Docs:         http://127.0.0.1:8000/docs" -ForegroundColor Green
Write-Host ""

$ips = Get-NetIPAddress -AddressFamily IPv4 -Type Unicast | Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" }
if ($ips) {
    Write-Host "LAN Access URLs:" -ForegroundColor Yellow
    foreach ($ip in $ips) {
        Write-Host "   http://$($ip.IPAddress):8000" -ForegroundColor Yellow
    }
}
Write-Host ""
Write-Host "Press Ctrl+C to stop the server." -ForegroundColor Gray
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host ""

if (Test-Path "C:\Program Files\Python311\python.exe") {
    & "C:\Program Files\Python311\python.exe" -m satquery.cli serve --host 0.0.0.0 --port 8000
} else {
    python -m satquery.cli serve --host 0.0.0.0 --port 8000
}
