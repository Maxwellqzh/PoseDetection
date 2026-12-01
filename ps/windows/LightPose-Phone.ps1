#Requires -RunAsAdministrator
param([switch]$Stop, [string]$WifiIP)
$ErrorActionPreference = 'Stop'
if (!$WifiIP) {
    $paths = @(Get-NetIPConfiguration | Where-Object { $_.IPv4DefaultGateway -and $_.NetAdapter.Status -eq 'Up' -and $_.NetAdapter.HardwareInterface })
    if ($paths.Count -ne 1) { throw 'Specify your LAN IPv4 address with -WifiIP.' }
    $WifiIP = $paths[0].IPv4Address[0].IPAddress
}
$rule = "LightPose phone preview $WifiIP"
if ($Stop) {
    netsh interface portproxy delete v4tov4 listenaddress=$WifiIP listenport=8080
    Get-NetFirewallRule -DisplayName $rule -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    return
}
$vmIP = '192.168.44.128'
Invoke-WebRequest -UseBasicParsing -Uri "http://${vmIP}:8080/frame.jpg" -TimeoutSec 5 | Out-Null
netsh interface portproxy add v4tov4 listenaddress=$WifiIP listenport=8080 connectaddress=$vmIP connectport=8080
if ($LASTEXITCODE -ne 0) { throw 'Could not enable forwarding.' }
if (!(Get-NetFirewallRule -DisplayName $rule -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -DisplayName $rule -Direction Inbound -Action Allow -Protocol TCP -LocalAddress $WifiIP -LocalPort 8080 -RemoteAddress LocalSubnet | Out-Null
}
Write-Host "Open on the phone: http://${WifiIP}:8080/"
