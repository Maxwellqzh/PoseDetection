$ErrorActionPreference = 'Stop'
$python = 'E:\Software\Anaconda\python.exe'
if (!(Test-Path -LiteralPath $python)) {
    $python = (Get-Command python.exe).Source
}
$name = 'LightPose-Windows-HTTPS-8443'
if (!(Get-NetFirewallRule -Name $name -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -Name $name -DisplayName 'LightPose Windows HTTPS 8443' -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8443 -Program $python -InterfaceType Wireless -RemoteAddress LocalSubnet -Profile Any | Out-Null
}
