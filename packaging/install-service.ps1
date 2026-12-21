<#
.SYNOPSIS
    Installs Kairo.Daemon as a native Windows Background Service (Automatic Delayed Start).
    Requires Administrator privileges.
#>
param(
    [string]$ServiceName = "Kairo.AI.Daemon",
    [string]$BinPath = (Join-Path $PSScriptRoot "..\src\Kairo.Daemon\bin\Release\net8.0-windows10.0.19041.0\Kairo.Daemon.exe")
)

$ErrorActionPreference = "Stop"
$resolved = (Resolve-Path $BinPath).Path

Write-Host "Installing Windows Service '$ServiceName' -> $resolved"
sc.exe create $ServiceName binPath= "`"$resolved`"" start= delayed-auto DisplayName= "Kairo On-Device AI Daemon"
sc.exe description $ServiceName "Hosts warm ONNX Runtime DirectML and Phi-3.5-mini local inference over Named Pipe IPC."
sc.exe failure $ServiceName reset= 86400 actions= restart/5000/restart/15000/restart/30000
sc.exe start $ServiceName
Write-Host "Service '$ServiceName' installed and started."
