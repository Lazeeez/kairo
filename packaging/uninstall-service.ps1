<#
.SYNOPSIS
    Stops and removes the Kairo.Daemon Windows Background Service.
#>
param([string]$ServiceName = "Kairo.AI.Daemon")

$ErrorActionPreference = "SilentlyContinue"
Write-Host "Stopping and removing Windows Service '$ServiceName'..."
sc.exe stop $ServiceName | Out-Null
Start-Sleep -Seconds 2
sc.exe delete $ServiceName | Out-Null
Write-Host "Done."
