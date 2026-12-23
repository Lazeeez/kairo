<#
.SYNOPSIS
    Removes the Kairo.Daemon sign-in task, and the Windows service that older versions installed.
.DESCRIPTION
    Removing the old service needs administrator rights. Use -WhatIf to see what would be done.
#>
[CmdletBinding(SupportsShouldProcess)]
param([string]$TaskName = "Kairo.AI.Daemon")

$ErrorActionPreference = "Stop"
$found = $false

if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    $found = $true
    if ($PSCmdlet.ShouldProcess($TaskName, "Stop and remove scheduled task")) {
        Stop-ScheduledTask -TaskName $TaskName
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Removed the sign-in task."
    }
}

if (Get-Service -Name $TaskName -ErrorAction SilentlyContinue) {
    $found = $true
    if ($PSCmdlet.ShouldProcess($TaskName, "Stop and delete Windows service")) {
        $identity = [System.Security.Principal.WindowsPrincipal][System.Security.Principal.WindowsIdentity]::GetCurrent()
        if (-not $identity.IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)) {
            throw "Run this script as administrator to remove the old Windows service '$TaskName'."
        }
        Stop-Service -Name $TaskName -Force
        sc.exe delete $TaskName | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "sc.exe could not delete the service (exit code $LASTEXITCODE)." }
        Write-Host "Removed the old Windows service."
    }
}

if (-not $found) { Write-Host "Nothing to remove." }
