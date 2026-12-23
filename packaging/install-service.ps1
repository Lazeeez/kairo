<#
.SYNOPSIS
    Starts Kairo.Daemon automatically when you sign in, as you, using a scheduled task.
.DESCRIPTION
    Earlier versions installed a Windows service. A service runs as LocalSystem, but the daemon's
    pipe only admits the account it runs under, so Kairo could never connect to it. It also gave the
    model runtime full system rights. A sign-in task runs with your normal rights instead.

    No administrator rights are needed, unless the old service is still installed and has to be
    removed first. Use -WhatIf to see what would be done.
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [string]$TaskName = "Kairo.AI.Daemon",
    [string]$BinPath = (Join-Path $PSScriptRoot "..\src\Kairo.Daemon\bin\Release\net8.0-windows10.0.19041.0\Kairo.Daemon.exe")
)

$ErrorActionPreference = "Stop"
if (Get-Service -Name $TaskName -ErrorAction SilentlyContinue) {
    throw "The old Windows service '$TaskName' is still installed. Run packaging\uninstall-service.ps1 as administrator, then run this script again."
}
if (-not (Test-Path $BinPath)) { throw "Kairo.Daemon.exe was not found at $BinPath. Build Kairo.sln in Release mode first." }
$exe = (Resolve-Path $BinPath).Path
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

$action = New-ScheduledTaskAction -Execute $exe -WorkingDirectory (Split-Path $exe)
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
$task = New-ScheduledTask -Action $action -Trigger $trigger -Principal $principal -Settings $settings `
    -Description "Keeps Kairo's local models warm for the command bar. Runs as you, with normal rights."

if ($PSCmdlet.ShouldProcess("$exe at sign-in of $user", "Register and start scheduled task '$TaskName'")) {
    Register-ScheduledTask -TaskName $TaskName -InputObject $task -Force | Out-Null
    Start-ScheduledTask -TaskName $TaskName
    Write-Host "Kairo.Daemon is running and will start when you sign in. Remove it with packaging\uninstall-service.ps1."
}
