param([switch]$Smoke)
# Launch scripts/pipeline.py hidden and detached (Win32_Process.Create), so it is not tied to any
# terminal, VS Code or Claude session.
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
$cmd = "`"$py`" `"$(Join-Path $root 'scripts\pipeline.py')`"" + $(if ($Smoke) { " --smoke" } else { "" })
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $root; ProcessStartupInformation = $si }
if ($r.ReturnValue -eq 0) { "pipeline started, pid $($r.ProcessId)" } else { "FAILED to start pipeline (code $($r.ReturnValue))" }
