param(
 [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$')][string]$Batch,
 [Parameter(Mandatory)][ValidateRange(1,65535)][int]$Port,
 [Parameter(Mandatory)][ValidateRange(1,3)][int]$Round
)
$ErrorActionPreference='Stop'
$root="runtime/field/$Batch"
if (-not (Test-Path -LiteralPath "$root/readyLobby.png")) { throw 'Missing local lobby reference' }
$label='{0:00}' -f $Round
$roundDir="$root/$label"
if (Test-Path -LiteralPath $roundDir) { throw 'Round directory already exists. Check prior entry and settlement first.' }
$exe=(Resolve-Path '.venv/Scripts/python.exe').Path
$p=Start-Process -FilePath $exe -ArgumentList @('-u','-m','tools.adb.watch_round','--round',$Round,'--port',$Port,'--batch',$Batch) -RedirectStandardOutput "$root/$label-watch.log" -RedirectStandardError "$root/$label-watch.err.log" -WindowStyle Hidden -PassThru
try {
 $deadline=[datetime]::UtcNow.AddSeconds(22)
 while ([datetime]::UtcNow -lt $deadline -and -not $p.HasExited) {
  Start-Sleep -Milliseconds 350
  try {
   $live=Get-Content "$roundDir/live_state.json" -Raw | ConvertFrom-Json
   $state=Get-Content "$roundDir/validation/live.json" -Raw | ConvertFrom-Json
   $age=([datetime]::UtcNow-(Get-Item "$roundDir/view.png").LastWriteTimeUtc).TotalSeconds
  } catch { continue }
  $g=$live.devices.'V1-9'
  if (-not $p.HasExited -and $age -lt 1.5 -and $g.strategy_eligible -and $g.capture.serial -eq "127.0.0.1:$Port" -and $g.capture.available -and -not $g.capture.stale -and $state.bridge -and -not $state.bridge.error) {
   New-Item -ItemType File -Path "$roundDir/PLAY" | Out-Null
   Write-Output "Round $label entry gate requested"
   return
  }
 }
 if ((Test-Path $roundDir) -and -not $p.HasExited) { New-Item -ItemType File -Path "$roundDir/STOP" | Out-Null }
 throw "Round $label preflight did not become ready"
} finally { $p.Dispose() }
