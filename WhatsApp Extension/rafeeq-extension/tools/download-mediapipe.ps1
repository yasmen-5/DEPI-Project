$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root "vendor\mediapipe"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$ProgressPreference = "SilentlyContinue"
$ok = $true
foreach ($url in Get-Content (Join-Path $PSScriptRoot "files.txt")) {
  $url = $url.Trim()
  if (-not $url) { continue }
  $name = Split-Path $url -Leaf
  $out = Join-Path $dest $name
  if ((Test-Path $out) -and ((Get-Item $out).Length -gt 1000)) { Write-Host "Already there: $name"; continue }
  Write-Host "Downloading: $name ..."
  try { Invoke-WebRequest -Uri $url -OutFile $out -UseBasicParsing }
  catch { Write-Host "FAILED: $name  ($($_.Exception.Message))" -ForegroundColor Red; $ok = $false }
}
if ($ok) { Write-Host "Done. Now reload the extension from chrome://extensions" -ForegroundColor Green }
else { Write-Host "Some files failed. Check your internet connection and run again." -ForegroundColor Yellow }
