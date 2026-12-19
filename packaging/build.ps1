<#
.SYNOPSIS
  Build Masri Flow: dist\MasriFlow\MasriFlow.exe and dist\MasriFlow-Setup-<version>.exe

.DESCRIPTION
  Runs from any folder. Needs uv, Node.js (npm) and Inno Setup 6 (for the installer).
  The version comes from src\masri_flow\__init__.py.

.PARAMETER SkipInstaller
  Only build the app folder (no Inno Setup needed).
#>
param([switch]$SkipInstaller)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Invoke-Step([string]$Title, [scriptblock]$Body) {
    Write-Host "==> $Title" -ForegroundColor Cyan
    & $Body
    if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw "$Title failed (exit $LASTEXITCODE)" }
}

$Version = (Select-String -Path "src\masri_flow\__init__.py" -Pattern '__version__\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
if (-not $Version) { throw "Could not read __version__ from src\masri_flow\__init__.py" }
$Numeric = ([regex]::Match($Version, '^[\d.]+').Value.TrimEnd('.').Split('.') + @('0', '0', '0', '0'))[0..3] -join '.'
Write-Host "Masri Flow $Version ($Numeric)" -ForegroundColor Green

Invoke-Step "Install Python dependencies" { uv sync --locked --group build }

Invoke-Step "Install LLM sidecar dependencies" {
    Push-Location llm-sidecar
    try { npm ci --omit=dev --no-audit --no-fund } finally { Pop-Location }
}

Invoke-Step "Make the app icon" { uv run --no-sync python packaging\make_icon.py build\masri-flow.ico }

Invoke-Step "Freeze the app with PyInstaller" {
    uv run --no-sync pyinstaller packaging\masri_flow.spec --noconfirm --clean --distpath dist --workpath build\pyinstaller
}

if ($SkipInstaller) { Write-Host "Done: dist\MasriFlow\MasriFlow.exe"; return }

$Iscc = @(
    $env:ISCC,
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
if (-not $Iscc) { throw "Inno Setup 6 not found. Install it (winget install JRSoftware.InnoSetup) or set `$env:ISCC." }

Invoke-Step "Build the installer with Inno Setup" {
    & $Iscc /Qp "/DAppVersion=$Version" "/DAppNumericVersion=$Numeric" packaging\installer.iss
}

$Setup = "dist\MasriFlow-Setup-$Version.exe"
$Hash = (Get-FileHash $Setup -Algorithm SHA256).Hash.ToLower()
"$Hash  MasriFlow-Setup-$Version.exe" | Set-Content -Encoding ascii "$Setup.sha256"
Write-Host "Done: $Setup ($([math]::Round((Get-Item $Setup).Length / 1MB, 1)) MB)" -ForegroundColor Green
