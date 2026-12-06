$ErrorActionPreference = "Stop"

$Repo = "tranhuykhang31032013-koocbiet/Kyn"
$InstallDir = if ($env:KYN_INSTALL_DIR) { $env:KYN_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "Programs\Kyn" }

Write-Host "Fetching latest Kyn release..." -ForegroundColor Cyan
$Releases = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases" -Headers @{ "User-Agent" = "Kyn-Installer" }
if (-not $Releases -or $Releases.Count -eq 0) {
    throw "No GitHub Releases found for $Repo."
}

$Tag = if ($env:KYN_VERSION) { $env:KYN_VERSION } else { $Releases[0].tag_name }
$Asset = "kyn-engine-windows-x64.zip"
$Url = "https://github.com/$Repo/releases/download/$Tag/$Asset"
$SumsUrl = "https://github.com/$Repo/releases/download/$Tag/SHA256SUMS.txt"

$TmpDir = Join-Path $env:TEMP ("kyn-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir | Out-Null

try {
    $ZipPath = Join-Path $TmpDir $Asset
    Write-Host "Downloading Kyn $Tag ($Asset)..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $Url -OutFile $ZipPath

    try {
        $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"
        Invoke-WebRequest -Uri $SumsUrl -OutFile $SumsPath -ErrorAction Stop
        $Line = Get-Content $SumsPath | Where-Object { $_ -match "\s$([regex]::Escape($Asset))$" } | Select-Object -First 1
        if ($Line) {
            $Expected = ($Line -split "\s+")[0].ToLowerInvariant()
            $Actual = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($Actual -ne $Expected) {
                throw "Checksum verification failed for $Asset!"
            }
            Write-Host "SHA-256 verified." -ForegroundColor Green
        }
    } catch [System.Net.WebException] {
        # SHA256SUMS.txt may be absent on older releases
    }

    if (-not (Test-Path $InstallDir)) {
        New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    }
    Expand-Archive -Path $ZipPath -DestinationPath $InstallDir -Force

    $EngineExe = Join-Path $InstallDir "kyn-engine.exe"
    $KynExe = Join-Path $InstallDir "kyn.exe"
    if ((Test-Path $EngineExe) -and -not (Test-Path $KynExe)) {
        Copy-Item -Path $EngineExe -Destination $KynExe -Force
    }

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $UserPath) { $UserPath = "" }
    $Parts = $UserPath.Split(";") | Where-Object { $_ -ne "" }
    if ($Parts -notcontains $InstallDir) {
        $NewPath = (($Parts + $InstallDir) -join ";")
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        $env:Path = "$env:Path;$InstallDir"
        Write-Host "Added $InstallDir to User PATH." -ForegroundColor Green
    }

    Write-Host ""
    Write-Host "Kyn $Tag installed successfully to $InstallDir" -ForegroundColor Green
    Write-Host "Run: kyn --version"
} finally {
    Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
