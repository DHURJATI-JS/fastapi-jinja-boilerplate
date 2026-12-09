<#
.SYNOPSIS
  One-click installer (Windows PowerShell 5.1+ / PowerShell 7). Run it via install.bat.

.DESCRIPTION
  1. creates .venv (uv if available, else Python 3.11-3.15 via the py launcher / PATH)
  2. installs requirements (+ ML extras for local EmbeddingGemma, + dev tools with -Dev)
  3. creates .env with fresh secrets and free ports (python manage.py init-env)
  4. starts PostgreSQL+pgvector, Redis and ClamAV with Docker (if available)
  5. applies database migrations, pre-builds minified assets
  6. optionally asks for a Hugging Face token, then offers to start the server

  Safe to run again: an existing .venv, .env and database are kept.
  This file must stay pure ASCII: Windows PowerShell 5.1 reads BOM-less UTF-8 as ANSI.

.PARAMETER NoDocker
  Do not start the Docker services; point DATABASE_URL / REDIS_URL / CLAMAV_HOST in .env at your own.

.PARAMETER NoML
  Skip torch/sentence-transformers (local EmbeddingGemma); .env then uses EMBEDDINGS_BACKEND=hash
  (or openai with Ollama).

.PARAMETER Dev
  Also install the dev tools (pytest, ruff, ...).

.PARAMETER Start
  Start the server when done, without asking.

.PARAMETER Yes
  Never prompt: installs uv if no Python is found, skips the Hugging Face token question and starts
  the server only with -Start.

.PARAMETER Python
  Python version for the venv (default 3.12). uv downloads it if needed; without uv another installed
  3.11-3.15 is used (with a warning) when it is missing.

.EXAMPLE
  .\install.bat
  .\install.bat -NoML -Dev
  powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -NoDocker -Yes
#>
# The parameter help shown by Get-Help comes from the .PARAMETER entries above.
[CmdletBinding()]
param(
    [switch]$NoDocker,   # do not start the Docker services
    [switch]$NoML,       # skip torch/sentence-transformers (EMBEDDINGS_BACKEND=hash; or openai for Ollama)
    [switch]$Dev,        # also install pytest, ruff, ...
    [switch]$Start,      # start the server when done
    [switch]$Yes,        # never prompt
    # Python version for the venv
    [string]$Python = "3.12"
)

# Any failing cmdlet stops the script. Native programs (python, uv, docker) do not stop it by
# themselves when they fail: they are run through Invoke-Native, which checks their exit code.
$ErrorActionPreference = "Stop"
# The project root is the parent of this scripts\ folder; work from there.
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
# Only warn about using another Python version when -Python was given explicitly.
$PythonRequested = $PSBoundParameters.ContainsKey("Python")
if ($Python -notmatch '^3\.\d+$') { throw "-Python must look like 3.12 (got '$Python')" }

# Console output helpers: cyan step headings, green progress lines, yellow warnings
# (Write-Warn2 prints a plain yellow line, unlike the built-in Write-Warning and its "WARNING:" prefix).
function Write-Step([string]$Message) { Write-Host ""; Write-Host "==> $Message" -ForegroundColor Cyan }
function Write-Ok([string]$Message) { Write-Host "    $Message" -ForegroundColor Green }
function Write-Warn2([string]$Message) { Write-Host "    $Message" -ForegroundColor Yellow }

# No interactive console (input redirected: CI, a scheduled task, a pipe): behave as with -Yes,
# because Read-Host would fail or wait forever there. install.sh does the same.
if (-not $Yes -and [Console]::IsInputRedirected) {
    $Yes = $true
    Write-Warn2 "no interactive console: continuing as with -Yes"
}

function Invoke-Native {
    # Run a native command and stop on a non-zero exit code (PowerShell does not by itself).
    param([Parameter(Mandatory = $true)][string]$Exe, [string[]]$Arguments = @(), [string]$What = $Exe)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}

function Test-Quiet {
    # Run a native command silently; return $true when it exits with 0.
    # "Continue" while it runs: with "Stop", Windows PowerShell 5.1 turns the program's redirected
    # stderr output into a terminating error.
    param([string]$Exe, [string[]]$Arguments = @())
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Exe @Arguments *> $null } catch { return $false } finally { $ErrorActionPreference = $previous }
    return ($LASTEXITCODE -eq 0)
}

function Get-PythonVersion([string]$Exe, [string[]]$Prefix) {
    # "3.12" for a working interpreter, "" otherwise (never throws).
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { $out = & $Exe @Prefix -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null } catch { $out = "" }
    $ErrorActionPreference = $previous
    if ($LASTEXITCODE -ne 0) { return "" }
    return "$out".Trim()
}

function Find-Python {
    # Returns @(candidate, "3.12") for the best Python 3.11-3.15 found, or $null. A candidate is
    # @(exe) or @("py", "-3.12") (the py launcher plus its version switch).
    # Candidates in order of preference: the requested version first, then 3.12/3.13/3.14/3.11/3.15.
    $wanted = @($Python, "3.12", "3.13", "3.14", "3.11", "3.15") | Select-Object -Unique
    $candidates = @()
    if (Get-Command py -ErrorAction SilentlyContinue) {
        # The leading comma in "+= , @(...)" adds the array as ONE item (else its elements are appended).
        foreach ($v in $wanted) { $candidates += , @("py", "-$v") }
        # Interpreters registered by other installers (e.g. uv: "Astral\CPython3.12.15").
        # "py -0p" prints one "version-tag  path\python.exe" line per interpreter; keep existing paths.
        $previous = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try { $listing = & py -0p 2>$null } catch { $listing = @() }
        $ErrorActionPreference = $previous
        foreach ($line in $listing) {
            if ("$line" -match '^\s*(-V:)?(\S+?)\s+\*?\s*(\S.*python(w)?\.exe)\s*$') {
                $exePath = $Matches[3].Trim()
                if (Test-Path -LiteralPath $exePath) { $candidates += , @($exePath) }
            }
        }
    }
    # Commands such as python3.12 on PATH, then the default install folders of uv-managed Pythons and
    # of the python.org per-user installer (often not on PATH), then plain python / python3.
    foreach ($v in $wanted) { if (Get-Command "python$v" -ErrorAction SilentlyContinue) { $candidates += , @("python$v") } }
    foreach ($dir in @("$env:APPDATA\uv\python", "$env:LOCALAPPDATA\Programs\Python")) {
        if (Test-Path -LiteralPath $dir) {
            Get-ChildItem -LiteralPath $dir -Directory -ErrorAction SilentlyContinue | ForEach-Object {
                $exe = Join-Path $_.FullName "python.exe"
                if (Test-Path -LiteralPath $exe) { $candidates += , @($exe) }
            }
        }
    }
    foreach ($name in @("python", "python3")) {
        if (Get-Command $name -ErrorAction SilentlyContinue) { $candidates += , @($name) }
    }
    # Run every candidate to learn its version: some only look like Python (the Microsoft Store
    # "python" alias just prints an install hint when Python is not installed).
    $found = @()
    foreach ($candidate in $candidates) {
        $exe = $candidate[0]
        $prefix = @()
        if ($candidate.Count -gt 1) { $prefix = @($candidate[1]) }
        $version = Get-PythonVersion $exe $prefix
        if ($version -match '^3\.(11|12|13|14|15)$') { $found += , @($candidate, $version) }
    }
    if ($found.Count -eq 0) { return $null }
    # The first working interpreter of the most preferred version. "return , $item" stops PowerShell
    # from unrolling the pair into separate output values.
    foreach ($v in $wanted) {
        foreach ($item in $found) { if ($item[1] -eq $v) { return , $item } }
    }
    return , $found[0]
}

Write-Host "FastAPI + Jinja2 boilerplate installer" -ForegroundColor White
Write-Host "Project: $Root"

# ---------------------------------------------------------------- 1. venv
Write-Step "Python virtual environment (.venv)"
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$VenvDir = Join-Path $Root ".venv"
if ((Test-Path -LiteralPath $VenvDir) -and -not (Test-Path -LiteralPath $VenvPython)) {
    # e.g. a Linux/macOS venv created by install.sh in WSL: keep it, but out of the way.
    $backup = ".venv.old-" + (Get-Date -Format "yyyyMMdd-HHmmss")
    Write-Warn2 ".venv is not a Windows virtual environment: renaming it to $backup"
    Rename-Item -LiteralPath $VenvDir -NewName $backup
}
# Keep an existing venv. Otherwise prefer uv (it downloads the requested Python if needed);
# --seed also puts pip into the venv, so ".venv\Scripts\python -m pip" works later.
$Uv = Get-Command uv -ErrorAction SilentlyContinue
if (Test-Path -LiteralPath $VenvPython) {
    Write-Ok "already exists"
}
elseif ($Uv) {
    Invoke-Native -Exe "uv" -Arguments @("venv", ".venv", "--python", $Python, "--seed") -What "uv venv"
}
else {
    $found = Find-Python
    if (-not $found) {
        Write-Warn2 "No Python 3.11-3.15 found and uv is not installed."
        # Offer to install uv (it brings its own Python) with Astral's official install script,
        # run in a child PowerShell. -Yes answers yes.
        $answer = "n"
        if (-not $Yes) { $answer = Read-Host "    Install uv (Astral's Python manager, https://docs.astral.sh/uv) now? [Y/n]" }
        if ($Yes -or $answer -eq "" -or $answer -match '^[Yy]') {
            Invoke-Native -Exe "powershell" -Arguments @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
                "irm https://astral.sh/uv/install.ps1 | iex") -What "uv installation"
            # The uv installer puts uv.exe in %USERPROFILE%\.local\bin, not yet on this session's PATH.
            $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
            Invoke-Native -Exe "uv" -Arguments @("venv", ".venv", "--python", $Python, "--seed") -What "uv venv"
        }
        else {
            throw "Install Python 3.12 from https://www.python.org/downloads/ (tick 'Add to PATH') and re-run install.bat"
        }
    }
    else {
        # Create the venv with the Python found by Find-Python.
        $candidate = $found[0]
        $version = $found[1]
        if ($PythonRequested -and $version -ne $Python) {
            Write-Warn2 "Python $Python was not found; using Python $version instead."
        }
        $exe = $candidate[0]
        $prefix = @()
        if ($candidate.Count -gt 1) { $prefix = @($candidate[1]) }
        Invoke-Native -Exe $exe -Arguments ($prefix + @("-m", "venv", ".venv")) -What "python -m venv"
    }
}
if (-not (Test-Path -LiteralPath $VenvPython)) { throw ".venv was not created" }
Write-Ok (& $VenvPython --version)
# Look for uv again: it may have just been installed above.
$Uv = Get-Command uv -ErrorAction SilentlyContinue

# Install packages into the venv: with uv when it is available (much faster), else with the venv's pip.
function Install-Requirements([string[]]$PipArgs, [string]$What) {
    if ($Uv) { Invoke-Native -Exe "uv" -Arguments (@("pip", "install", "--python", $VenvPython) + $PipArgs) -What $What }
    else { Invoke-Native -Exe $VenvPython -Arguments (@("-m", "pip", "install") + $PipArgs) -What $What }
}

# --------------------------------------------------------- 2. requirements
Write-Step "Installing Python packages"
# Without uv, upgrade the venv's own pip first (an old pip may not find wheels for recent packages).
if (-not $Uv) { Invoke-Native -Exe $VenvPython -Arguments @("-m", "pip", "install", "--upgrade", "pip") -What "pip upgrade" }
Install-Requirements @("-r", "requirements.txt") "core requirements"
if ($NoML) {
    Write-Warn2 "skipping the ML extras (-NoML): EMBEDDINGS_BACKEND=hash (or openai with Ollama embeddinggemma)"
}
else {
    # PyPI's torch wheels for Windows are CPU-only, so no special index is needed (unlike Linux,
    # where install.sh installs the CPU-only build first).
    Write-Ok "installing torch + sentence-transformers for EmbeddingGemma (CPU wheels on Windows)"
    Install-Requirements @("-r", "requirements-ml.txt") "ML requirements"
}
if ($Dev) { Install-Requirements @("-r", "requirements-dev.txt") "dev requirements" }

# --------------------------------------------------------------------- 3. .env
Write-Step "Configuration (.env)"
# init-env only creates a missing .env (an existing one is never overwritten). With -NoML the new
# file uses the "hash" embeddings backend, which needs no ML packages.
$EnvFile = Join-Path $Root ".env"
$EnvExisted = Test-Path -LiteralPath $EnvFile
$initEnv = @("manage.py", "init-env")
if ($NoML) { $initEnv += @("--embeddings-backend", "hash") }
Invoke-Native -Exe $VenvPython -Arguments $initEnv -What "init-env"
if ($EnvExisted) {
    # Keep the embeddings backend consistent with what was just installed.
    # Value of the last EMBEDDINGS_BACKEND= line in .env (a later line wins, as in python-dotenv),
    # without quotes or spaces.
    $backend = ""
    $match = Select-String -LiteralPath $EnvFile -Pattern '^EMBEDDINGS_BACKEND=(.*)$' | Select-Object -Last 1
    if ($match) { $backend = $match.Matches[0].Groups[1].Value.Trim().Trim("'").Trim('"') }
    if ($NoML -and ($backend -eq "local" -or $backend -eq "")) {
        Write-Warn2 "EMBEDDINGS_BACKEND was 'local' but the ML extras are not installed: switching to 'hash'"
        Invoke-Native -Exe $VenvPython -Arguments @("manage.py", "env-set", "EMBEDDINGS_BACKEND", "hash") -What "env-set"
    }
    elseif (-not $NoML -and $backend -eq "hash") {
        Write-Warn2 "EMBEDDINGS_BACKEND is 'hash' (not semantic). For EmbeddingGemma run:"
        Write-Warn2 "  .venv\Scripts\python manage.py env-set EMBEDDINGS_BACKEND local"
    }
}

# ------------------------------------------------------------ 4. services
# Start the backing services with Docker when possible. When Docker is missing or not running, the
# install still continues: it prints what to run later and skips the migrations (step 5).
$ServicesUp = $false
if ($NoDocker) {
    Write-Step "Docker services skipped (-NoDocker)"
    Write-Warn2 "Point DATABASE_URL / REDIS_URL / CLAMAV_HOST in .env at your own services."
}
elseif (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Step "Docker not found"
    Write-Warn2 "Install Docker Desktop (https://www.docker.com/products/docker-desktop/) and re-run,"
    Write-Warn2 "or point DATABASE_URL / REDIS_URL / CLAMAV_HOST in .env at existing services."
}
elseif (-not (Test-Quiet -Exe "docker" -Arguments @("info"))) {
    Write-Step "Docker is installed but not running"
    Write-Warn2 "Start Docker Desktop, then run: docker compose up -d   and   .venv\Scripts\python manage.py init-db"
}
elseif (-not (Test-Quiet -Exe "docker" -Arguments @("compose", "version"))) {
    Write-Step "Docker Compose v2 not found"
    Write-Warn2 "Update Docker Desktop, then run: docker compose up -d   and   .venv\Scripts\python manage.py init-db"
}
else {
    Write-Step "Starting PostgreSQL (pgvector), Redis and ClamAV with Docker"
    # Only the backing services: the app itself runs from .venv (its container is an optional profile).
    # Then wait up to 3 minutes for PostgreSQL and Redis. ClamAV keeps loading its signatures in the
    # background; uploads are refused until it is ready.
    Invoke-Native -Exe "docker" -Arguments @("compose", "up", "-d", "db", "redis", "clamav") -What "docker compose up"
    Invoke-Native -Exe $VenvPython -Arguments @("manage.py", "wait-services", "--timeout", "180") -What "waiting for services"
    $ServicesUp = $true
}

# ------------------------------------------------- 5. database + assets
# Migrations need the database, so they only run when step 4 started it. minify needs no services.
if ($ServicesUp) {
    Write-Step "Database migrations"
    Invoke-Native -Exe $VenvPython -Arguments @("manage.py", "init-db") -What "init-db"
}
Write-Step "Pre-building minified JS/CSS"
Invoke-Native -Exe $VenvPython -Arguments @("manage.py", "minify") -What "minify"

# ------------------------------------------------------ 6. HF token prompt
# Only with the ML extras, without -Yes, and while HF_TOKEN in .env is still empty.
if (-not $NoML -and -not $Yes) {
    $envText = Get-Content -LiteralPath $EnvFile -Raw
    if ($envText -match '(?m)^HF_TOKEN=\s*$') {
        Write-Step "EmbeddingGemma access (optional)"
        Write-Host "    google/embeddinggemma-300m is gated: accept its licence on huggingface.co, then"
        Write-Host "    create a read token at https://huggingface.co/settings/tokens"
        # Hidden input; the token goes to manage.py through stdin, never the command line.
        $secure = Read-Host "    Paste your Hugging Face token (Enter to skip)" -AsSecureString
        # Turn the SecureString back into plain text for manage.py; ZeroFreeBSTR then wipes the
        # temporary unmanaged copy from memory.
        $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
        try { $token = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr) }
        finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
        if ($token) {
            $token.Trim() | & $VenvPython manage.py env-set HF_TOKEN --stdin
            if ($LASTEXITCODE -ne 0) { throw "env-set failed (exit code $LASTEXITCODE)" }
        }
        else { Write-Warn2 "skipped - add HF_TOKEN to .env later (search shows a hint until then)" }
    }
}

# ------------------------------------------------------------------ done
Write-Step "Done"
Write-Ok "Start the app:   run.bat     (or .venv\Scripts\python manage.py run)"
Write-Ok "Then open:       http://127.0.0.1:8000"
Write-Ok "Check services:  .venv\Scripts\python manage.py check"
if (-not $ServicesUp -and -not $NoDocker) { Write-Warn2 "Services were not started - pages that need the database will fail until they run." }

# Start the server now with -Start, or if the user says yes (-Yes alone never starts it). It runs in
# this window until Ctrl+C.
$launch = $Start
if (-not $Start -and -not $Yes) {
    $answer = Read-Host "Start the server now? [Y/n]"
    $launch = ($answer -eq "" -or $answer -match '^[Yy]')
}
if ($launch) { & $VenvPython manage.py run }
