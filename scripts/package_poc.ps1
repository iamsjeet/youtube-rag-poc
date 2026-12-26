# Fail-closed allowlist source packager and verifier for youtube-rag-poc.
# Copies ONLY explicitly approved source files, tests, docs, CI/security config,
# lockfile, and example templates. Never bundles .env*, .venv, vector_db, backups,
# transcripts, chunks, reports, input datasets, or local metadata.
#
# To approve a new file or directory, add it explicitly to the allowlist arrays
# below and re-run verification. Never prints secret values.

param(
    [string]$OutputZip = "..\youtube-rag-poc-source.zip"
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$PocRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$OutPath = if ([System.IO.Path]::IsPathRooted($OutputZip)) {
    $OutputZip
} else {
    [System.IO.Path]::GetFullPath((Join-Path $PocRoot $OutputZip))
}

# Explicit source distribution allowlist
$AllowedDirs = @(
    "src",
    "tests",
    "docs",
    ".github"
)

$AllowedFiles = @(
    ".gitignore",
    ".gitattributes",
    ".env.example",
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "SECURITY.md",
    "scripts/package_poc.ps1",
    "scripts/benchmark_vector_store.py",
    "metadata/videos.example.csv",
    "metadata/README.md",
    "evaluations/benchmark_v2_schema.json"
)

$AllowedExtensions = @(
    ".py", ".md", ".txt", ".csv", ".json", ".toml", ".lock",
    ".yml", ".yaml", ".ps1", ".sh", ".example", ".gitignore", ".gitattributes"
)

$ForbiddenDirs = @(".venv", "venv", "env", ".pytest_cache", ".ruff_cache", ".mypy_cache", "__pycache__", "vector_db", "backups", "chunks", "transcripts", "reports", "input", "secrets", ".secrets", ".git")
$ForbiddenExts = @(".pyc", ".pyo", ".pyd", ".sqlite", ".sqlite3", ".db", ".npy", ".npz", ".bin", ".key", ".pem", ".p12", ".pfx", ".jks", ".keystore", ".log", ".zip", ".tar", ".gz", ".7z", ".whl")

$SecretPatterns = @(
    'AIza[0-9A-Za-z_\-]{20,}',
    'sk-[A-Za-z0-9_\-]{20,}',
    'ghp_[0-9A-Za-z]{30,}',
    'github_pat_[0-9A-Za-z_]{30,}',
    '-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
    '(?m)^[ \t]*GEMINI_API_KEY[ \t]*=[ \t]*\S+',
    '(?m)^[ \t]*OPENAI_API_KEY[ \t]*=[ \t]*\S+',
    '(?m)^[ \t]*GOOGLE_API_KEY[ \t]*=[ \t]*\S+',
    '(?m)^[ \t]*YOUTUBE_API_KEY[ \t]*=[ \t]*\S+'
)

function Test-IsAllowlistedPath([string]$RelPath) {
    $Norm = $RelPath.Replace("\", "/").TrimStart("/")
    $Parts = $Norm -split "/"
    $FileName = $Parts[-1]
    $Ext = [System.IO.Path]::GetExtension($FileName).ToLowerInvariant()

    if ($FileName -ieq ".env" -or $FileName -ieq ".env.txt" -or ($FileName -like ".env.*" -and $FileName -ine ".env.example")) {
        return $false
    }
    foreach ($Dir in $ForbiddenDirs) {
        if ($Parts -contains $Dir) { return $false }
    }
    if ($Ext -in $ForbiddenExts) { return $false }

    if ($AllowedFiles -contains $Norm) { return $true }
    foreach ($AllowedDir in $AllowedDirs) {
        if ($Norm.StartsWith("$AllowedDir/", [System.StringComparison]::OrdinalIgnoreCase)) {
            if ($FileName -ieq ".env.example") { return $true }
            if ($Ext -in $AllowedExtensions) { return $true }
            return $false
        }
    }
    return $false
}

$TempStage = Join-Path ([System.IO.Path]::GetTempPath()) ("youtube-rag-poc-src-stage-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TempStage | Out-Null

try {
    $CopiedCount = 0

    # Copy explicit single files (fail loudly if any required approved file is missing)
    foreach ($Rel in $AllowedFiles) {
        $Src = Join-Path $PocRoot ($Rel.Replace("/", "\"))
        if (-not (Test-Path -Path $Src -PathType Leaf)) {
            throw "Required allowlisted file missing: $Rel"
        }
        $Dest = Join-Path $TempStage ($Rel.Replace("/", "\"))
        $DestDir = Split-Path -Parent $Dest
        if (-not (Test-Path $DestDir)) {
            New-Item -ItemType Directory -Path $DestDir -Force | Out-Null
        }
        Copy-Item -Path $Src -Destination $Dest -Force
        $CopiedCount++
    }

    # Copy approved directories (skipping transient Python cache files only)
    foreach ($DirRel in $AllowedDirs) {
        $DirSrc = Join-Path $PocRoot $DirRel
        if (-not (Test-Path -Path $DirSrc -PathType Container)) {
            throw "Required allowlisted directory missing: $DirRel"
        }
        $DirFiles = Get-ChildItem -Path $DirSrc -Recurse -File -Force
        foreach ($File in $DirFiles) {
            $RelPath = $File.FullName.Substring($PocRoot.Length).TrimStart("\", "/").Replace("\", "/")
            $Parts = $RelPath -split "/"
            $Ext = [System.IO.Path]::GetExtension($File.Name).ToLowerInvariant()
            if (($Parts -contains "__pycache__") -or ($Ext -in @(".pyc", ".pyo", ".pyd"))) {
                continue
            }
            if (-not (Test-IsAllowlistedPath $RelPath)) {
                throw "Unexpected unapproved file inside allowlisted directory '$DirRel': $RelPath"
            }
            $Dest = Join-Path $TempStage ($RelPath.Replace("/", "\"))
            $DestDir = Split-Path -Parent $Dest
            if (-not (Test-Path $DestDir)) {
                New-Item -ItemType Directory -Path $DestDir -Force | Out-Null
            }
            Copy-Item -Path $File.FullName -Destination $Dest -Force
            $CopiedCount++
        }
    }

    # Run Gitleaks (redacted) on staged directory when installed
    $GitleaksCmd = Get-Command "gitleaks" -ErrorAction SilentlyContinue
    $GitleaksStatus = "not_installed_locally"
    if ($null -ne $GitleaksCmd) {
        & $GitleaksCmd.Source dir --redact --no-banner $TempStage
        if ($LASTEXITCODE -ne 0) {
            throw "Gitleaks detected potential secret(s) in staged source distribution (output redacted)."
        }
        $GitleaksStatus = "pass"
    }

    if (Test-Path $OutPath) {
        Remove-Item -Path $OutPath -Force
    }
    # Explicitly create entries using POSIX forward slashes (never Windows backslashes).
    $StagedFiles = Get-ChildItem -Path $TempStage -Recurse -File -Force | Sort-Object FullName
    $WriteZip = [System.IO.Compression.ZipFile]::Open($OutPath, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($SF in $StagedFiles) {
            $EntryRel = $SF.FullName.Substring($TempStage.Length).TrimStart("\", "/").Replace("\", "/")
            if ($EntryRel.Contains("\") -or $EntryRel.StartsWith("/") -or $EntryRel.Contains("..")) {
                throw "Refusing unsafe ZIP entry path: $EntryRel"
            }
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $WriteZip,
                $SF.FullName,
                $EntryRel,
                [System.IO.Compression.CompressionLevel]::Optimal
            ) | Out-Null
        }
    }
    finally {
        $WriteZip.Dispose()
    }

    # Programmatic inspection of every single ZIP archive entry
    $Zip = [System.IO.Compression.ZipFile]::OpenRead($OutPath)
    $Violations = New-Object System.Collections.Generic.List[string]
    try {
        $EntryCount = $Zip.Entries.Count
        foreach ($Entry in $Zip.Entries) {
            if ([string]::IsNullOrEmpty($Entry.Name)) { continue }
            $RawEntry = $Entry.FullName
            if ($RawEntry.Contains("\")) {
                $Violations.Add("Backslash in ZIP entry name (breaks POSIX extraction): $RawEntry")
                continue
            }
            if ($RawEntry.StartsWith("/") -or $RawEntry.Contains("..")) {
                $Violations.Add("Unsafe ZIP entry path: $RawEntry")
                continue
            }
            $NormEntry = $RawEntry
            if (-not (Test-IsAllowlistedPath $NormEntry)) {
                $Violations.Add("Non-allowlisted archive entry: $NormEntry")
                continue
            }
            if ($Entry.Length -gt 10MB) {
                $Violations.Add("Oversized archive entry (>10 MB): $NormEntry ($($Entry.Length) bytes)")
                continue
            }
            if ($Entry.Length -gt 0) {
                $Stream = $Entry.Open()
                $Reader = New-Object System.IO.StreamReader($Stream, [System.Text.Encoding]::UTF8)
                try {
                    $Content = $Reader.ReadToEnd()
                }
                finally {
                    $Reader.Dispose()
                    $Stream.Dispose()
                }
                for ($i = 0; $i -lt $SecretPatterns.Count; $i++) {
                    if ($Content -match $SecretPatterns[$i]) {
                        $Violations.Add("Secret pattern #$($i + 1) detected in $NormEntry (value redacted)")
                        break
                    }
                }
            }
        }
    }
    finally {
        $Zip.Dispose()
    }

    if ($Violations.Count -gt 0) {
        Remove-Item -Path $OutPath -Force -ErrorAction SilentlyContinue
        Write-Error ("Packaging verification FAILED with $($Violations.Count) violation(s):`n" + ($Violations -join "`n"))
        exit 1
    }

    $ZipSizeKB = [Math]::Round((Get-Item $OutPath).Length / 1KB, 1)
    Write-Host "PASS: Clean allowlisted source archive created: $OutPath ($EntryCount entries, $CopiedCount files, ${ZipSizeKB} KB, 0 violations, gitleaks=$GitleaksStatus)"
}
finally {
    if (Test-Path $TempStage) {
        Remove-Item -Path $TempStage -Recurse -Force
    }
}
