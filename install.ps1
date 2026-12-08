[CmdletBinding()]param(
    [Parameter(Position=0)]
    [ValidateSet("install","uninstall")]
    [string]$Action = "install",

    [ValidateSet("all","claude","cursor")]
    [string]$Tool = "all",

    [string]$Target = "."
)

$ErrorActionPreference = "Stop"

$SourceSkillsDir = Join-Path $PSScriptRoot "skills"

if (-not (Test-Path -LiteralPath $SourceSkillsDir -PathType Container)) {
    Write-Error "Source skills directory not found at: $SourceSkillsDir"
    exit 1
}
if (-not (Test-Path -LiteralPath $Target -PathType Container)) {
    Write-Error "Target project directory does not exist: $Target"
    exit 1
}

$TargetAbs = (Resolve-Path -LiteralPath $Target).Path
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Parse-SkillMarkdown {
    param ([string]$FilePath)
    $raw = [System.IO.File]::ReadAllText($FilePath, $Utf8NoBom)
    $desc = ""
    $body = $raw
    if ($raw -match "(?s)\A---\r?\n(.*?)\r?\n---\r?\n?(.*)\z") {
        $fm = $Matches[1]
        $body = $Matches[2]
        foreach ($line in ($fm -split "\r?\n")) {
            if ($line -match "^description:\s*(.+?)\s*$") {
                $desc = $Matches[1].Trim()
                break
            }
        }
    }
    return @{
        Description = $desc
        Body        = $body
    }
}

$SkillDirs = Get-ChildItem -LiteralPath $SourceSkillsDir -Directory

foreach ($skillDir in $SkillDirs) {
    $skillName = $skillDir.Name
    $skillMd = Join-Path $skillDir.FullName "SKILL.md"
    if (-not (Test-Path -LiteralPath $skillMd -PathType Leaf)) { continue }

    if ($Action -eq "install") {
        if ($Tool -eq "all" -or $Tool -eq "claude") {
            $destClaude = Join-Path $TargetAbs ".claude\skills\$skillName"
            if (Test-Path -LiteralPath $destClaude) { Remove-Item -LiteralPath $destClaude -Recurse -Force }
            New-Item -ItemType Directory -Path $destClaude -Force | Out-Null
            Copy-Item -Path (Join-Path $skillDir.FullName "*") -Destination $destClaude -Recurse -Force
            Write-Output "[installed][claude] $destClaude\SKILL.md"
        }
        if ($Tool -eq "all" -or $Tool -eq "cursor") {
            $rulesDir = Join-Path $TargetAbs ".cursor\rules"
            New-Item -ItemType Directory -Path $rulesDir -Force | Out-Null
            $destMdc = Join-Path $rulesDir "$skillName.mdc"
            $parsed = Parse-SkillMarkdown -FilePath $skillMd
            $desc = if ($parsed.Description) { $parsed.Description } else { "8GB VRAM ML constraint and troubleshooting rule ($skillName)." }
            $mdcContent = @(
                "---"
                "description: $desc"
                "globs:"
                "alwaysApply: false"
                "---"
                ""
                "> **Cursor Rules Adapter**: Adapted from ``skills/$skillName/SKILL.md`` for Cursor ``.cursor/rules/*.mdc`` (not a native Agent Skill runtime)."
                $parsed.Body
            ) -join "`n"
            [System.IO.File]::WriteAllText($destMdc, $mdcContent, $Utf8NoBom)
            Write-Output "[installed][cursor] $destMdc"
        }
    } else {
        if ($Tool -eq "all" -or $Tool -eq "claude") {
            $destClaude = Join-Path $TargetAbs ".claude\skills\$skillName"
            if (Test-Path -LiteralPath $destClaude) {
                Remove-Item -LiteralPath $destClaude -Recurse -Force
                Write-Output "[removed][claude] $destClaude"
            }
        }
        if ($Tool -eq "all" -or $Tool -eq "cursor") {
            $destMdc = Join-Path $TargetAbs ".cursor\rules\$skillName.mdc"
            if (Test-Path -LiteralPath $destMdc) {
                Remove-Item -LiteralPath $destMdc -Force
                Write-Output "[removed][cursor] $destMdc"
            }
        }
    }
}

if ($Action -eq "uninstall") {
    foreach ($relDir in @(".claude\skills", ".claude", ".cursor\rules", ".cursor")) {
        $dirPath = Join-Path $TargetAbs $relDir
        if ((Test-Path -LiteralPath $dirPath -PathType Container) -and ((Get-ChildItem -LiteralPath $dirPath -Force | Measure-Object).Count -eq 0)) {
            Remove-Item -LiteralPath $dirPath -Force
        }
    }
}
