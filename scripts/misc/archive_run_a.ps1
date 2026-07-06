param(
    [string]$CheckpointRoot = "meta_agent/checkpoints/balanced",
    [string]$RunRoot = "meta_agent/runs/balanced/meta_balanced",
    [string]$OutRoot = "",
    [int]$TopN = 5
)

$ErrorActionPreference = "Stop"

function Get-StyleAbbrev([string]$Path) {
    switch -Regex ($Path) {
        'balanced' { return 'bal' }
        'aggressive' { return 'agg' }
        'defensive' { return 'def' }
        default { return 'run' }
    }
}

function Get-NextArchiveSuffix([string]$ArchiveRoot, [string]$Style) {
    if (-not (Test-Path $ArchiveRoot)) {
        return 'a'
    }

    $used = Get-ChildItem -Path $ArchiveRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match ('^{0}_run_([a-z])$' -f [regex]::Escape($Style)) } |
        ForEach-Object { [int][char]([regex]::Match($_.Name, '([a-z])$').Groups[1].Value) }

    if (-not $used) {
        return 'a'
    }

    return [char]([int]($used | Measure-Object -Maximum).Maximum + 1)
}

if ([string]::IsNullOrWhiteSpace($OutRoot)) {
    $archiveRoot = Join-Path (Split-Path $CheckpointRoot -Parent) 'archive'
    $style = Get-StyleAbbrev -Path $CheckpointRoot
    $suffix = Get-NextArchiveSuffix -ArchiveRoot $archiveRoot -Style $style
    $OutRoot = Join-Path $archiveRoot ("{0}_run_{1}/meta_balanced" -f $style, $suffix)
}

function Remove-EmptyDirectories([string]$RootPath) {
    if (-not (Test-Path $RootPath)) {
        return
    }

    Get-ChildItem -Path $RootPath -Recurse -Directory |
        Sort-Object { $_.FullName.Length } -Descending |
        ForEach-Object {
            $children = Get-ChildItem -Path $_.FullName -Force
            if ($children.Count -eq 0) {
                Remove-Item -Path $_.FullName -Force
            }
        }
}

Write-Host "Removing empty directories under run/checkpoint roots..."
Remove-EmptyDirectories -RootPath $RunRoot
Remove-EmptyDirectories -RootPath $CheckpointRoot

$resetCsv = Join-Path $RunRoot "stochastic_reset.csv"
$policyNames = New-Object System.Collections.Generic.HashSet[string]

if (Test-Path $resetCsv) {
    $rows = Import-Csv -Path $resetCsv
    if ($rows -and $rows.Count -gt 0) {
        $topRows = $rows |
            Where-Object { $_.snapshot_name -and $_.current_eval_win_rate -ne "" } |
            Sort-Object {[double]$_.current_eval_win_rate} -Descending |
            Select-Object -First $TopN

        foreach ($r in $topRows) {
            [void]$policyNames.Add($r.snapshot_name)
        }

        foreach ($r in $rows | Where-Object { $_.loaded -eq "1" -and $_.selected_checkpoint }) {
            [void]$policyNames.Add($r.selected_checkpoint)
        }
    }
}

if ($policyNames.Count -eq 0) {
    Write-Host "No reset CSV candidates found; falling back to latest checkpoint folders by step..."
    $checkpointCandidates = Get-ChildItem -Path $CheckpointRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^meta_balanced_step_(\d+)$' } |
        Sort-Object {
            [int]([regex]::Match($_.Name, '(\d+)$').Groups[1].Value)
        } -Descending |
        Select-Object -First $TopN

    foreach ($c in $checkpointCandidates) {
        [void]$policyNames.Add($c.Name)
    }
}

New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null

Write-Host "Copying selected policy folders into '$OutRoot'..."
foreach ($name in $policyNames) {
    $src = Join-Path $CheckpointRoot $name
    if (-not (Test-Path $src)) {
        continue
    }

    $dst = Join-Path $OutRoot $name
    if (Test-Path $dst) {
        Remove-Item -Path $dst -Recurse -Force
    }

    Copy-Item -Path $src -Destination $dst -Recurse -Force
}

Write-Host "Done. Archived $($policyNames.Count) policy folders to '$OutRoot'."
