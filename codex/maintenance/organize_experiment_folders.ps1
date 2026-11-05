param(
    [Parameter(Mandatory=$true)][string]$Root,
    [Parameter(Mandatory=$true)][string]$PlanPath,
    [switch]$Apply
)
$ErrorActionPreference = 'Stop'
$rootPath = (Resolve-Path -LiteralPath $Root).Path.TrimEnd([IO.Path]::DirectorySeparatorChar)
$planFile = (Resolve-Path -LiteralPath $PlanPath).Path
$plan = Get-Content -LiteralPath $planFile -Raw | ConvertFrom-Json
$receiptPath = [IO.Path]::ChangeExtension($planFile, '.receipt.json')

function In-Root([string]$relative) {
    $absolute = [IO.Path]::GetFullPath((Join-Path $rootPath $relative))
    if (-not $absolute.StartsWith($rootPath + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path outside root: $relative"
    }
    return $absolute
}

function Save-Receipt($receipt) {
    $temporary = $receiptPath + '.tmp'
    $receipt | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $temporary -Encoding utf8
    Move-Item -LiteralPath $temporary -Destination $receiptPath -Force
}

if ($Apply -and (Test-Path -LiteralPath $receiptPath)) { throw 'Existing relocation receipt preserved' }
$sources = @{}
$destinations = @{}
foreach ($entry in $plan.moves) {
    $source = In-Root $entry.from
    $destination = In-Root $entry.to
    if ($sources.ContainsKey($source) -or $destinations.ContainsKey($destination)) { throw 'Duplicate relocation path' }
    $sources[$source] = $true
    $destinations[$destination] = $true
    if ($destination.StartsWith($source + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw 'Destination inside source' }
    $item = Get-Item -LiteralPath $source -Force
    if (-not $item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw "Source must be a physical directory: $source" }
    if (Test-Path -LiteralPath $destination) { throw "Destination already exists: $destination" }
    $ancestor = $item.Parent
    while ($ancestor.FullName -ne $rootPath) {
        if ($null -eq $ancestor -or ($ancestor.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Unsafe source ancestor' }
        $ancestor = $ancestor.Parent
    }
    $ancestorPath = Split-Path $destination -Parent
    while ($ancestorPath -ne $rootPath) {
        if ((Test-Path -LiteralPath $ancestorPath) -and ((Get-Item -LiteralPath $ancestorPath -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Unsafe destination ancestor' }
        $ancestorPath = Split-Path $ancestorPath -Parent
    }
}
foreach ($source in $sources.Keys) {
    foreach ($destination in $destinations.Keys) {
        if ($source -eq $destination -or $source.StartsWith($destination + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw 'Overlapping source and destination' }
    }
}
if (-not $Apply) {
    [pscustomobject]@{state='dry-run';directories=@($plan.moves).Count;checkpoint_contents_changed=$false} | ConvertTo-Json
    exit 0
}

$receipt = [ordered]@{
    root=$rootPath; state='in-progress'; moves=@();
    compatibility='Old paths are hidden Windows junctions; targets are physical numbered/category folders';
    scientific_files_modified=$false
}
Save-Receipt $receipt
$criticalNames = @('config.json','training_summary.json','split_manifest.json','lock.json','cohort_lock.json','bundle_manifest.json','source_manifest.json','protocol.json','checksums.json')
foreach ($entry in $plan.moves) {
    $source = In-Root $entry.from
    $destination = In-Root $entry.to
    $files = @(Get-ChildItem -LiteralPath $source -File -Recurse -Force)
    $protected = @($files | Where-Object {
        $_.DirectoryName -eq $source -or $_.Name -in $criticalNames -or
        $_.Extension -in @('.pt','.pth','.ckpt','.safetensors','.py','.ipynb','.ps1','.md')
    } | ForEach-Object {
        [pscustomobject]@{path=[IO.Path]::GetRelativePath($source,$_.FullName);bytes=$_.Length;sha256=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLower()}
    })
    $record = [pscustomobject]@{from=$entry.from;to=$entry.to;kind=$entry.kind;state='verified-before-move';files=$files.Count;verified_files=$protected.Count;protected=$protected}
    $receipt.moves += $record
    Save-Receipt $receipt
    New-Item -ItemType Directory -Path (Split-Path $destination -Parent) -Force | Out-Null
    Move-Item -LiteralPath $source -Destination $destination
    $record.state='moved; compatibility link pending'
    Save-Receipt $receipt
    try {
        New-Item -ItemType Junction -Path $source -Target $destination | Out-Null
        # Set attributes on the junction itself, never its target.
        & attrib.exe +h /l $source
        if ($LASTEXITCODE -ne 0) { throw 'Could not hide compatibility junction' }
        if ((Get-Item -LiteralPath $destination -Force).Attributes -band [IO.FileAttributes]::Hidden) { throw 'Physical target unexpectedly hidden' }
        foreach ($file in $protected) {
            $actual = Join-Path $destination $file.path
            if ((Get-Item -LiteralPath $actual).Length -ne $file.bytes -or (Get-FileHash -LiteralPath $actual -Algorithm SHA256).Hash.ToLower() -ne $file.sha256) { throw "Relocated file mismatch: $actual" }
            if (-not (Test-Path -LiteralPath (Join-Path $source $file.path))) { throw 'Historical compatibility path broken' }
        }
        $record.state='complete'
        Save-Receipt $receipt
        Write-Output "Organized $($entry.from) -> $($entry.to) ($($protected.Count) protected files verified)"
    } catch {
        if (-not (Test-Path -LiteralPath $source)) {
            Move-Item -LiteralPath $destination -Destination $source
            $record.state='rolled-back; compatibility link could not be created'
        } else {
            $record.state='needs-review; physical data retained at destination'
        }
        Save-Receipt $receipt
        throw
    }
}
$receipt.state='complete'
Save-Receipt $receipt
Write-Output "Completed $(@($plan.moves).Count) directory relocations; checkpoint and frozen source contents unchanged."
