$ErrorActionPreference = 'Stop'
$base = 'https://www.modelscope.cn/datasets/orangeeg/eeg-arena/resolve/master/caches/baseline'
$tasks = @{
    zenodo_dtu = 'auditory_attention_left_right_2class'
    zenodo_kul = 'auditory_attention_attended_side_2class'
}
$dataDir = Join-Path $PSScriptRoot 'data'
New-Item -ItemType Directory -Force -Path $dataDir | Out-Null

$index = & curl.exe --fail --silent --show-error --location "$base/index.csv"
if ($LASTEXITCODE -ne 0) { throw 'Could not download the EEG-Arena cache index.' }
foreach ($dataset in ('zenodo_dtu', 'zenodo_kul')) {
    $entry = @($index | ConvertFrom-Csv | Where-Object {
        $_.dataset_key -eq $dataset -and $_.task -eq $tasks[$dataset]
    })
    if ($entry.Count -ne 1) { throw "Expected one baseline cache for $dataset." }
    $path = Join-Path $dataDir "$dataset.hdf5"
    $partial = "$path.part"
    if (Test-Path -LiteralPath $path) {
        if ((Get-FileHash -LiteralPath $path).Hash -ne $entry[0].sha256) {
            throw "SHA-256 mismatch in $path."
        }
        continue
    }

    if (!(Test-Path -LiteralPath $partial) -or (Get-Item -LiteralPath $partial).Length -lt [long]$entry[0].size) {
        & curl.exe --fail --location --retry 2 --continue-at - --output $partial "$base/$($entry[0].path)"
        if ($LASTEXITCODE -ne 0) { throw "Could not download $dataset. Rerun to resume." }
    }
    if ((Get-FileHash -LiteralPath $partial).Hash -ne $entry[0].sha256) {
        throw "SHA-256 mismatch in $partial."
    }
    Move-Item -LiteralPath $partial -Destination $path
}
