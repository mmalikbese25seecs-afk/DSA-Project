param(
    [string]$ResourceGroup = 'rg-papertrail-dsa',
    [string]$AppName = 'papertrail-dsa-7c42',
    [string]$AzureCli = 'az',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
if ($AzureCli -eq 'az' -and !(Get-Command az -ErrorAction SilentlyContinue)) {
    $AzureCli = Join-Path $env:TEMP 'papertrail-azurecli\cli\bin\az.cmd'
}
$out = Join-Path $env:TEMP ('papertrail-release-' + [guid]::NewGuid().ToString('N'))
& $Python (Join-Path $PSScriptRoot 'package.py') $out
if ($LASTEXITCODE) { throw 'Could not create app package.' }
& $AzureCli webapp deploy -g $ResourceGroup -n $AppName --src-path (Join-Path $out 'app.zip') --type zip --timeout 900000 --query status -o tsv
if ($LASTEXITCODE) { throw 'Deployment did not report success. Check deployment logs.' }
$domain = & $AzureCli webapp show -g $ResourceGroup -n $AppName --query defaultHostName -o tsv
if ($LASTEXITCODE) { throw 'Could not find deployment hostname.' }
$url = "https://$domain"
foreach ($mode in 'keyword','semantic') {
    $result = Invoke-RestMethod "$url/search?q=graph&mode=$mode" -TimeoutSec 60
    if (!$result.results.Count) { throw "No $mode results returned." }
}
Write-Output "Papertrail is ready at $url/"
