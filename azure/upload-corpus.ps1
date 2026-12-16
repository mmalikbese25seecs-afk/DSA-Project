param(
    [Parameter(Mandatory)][string]$ResourceGroup,
    [Parameter(Mandatory)][string]$AppName,
    [Parameter(Mandatory)][string]$Release,
    [string]$AzureCli = "az"
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$hostName = & $AzureCli webapp show -g $ResourceGroup -n $AppName --query defaultHostName -o tsv
if ($LASTEXITCODE -ne 0 -or $hostName -notmatch '^[a-z0-9-]+(\.[a-z0-9-]+)*\.azurewebsites\.net$') {
    throw "Could not resolve the Azure app hostname."
}
$scm = $hostName -replace '^([^.]+)\.', '$1.scm.'
$url = "https://$scm/api/vfs/data/papertrail/"
$token = & $AzureCli account get-access-token --query accessToken -o tsv
if ($LASTEXITCODE -ne 0 -or !$token) { throw "Azure login required." }
$headers = @{Authorization = "Bearer $token"; "If-Match" = "*"}
$archive = Join-Path $Release 'corpus.tar.gz'
$digest = (Get-Content -Raw (Join-Path $Release 'corpus.sha256')).Trim()
if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne $digest) { throw "Local checksum failed." }

function Send-CorpusPart([string]$Name, [byte[]]$Bytes) {
    for ($attempt=1; $attempt -le 4; $attempt++) {
        try {
            Invoke-WebRequest -Method Put -Uri "$url$Name" -Headers $headers -Body $Bytes -ContentType 'application/octet-stream' -TimeoutSec 210 | Out-Null
            return
        } catch {
            if ($attempt -eq 4) { throw }
            Start-Sleep -Seconds (3 * $attempt)
        }
    }
}
try {
    $items = Invoke-RestMethod -Uri $url -Headers $headers
} catch {
    if ([int]$_.Exception.Response.StatusCode -ne 404) { throw }
    Invoke-WebRequest -Method Put -Uri $url -Headers $headers -Body ([byte[]]::new(0)) | Out-Null
    $items = @()
}
if ($items.name -contains 'corpus.sha256') {
    $existing = (Invoke-WebRequest -Uri "${url}corpus.sha256" -Headers $headers).Content
    if ($existing -is [byte[]]) { $existing = [Text.Encoding]::ASCII.GetString($existing) }
    if ($existing.Trim() -ne $digest) { throw "A different corpus exists on the server." }
} else {
    Send-CorpusPart 'corpus.sha256' ([Text.Encoding]::ASCII.GetBytes($digest))
}
$stream = [IO.File]::OpenRead($archive)
try {
    $number = 0
    while ($stream.Position -lt $stream.Length) {
        $name = "part-{0:D4}" -f $number
        $size = [int][Math]::Min([long](4MB), $stream.Length - $stream.Position)
        $piece = [byte[]]::new($size)
        if ($stream.Read($piece, 0, $size) -ne $size) { throw "Unexpected end of file" }
        $done = $items | Where-Object { $_.name -eq $name -and $_.size -eq $size }
        if (!$done) { Send-CorpusPart $name $piece }
        Write-Output ("{0}  {1:P0}" -f $name, ($stream.Position / $stream.Length))
        $number++
    }
} finally {
    $stream.Dispose()
}
