[CmdletBinding(DefaultParameterSetName='New')]
param(
    [Parameter(Mandatory, ParameterSetName='Resume')]
    [switch]$Resume,
    [Parameter(Mandatory, ParameterSetName='Check')]
    [switch]$Check,
    [Parameter(ParameterSetName='Resume')]
    [Parameter(ParameterSetName='Check')]
    [string]$Folder,
    [Parameter(ParameterSetName='New')]
    [ValidateSet(1,2,4)]
    [int]$Suits = 4,
    [Parameter(ParameterSetName='New')]
    [Parameter(ParameterSetName='Resume')]
    [ValidateSet('strong','strong-fast','strong-max','reference','reference-ranked')]
    [string]$Route = 'strong',
    [Parameter(ParameterSetName='New')]
    [Parameter(ParameterSetName='Resume')]
    [ValidateRange(0,10000000)]
    [int]$BudgetUs = 0,
    [Parameter(ParameterSetName='New')]
    [Parameter(ParameterSetName='Resume')]
    [ValidateRange(0,120)]
    [int]$FocusDelay = 6
)

$ErrorActionPreference = 'Stop'
$runner = Join-Path $PSScriptRoot 'run.ps1'
$sessions = Join-Path $PSScriptRoot 'results\live-games'
if ($Folder -and ![IO.Path]::IsPathRooted($Folder)) {
    $Folder = Join-Path $PSScriptRoot $Folder
}
if ($Check) {
    if (!$Folder) { $Folder = Join-Path $PSScriptRoot 'results\microsoft-live' }
    & $runner -m experiments.live_evidence $Folder
    exit $LASTEXITCODE
}

$gameLock = [Threading.Mutex]::new($false, 'Local\SpiderClassicAutoplay')
$owned = $false
try {
    try { $owned = $gameLock.WaitOne(0) }
    catch [Threading.AbandonedMutexException] { $owned = $true }
    if (!$owned) { throw 'Another live player is already running.' }
    if ($Resume) {
        if (!$Folder) {
            $last = Get-ChildItem -LiteralPath $sessions -Directory -ErrorAction SilentlyContinue |
                Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'events.jsonl') } |
                Sort-Object Name -Descending | Select-Object -First 1
            if (!$last) { throw 'No daily game to resume. Start a fresh four-suit game first.' }
            $Folder = $last.FullName
        }
        if (!(Test-Path -LiteralPath (Join-Path $Folder 'events.jsonl') -PathType Leaf)) {
            throw 'The selected folder has no live input journal.'
        }
    } else {
        [IO.Directory]::CreateDirectory($sessions) | Out-Null
        $Folder = Join-Path $sessions (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
        New-Item -Path $Folder -ItemType Directory -ErrorAction Stop | Out-Null
    }
    $liveArgs = @('-m', 'experiments.live_acceptance', '--folder', $Folder, '--route', $Route)
    if ($Resume) {
        Write-Host "Mode: Resume | Route: $Route"
    } else {
        $liveArgs += @('--suits', "$Suits")
        Write-Host "Mode: $Suits-suit | Route: $Route"
    }
    if ($BudgetUs -gt 0) {
        $liveArgs += @('--budget-us', "$BudgetUs")
    }
    Write-Host "Game folder: $Folder"
    Write-Host "Switch to the open Spider board now (Alt+Tab). Starting in $FocusDelay s."
    if ($FocusDelay) { Start-Sleep -Seconds $FocusDelay }
    & $runner @liveArgs
    $status = $LASTEXITCODE
} finally {
    if ($owned) { $gameLock.ReleaseMutex() }
    $gameLock.Dispose()
}
exit $status
