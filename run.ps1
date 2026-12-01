[CmdletBinding()]
param (
    [Parameter(Position = 0)]
    [string]$Source = "",

    [Parameter(Position = 1)]
    [string]$Model = "",

    [Parameter(Position = 2)]
    [double]$Conf = 0.25,

    [switch]$NoMenu
)

$targetScript = Join-Path $PSScriptRoot "run_monitoring.ps1"
$passArgs = @{}
if ($PSBoundParameters.ContainsKey('Source')) { $passArgs['Source'] = $Source }
if ($PSBoundParameters.ContainsKey('Model')) { $passArgs['Model'] = $Model }
if ($PSBoundParameters.ContainsKey('Conf')) { $passArgs['Conf'] = $Conf }
if ($NoMenu) { $passArgs['NoMenu'] = $true }

& $targetScript @passArgs
