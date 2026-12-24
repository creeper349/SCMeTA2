param(
    [string]$ThermoDir = $env:SCMM_THERMO_RAW_DLL_DIR
)
$ErrorActionPreference = 'Stop'
$base = Split-Path $PSScriptRoot -Parent
if (-not $ThermoDir) { $ThermoDir = Join-Path $base '.scmm-env\Library\bin\ThermoRawFileReader' }
$assembly = Join-Path $ThermoDir 'ThermoFisher.CommonCore.Data.dll'
$files = Join-Path $base 'scMM\file'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path -LiteralPath $assembly)) { throw "Provide -ThermoDir with the installed Thermo RawFileReader assemblies." }
& $compiler /nologo /optimize+ /platform:x64 /unsafe+ /target:library "/reference:$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\netstandard.dll" "/reference:$assembly" "/reference:$ThermoDir\ThermoFisher.CommonCore.RawFileReader.dll" "/out:$files\SCMeTA.ParallelProfiles.dll" "$files\ProfileBatch.cs"
if ($LASTEXITCODE -ne 0) { throw "Compilation failed: $LASTEXITCODE" }


