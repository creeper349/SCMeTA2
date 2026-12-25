import os
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows batch scripts")
ROOT = Path(__file__).parents[1]


def run_batch(path, args="", input=""):
    return subprocess.run(f'cmd.exe /d /s /c ""{path}" {args}"', input=input, capture_output=True,
                          encoding="utf-8", errors="replace", timeout=40)


def test_setup_single_file_read_only_check():
    if not (ROOT / ".scmm-env" / "python.exe").exists():
        pytest.skip("requires an existing local environment")
    result = run_batch(ROOT / "setup_scmm.cmd", "--check --no-pause")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "no packages were installed" in result.stdout
    assert "Threaded scan kernels: ready" in result.stdout
    assert "Denoising: C" in result.stdout


def test_setup_check_fails_without_current_native_kernels(tmp_path):
    prefix = ROOT / ".scmm-env"
    if not (prefix / "python.exe").is_file():
        pytest.skip("requires an existing local environment")
    for name in ("setup_scmm.cmd", "pyproject.toml", "scripts/build_spectra.py", "scripts/build_denoise.py"):
        target = tmp_path / name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(ROOT / name, target)
    result = run_batch(tmp_path / "setup_scmm.cmd", f'--check --no-pause --prefix "{prefix}"')
    assert result.returncode != 0
    assert "GUI kernel check failed" in result.stdout
    assert "Check complete" not in result.stdout


def test_start_rejects_bad_kernels_before_running_streamlit(tmp_path):
    (tmp_path / "scMM").mkdir()
    (tmp_path / "scMM/webapp.py").touch()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/build_spectra.py").write_text(
        "import os, sys\nassert sys.argv[1:] == ['--check']\n"
        "assert os.environ['SCMM_SPECTRA_BACKEND'] == 'native'\nsys.exit('test missing kernels')\n"
    )
    launcher = (ROOT / "start_scmm.cmd").read_text()
    launcher = launcher.replace('set "SCMM_PYTHON="', f'set "SCMM_PYTHON={sys.executable}"')
    script = tmp_path / "start_scmm.cmd"
    script.write_text(launcher, encoding="utf-8")
    result = run_batch(script, input="\n")
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "test missing kernels" in output and "setup_scmm.cmd" in output
    assert "Web address" not in output


@pytest.mark.parametrize("filename, detail", [
    ("setup_scmm.cmd", "pyproject.toml is missing"),
    ("start_scmm.cmd", "webapp.py is missing"),
])
def test_failed_batch_prints_error_and_waits_for_key(tmp_path, filename, detail):
    directory = tmp_path / "中文 & space"
    directory.mkdir()
    script = directory / filename
    shutil.copy2(ROOT / filename, script)
    result = run_batch(script, "--check" if filename == "setup_scmm.cmd" else "", input="\n")
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert detail in output
    assert "exit code" in output
    assert "Press any key" in output or "请按任意键" in output


@pytest.mark.parametrize("scenario", ["success", "decline", "download_error", "bad_signature", "install_error"])
def test_miniconda_bootstrap_download_consent_and_retry(tmp_path, scenario):
    harness = tmp_path / "bootstrap_test.ps1"
    harness.write_text(r'''
$ErrorActionPreference = 'Stop'
$text = [IO.File]::ReadAllText($env:SCMM_TEST_SETUP)
$marker = '# SCMM_INSTALLER_BODY'
$body = $text.Substring($text.LastIndexOf($marker) + $marker.Length)
$tokens = $null
$errors = $null
$ast = [Management.Automation.Language.Parser]::ParseInput($body, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw ($errors | Out-String) }
$function = $ast.EndBlock.Statements | Where-Object { $_ -is [Management.Automation.Language.FunctionDefinitionAst] -and $_.Name -eq 'Install-Miniconda' }
. ([scriptblock]::Create($function.Extent.Text))
$script:events = [Collections.Generic.List[string]]::new()
function Invoke-WebRequest($Uri, $OutFile, [switch]$UseBasicParsing) {
    $script:events.Add('download')
    if ($env:SCMM_TEST_CASE -eq 'download_error') { throw 'Download failed' }
    [IO.File]::WriteAllText($OutFile, 'installer')
}
function Get-AuthenticodeSignature($LiteralPath) {
    $script:events.Add('signature')
    [pscustomobject]@{Status = $(if ($env:SCMM_TEST_CASE -eq 'bad_signature') { 'NotSigned' } else { 'Valid' })}
}
function Read-Host($Prompt) {
    $script:events.Add('consent')
    if ($env:SCMM_TEST_CASE -eq 'decline') { 'n' } else { 'y' }
}
function Start-Process($FilePath, $ArgumentList, $WindowStyle, [switch]$Wait, [switch]$PassThru) {
    $script:events.Add('install')
    if ($WindowStyle -ne 'Hidden' -or $ArgumentList -notmatch '/InstallationType=JustMe' -or $ArgumentList -notmatch '/D=(.+)$') { throw 'Invalid installer arguments' }
    if ($env:SCMM_TEST_CASE -eq 'install_error') { return [pscustomobject]@{ExitCode=5} }
    $bin = Join-Path $Matches[1] 'Scripts'
    New-Item -ItemType Directory -Path $bin -Force | Out-Null
    [IO.File]::WriteAllText((Join-Path $bin 'conda.exe'), 'conda')
    [pscustomobject]@{ExitCode=0}
}
try {
    $conda = Install-Miniconda
    $again = Install-Miniconda
    if ($conda -ne $again -or -not (Test-Path -LiteralPath $conda)) { throw 'Conda path is invalid' }
    $code = 0
} catch {
    Write-Host $_
    $code = 1
}
Write-Host ('EVENTS=' + (ConvertTo-Json -Compress -InputObject @($script:events.ToArray())))
exit $code
''', encoding="utf-8-sig")
    env = dict(os.environ, LOCALAPPDATA=str(tmp_path / "中文 & user space"),
               SCMM_TEST_SETUP=str(ROOT / "setup_scmm.cmd"), SCMM_TEST_CASE=scenario)
    result = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
                            env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=30)
    events = json.loads(next(line.removeprefix("EVENTS=") for line in result.stdout.splitlines() if line.startswith("EVENTS=")))
    expected = {
        "success": ["download", "signature", "consent", "install"],
        "decline": ["download", "signature", "consent"],
        "download_error": ["download"],
        "bad_signature": ["download", "signature"],
        "install_error": ["download", "signature", "consent", "install"],
    }
    assert events == expected[scenario], result.stdout + result.stderr
    assert result.returncode == (0 if scenario == "success" else 1), result.stdout + result.stderr
