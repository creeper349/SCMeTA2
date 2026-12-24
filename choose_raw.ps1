$ErrorActionPreference='Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName Microsoft.VisualBasic
[System.Windows.Forms.Application]::EnableVisualStyles()
$picker=New-Object System.Windows.Forms.OpenFileDialog
$picker.Title='SCMeTA2 V12  ·  选择一个或多个 Thermo RAW 文件'
$picker.Filter='Thermo RAW (*.raw)|*.raw'
$picker.Multiselect=$true
if($picker.ShowDialog() -ne 'OK'){exit 0}
$inputs=@($picker.FileNames)
$prompt="输入这批样本用于识别细胞的参考离子 m/z。请根据实验填写，例如 758.5659。"
do {
    $text=[Microsoft.VisualBasic.Interaction]::InputBox($prompt,'SCMeTA2 V12  ·  参考离子','')
    if([string]::IsNullOrWhiteSpace($text)){exit 0}
    $mz=0.0
    $valid=[double]::TryParse($text,[System.Globalization.NumberStyles]::Float,[System.Globalization.CultureInfo]::InvariantCulture,[ref]$mz)
    $prompt="需要一个正数，请使用英文小数点。例如 758.5659。"
} until ($valid -and $mz -gt 0 -and -not [double]::IsInfinity($mz))
$save=New-Object System.Windows.Forms.SaveFileDialog
$save.Title='保存 H5AD  ·  请选择新的文件名'
$save.Filter='AnnData (*.h5ad)|*.h5ad'
$save.DefaultExt='h5ad'
$save.OverwritePrompt=$false
$save.InitialDirectory=Split-Path -Parent $inputs[0]
$save.FileName='SCMeTA2_'+(Get-Date -Format 'yyyyMMdd_HHmmss')+'.h5ad'
do {
    if($save.ShowDialog() -ne 'OK'){exit 0}
    $exists=Test-Path -LiteralPath $save.FileName
    if ($exists) {[void][System.Windows.Forms.MessageBox]::Show('文件已存在，请使用新文件名。','SCMeTA2')}
} while ($exists)
@{files=$inputs; mz=$mz; output=$save.FileName} | ConvertTo-Json -Compress
