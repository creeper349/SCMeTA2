@echo off
setlocal
set "SOURCE=%~dp0..\scMM\analysis"
if not defined VCVARS64 set "VCVARS64=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS64%" (
    echo Set VCVARS64 to the full path of vcvars64.bat.
    exit /b 1
)
call "%VCVARS64%" >nul
if errorlevel 1 exit /b 1
pushd "%TEMP%" || exit /b 1
cl.exe /nologo /std:c++17 /O2 /fp:strict /arch:AVX2 /W4 /MT /LD "%SOURCE%\umap_native.cpp" /link /NOIMPLIB /NOEXP /OUT:"%SOURCE%\_umap_native.dll"
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
