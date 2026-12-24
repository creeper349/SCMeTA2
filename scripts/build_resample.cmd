@echo off
setlocal
rem Run with MSVC 2022 x64 Build Tools. Output binds to the x64 interpreter.
if defined VSCMD_ARG_TGT_ARCH if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" goto build
set "VCVARS=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" (
    echo Run this script from an x64 Native Tools Command Prompt for Visual Studio.
    exit /b 1
)
call "%VCVARS%" >nul
if errorlevel 1 exit /b 1
:build
pushd "%~dp0..\scMM\file" || exit /b 1
cl /nologo /TC /std:c11 /W4 /O2 /MT /fp:strict /LD "_resample_native.c" /Fo"%TEMP%\_resample_native.obj" /Fe"_resample_native.dll" /link /IMPLIB:"%TEMP%\_resample_native.lib" /INCREMENTAL:NO
set "RC=%errorlevel%"
popd
exit /b %RC%
