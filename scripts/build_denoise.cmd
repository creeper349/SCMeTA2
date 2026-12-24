@echo off
setlocal
set "SRC=%~dp0..\scMM\util"
if not defined VCVARS64 set "VCVARS64=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS64%" exit /b 1
call "%VCVARS64%" >nul
if errorlevel 1 exit /b 1
pushd "%TEMP%" || exit /b 1
ml64.exe /nologo /c /Fo"_denoise_step.obj" "%SRC%\_denoise_step.asm"
if errorlevel 1 exit /b 1
cl.exe /nologo /std:c11 /O2 /fp:strict /W4 /MT /LD "%SRC%\_denoise_native.c" /link _denoise_step.obj /NOIMPLIB /NOEXP /OUT:"%SRC%\_denoise_native.dll"
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
