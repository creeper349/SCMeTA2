@echo off
setlocal
set "FILE_DIR=%~dp0..\scMM\file"
if not defined VCVARS64 set "VCVARS64=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS64%" (
    echo Set VCVARS64 to the full path of vcvars64.bat.
    exit /b 1
)
call "%VCVARS64%" >nul
if errorlevel 1 exit /b 1
pushd "%TEMP%" || exit /b 1
cl.exe /nologo /TC /std:c11 /O2 /fp:strict /W4 /MT /LD "%FILE_DIR%\native_match.c" /link /NOIMPLIB /NOEXP /OUT:"%FILE_DIR%\_native_match.dll"
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%

