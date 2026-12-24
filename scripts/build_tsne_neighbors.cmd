@echo off
setlocal
set "SRC=%~dp0..\scMM\analysis"
if not defined VCVARS64 set "VCVARS64=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS64%" exit /b 1
call "%VCVARS64%" >nul
if errorlevel 1 exit /b 1
pushd "%TEMP%" || exit /b 1
cl.exe /nologo /std:c++17 /EHsc /O2 /fp:strict /W4 /MT /LD "%SRC%\_tsne_neighbors.cpp" /link /NOIMPLIB /NOEXP /OUT:"%SRC%\_tsne_neighbors.dll"
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
