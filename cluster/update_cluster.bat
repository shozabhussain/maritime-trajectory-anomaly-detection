@echo off
setlocal enabledelayedexpansion

set SIC_USER=dsbwl26_team013
set REMOTE=%SIC_USER%@conduit.hpc.uni-saarland.de
set REMOTE_BASE=~/data-science

set SCRIPT_DIR=%~dp0
for %%i in ("%SCRIPT_DIR%..") do set REPO_ROOT=%%~fi

echo ================================================
echo  Cluster Code Update
echo  Local  : %REPO_ROOT%
echo  Remote : %REMOTE%:%REMOTE_BASE%
echo  Time   : %DATE% %TIME%
echo ================================================
echo.

echo Creating remote directories...
ssh %REMOTE% "mkdir -p %REMOTE_BASE%/code %REMOTE_BASE%/cluster"

echo.
echo Uploading code...
set CODE_FILES=
for %%f in ("%REPO_ROOT%\code\*.py") do (
    echo   -^> %%~nxf
    set CODE_FILES=!CODE_FILES! "%%f"
)
scp !CODE_FILES! %REMOTE%:%REMOTE_BASE%/code/

echo.
echo Uploading cluster scripts...
set CLUSTER_FILES=
for %%f in ("%REPO_ROOT%\cluster\*.sh" "%REPO_ROOT%\cluster\*.sub") do (
    echo   -^> %%~nxf
    set CLUSTER_FILES=!CLUSTER_FILES! "%%f"
)
scp !CLUSTER_FILES! %REMOTE%:%REMOTE_BASE%/cluster/

echo.
echo Setting permissions and finishing...
ssh %REMOTE% "chmod +x %REMOTE_BASE%/cluster/*.sh"

echo.
echo ================================================
echo  Done! Next steps:
echo    ssh %REMOTE%
echo    condor_submit ~/data-science/cluster/train_lstm_ae.sub
echo ================================================
endlocal
