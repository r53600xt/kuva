@echo off
setlocal
rem Run from a temporary copy, because this file is itself replaced by the update.
if /i not "%~1"=="--from-temp" (
    copy /y "%~f0" "%TEMP%\kuva-update-runner.bat" >nul
    "%TEMP%\kuva-update-runner.bat" --from-temp "%~dp0"
    exit /b
)
cd /d "%~2"
title Kuva update

set "REPO=r53600xt/kuva"
set "BRANCH=main"
if exist "branch.txt" set /p BRANCH=<"branch.txt"
set "TOKFILE=%USERPROFILE%\kuva-data\github-token.txt"
set "WORK=%TEMP%\kuva-update"

echo.
echo  Updating Kuva from the "%BRANCH%" version on GitHub.
echo  Your crawled images, index and settings are in %USERPROFILE%\kuva-data and are not touched.
echo.

if exist "%WORK%" rd /s /q "%WORK%"
mkdir "%WORK%"
set "URL=https://api.github.com/repos/%REPO%/zipball/%BRANCH%"

rem Public repository: no sign-in needed.
curl -fsSL -o "%WORK%\kuva.zip" "%URL%" 2>nul
if not errorlevel 1 goto unpack

rem Private repository: use a read-only GitHub token, asked for once.
if exist "%TOKFILE%" goto download_with_token
echo  The repository is private, so the update needs a GitHub access token (one time only).
echo  1. Open https://github.com/settings/personal-access-tokens/new
echo  2. Repository access: Only select repositories, then pick %REPO%
echo  3. Permissions: Contents, Read-only. Then Generate token and copy it.
echo.
set "TOKEN="
set /p TOKEN=Paste the token here and press Enter: 
if not defined TOKEN goto failed
if not exist "%USERPROFILE%\kuva-data" mkdir "%USERPROFILE%\kuva-data"
> "%TOKFILE%" echo %TOKEN%

:download_with_token
set /p TOKEN=<"%TOKFILE%"
curl -fsSL -H "Authorization: Bearer %TOKEN%" -o "%WORK%\kuva.zip" "%URL%"
if not errorlevel 1 goto unpack
echo.
echo  The download failed. The saved token may be wrong or expired, so it was removed.
echo  Run update.bat again to enter a new one.
del "%TOKFILE%" >nul 2>nul
goto failed

:unpack
tar -xf "%WORK%\kuva.zip" -C "%WORK%"
if errorlevel 1 goto failed
set "SRC="
for /d %%D in ("%WORK%\*") do set "SRC=%%D"
if not defined SRC goto failed
robocopy "%SRC%" "%CD%" /E /XD .venv /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto failed
rd /s /q "%WORK%"

echo  Update finished. Double-click start.bat to run the new version;
echo  it installs any new parts the update needs by itself.
goto end

:failed
echo.
echo  The update did not finish. Copy the messages above and send them to Claude.

:end
echo.
pause
