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
curl -fsSL -H "Accept: application/vnd.github+json" -o "%WORK%\kuva.zip" "%URL%" 2>nul
if not errorlevel 1 goto unpack

rem Private repository: use a read-only GitHub token, asked for once.
if exist "%TOKFILE%" goto download_with_token
echo  The repository is private, so the update needs a GitHub access token (one time only).
echo  1. Open https://github.com/settings/personal-access-tokens/new
echo  2. Repository access: Only select repositories, then pick %REPO%
echo  3. Permissions: Contents, Read-only. Then Generate token and copy it.
echo.
set "TOKEN="
echo  The token is kept in %TOKFILE% and only sent to GitHub.
set /p TOKEN=Paste the token here and press Enter: 
if not defined TOKEN goto failed
if not exist "%USERPROFILE%\kuva-data" mkdir "%USERPROFILE%\kuva-data"
> "%TOKFILE%" echo %TOKEN%

:download_with_token
set /p TOKEN=<"%TOKFILE%"
set "AUTH=Authorization: Bearer %TOKEN%"
set "ACCEPT=Accept: application/vnd.github+json"
set "APIVER=X-GitHub-Api-Version: 2022-11-28"

rem Check which GitHub account the token belongs to, and whether it can see the repository.
curl -s -o "%WORK%\user.json" -w "%%{http_code}" -H "%AUTH%" -H "%ACCEPT%" -H "%APIVER%" https://api.github.com/user > "%WORK%\code.txt"
set /p CODE=<"%WORK%\code.txt"
if not "%CODE%"=="200" (
    echo.
    echo  GitHub did not accept the token ^(error %CODE%^). It may be mistyped, expired or revoked.
    goto bad_token
)
set "LOGIN=unknown"
for /f "tokens=2 delims=:," %%A in ('findstr /c:"\"login\"" "%WORK%\user.json"') do if "%LOGIN%"=="unknown" set "LOGIN=%%~A"
set "LOGIN=%LOGIN: =%"
set "LOGIN=%LOGIN:"=%"
curl -s -o nul -w "%%{http_code}" -H "%AUTH%" -H "%ACCEPT%" -H "%APIVER%" "https://api.github.com/repos/%REPO%" > "%WORK%\code.txt"
set /p CODE=<"%WORK%\code.txt"
if not "%CODE%"=="200" (
    echo.
    echo  The token works, but it belongs to the GitHub account "%LOGIN%" and cannot see %REPO%.
    echo  Make the token while signed in to GitHub as the account that owns %REPO%,
    echo  and under "Repository access" choose "Only select repositories" and pick it.
    goto bad_token
)

curl -fsSL -H "%AUTH%" -H "%ACCEPT%" -H "%APIVER%" -o "%WORK%\kuva.zip" "%URL%"
if not errorlevel 1 goto unpack
echo.
echo  The token can see the repository, but the download still failed.
echo  Check that the token has "Contents: Read-only" permission.

:bad_token
echo  The saved token was removed. Run update.bat again to enter a new one.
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
