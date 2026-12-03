@echo off
rem Update Sports Helpers to the latest version on main, then start it with start.bat.
cd /d "%~dp0"
where git >nul 2>nul || (echo Git is needed to update: https://git-scm.com/download/win & pause & exit /b 1)
for /f %%i in ('git status --porcelain') do (
  echo You have local changes in this folder. Commit or stash them first, then run update.bat again.
  git status --short
  pause
  exit /b 1
)
echo Fetching the latest version ...
git fetch origin main || (echo Could not reach GitHub. Check the internet connection. & pause & exit /b 1)
git checkout main || (pause & exit /b 1)
git pull --ff-only origin main || (pause & exit /b 1)
echo.
echo Updated. Now on:
git log -1 --format="  %%h %%cd  %%s" --date=short
echo Start the app with start.bat.
pause
