@echo off
cd /d "%~dp0"

set "PY=%LocalAppData%\Programs\Python\Python314\python.exe"
if not exist "%PY%" set "PY=python"

if not exist "venv\Scripts\python.exe" (
    echo venv ban raha hai...
    "%PY%" -m venv venv || goto :error
)

echo Packages install ho rahe hain, thora time lagega...
venv\Scripts\python.exe -m pip install --upgrade pip || goto :error
venv\Scripts\python.exe -m pip install --upgrade ultralytics pillow dill || goto :error

for %%F in (server.py best.pt index.html) do (
    if not exist "%%F" (
        echo %%F is folder mein nahi hai. Usay yahan rakh kar dobara chalayein.
        goto :error
    )
)

venv\Scripts\python.exe server.py
pause
exit /b 0

:error
echo Masla aaya hai, upar wala message dekhein.
pause
exit /b 1
