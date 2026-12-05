@echo off
chcp 65001 >nul
title Panel de la sala de toma de muestras
cd /d "%~dp0"

rem Busca Python: primero el lanzador "py", despues "python", despues la carpeta donde lo deja winget.
set "PY="
py -3 --version >nul 2>nul && set "PY=py -3"
if not defined PY (python --version >nul 2>nul && set "PY=python")
if not defined PY (if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"")
if not defined PY goto sin_python

:revisar_version
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 goto version_vieja

if exist ".venv\Scripts\python.exe" goto abrir

echo.
echo ============================================================
echo  PRIMERA VEZ: se instalan las librerias del panel.
echo  Tarda entre 2 y 10 minutos y necesita internet.
echo  NO cierres esta ventana. Las siguientes veces abre altiro.
echo ============================================================
echo.
%PY% -m venv .venv
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto error_instalar

:abrir
if not exist "datos\poc.db" (
    echo.
    echo No esta la base de datos: se va a crear. Tarda unos 15 minutos.
    ".venv\Scripts\python.exe" -m poc.preparar
)
echo.
echo ============================================================
echo  Abriendo el panel en el navegador: http://localhost:8501
echo  Si el navegador no se abre solo, copia esa direccion.
echo  Para cerrar el panel, cierra ESTA ventana negra.
echo ============================================================
echo.
rem Sin esto, Streamlit pide un correo la primera vez.
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    mkdir "%USERPROFILE%\.streamlit" >nul 2>nul
    > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
    >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless false --server.address localhost
pause
exit /b

:sin_python
echo.
echo ============================================================
echo  No se encontro Python en este computador.
echo ============================================================
winget --version >nul 2>nul
if errorlevel 1 goto python_manual
echo.
echo Se puede instalar automaticamente. Tarda unos minutos.
echo Si Windows pregunta si quieres permitir cambios, responde Si.
echo.
choice /c SN /m "Instalar Python ahora"
if errorlevel 2 goto python_manual
winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
    echo.
    echo Python quedo instalado. Sigo con el panel...
    goto revisar_version
)
goto python_manual

:python_manual
echo.
echo Instala Python a mano:
echo  1. Se abrira la pagina https://www.python.org/downloads/
echo  2. Aprieta el boton amarillo "Download Python".
echo  3. Abre el archivo descargado.
echo  4. En la primera pantalla MARCA la casilla "Add python.exe to PATH".
echo  5. Aprieta "Install Now" y espera a que diga "Setup was successful".
echo  6. Vuelve a abrir este archivo con doble clic.
start "" https://www.python.org/downloads/
pause
exit /b

:version_vieja
echo.
echo Tu Python es muy antiguo: el panel necesita la version 3.11 o superior.
echo Instala la ultima desde https://www.python.org/downloads/
echo y vuelve a abrir este archivo.
start "" https://www.python.org/downloads/
pause
exit /b

:error_instalar
rmdir /s /q .venv >nul 2>nul
:error
echo.
echo ============================================================
echo  Algo fallo en la instalacion.
echo  Revisa que tengas internet y vuelve a abrir este archivo.
echo  Si se repite, saca una foto de esta ventana y mandasela al grupo.
echo ============================================================
pause
exit /b
