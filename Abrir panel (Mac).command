#!/bin/bash
# Panel de la sala de toma de muestras: doble clic para abrirlo en un Mac.
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "No se encontró Python. Instálalo desde https://www.python.org/downloads/ y vuelve a abrir este archivo."
  open "https://www.python.org/downloads/"
  read -p "Presiona Enter para cerrar."
  exit 1
fi
if ! python3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"; then
  echo "Tu Python es muy antiguo: el panel necesita la versión 3.11 o superior."
  echo "Instala la última desde https://www.python.org/downloads/ y vuelve a abrir este archivo."
  open "https://www.python.org/downloads/"
  read -p "Presiona Enter para cerrar."
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "============================================================"
  echo " PRIMERA VEZ: se instalan las librerías del panel."
  echo " Tarda entre 2 y 10 minutos y necesita internet."
  echo " NO cierres esta ventana. Las siguientes veces abre altiro."
  echo "============================================================"
  python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip --quiet \
    && .venv/bin/python -m pip install -r requirements.txt || {
      rm -rf .venv
      echo "Algo falló en la instalación. Revisa que tengas internet y vuelve a intentar."
      read -p "Presiona Enter para cerrar."
      exit 1
    }
fi

if [ ! -f datos/poc.db ]; then
  echo "No está la base de datos: se va a crear (unos 15 minutos)."
  .venv/bin/python -m poc.preparar
fi

# Sin esto, Streamlit pide un correo la primera vez.
mkdir -p ~/.streamlit
[ -f ~/.streamlit/credentials.toml ] || printf '[general]\nemail = ""\n' > ~/.streamlit/credentials.toml

echo "============================================================"
echo " Abriendo el panel en el navegador: http://localhost:8501"
echo " Para cerrar el panel, cierra ESTA ventana."
echo "============================================================"
.venv/bin/python -m streamlit run app.py --server.headless false --server.address localhost
