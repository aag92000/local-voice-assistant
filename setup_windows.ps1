# One-time setup on Windows. Run from the project folder in PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
#
# Prerequisites (install first):
#   - Python 3.10-3.13 (64-bit) from python.org - tick "Add python.exe to PATH"
#   - Ollama for Windows from https://ollama.com/download

$ErrorActionPreference = "Stop"

Write-Host "1/4  Creating virtual environment (.venv)"
python -m venv .venv
if (-not (Test-Path .\.venv\Scripts\python.exe)) { throw "Could not create .venv - check that 'python --version' works (3.10 to 3.13)." }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip

Write-Host "2/4  Installing the project and its dependencies"
& .\.venv\Scripts\python.exe -m pip install -e ".[server,vision,analysis,dev]"

Write-Host "3/4  Downloading the Piper voice (British English, 'alba')"
& .\.venv\Scripts\python.exe -m piper_tts.download_voices en_GB-alba-medium --download-dir voices

Write-Host "4/4  Pulling the language model through Ollama"
ollama pull llama3.2:3b

Write-Host ""
Write-Host "Done. Activate the environment and try it:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  python -m voice_assistant --text     # typed test first"
Write-Host "  python -m voice_assistant            # then talk to it"
