$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:MPLCONFIGDIR = "$PSScriptRoot\tmp\matplotlib"
$env:PYINSTALLER_CONFIG_DIR = "$PSScriptRoot\tmp\pyinstaller"
$stagingRoot = "$PSScriptRoot\tmp\release-build"
$stagingApp = Join-Path $stagingRoot 'InterviewStudio2'
# Build separately to preserve user files beside an existing executable.
& '.\.venv\Scripts\python.exe' -m PyInstaller --noconfirm --clean --windowed --onedir --name InterviewStudio2 `
    --distpath $stagingRoot --workpath "$PSScriptRoot\tmp\pyinstaller-work" --specpath "$PSScriptRoot\tmp\pyinstaller-spec" `
    --collect-all mediapipe --collect-all faster_whisper --collect-all ctranslate2 --collect-all onnxruntime `
    --collect-all librosa --collect-all pyqtgraph --collect-all sherpa_onnx `
    --add-data "$PSScriptRoot\templates;templates" --add-data "$PSScriptRoot\datasets\catalog.json;datasets" "$PSScriptRoot\main.py"
if ($LASTEXITCODE -ne 0) { throw 'Build failed.' }
Copy-Item -LiteralPath 'README.md', '.env.example' -Destination $stagingApp -Force
New-Item -ItemType Directory -Path 'dist' -Force | Out-Null
Copy-Item -LiteralPath $stagingApp -Destination 'dist' -Recurse -Force
Write-Host 'Built dist\InterviewStudio2\InterviewStudio2.exe'
