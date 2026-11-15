param([switch]$Cuda)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    throw 'Install Python 3.12 (64-bit) with the py launcher first.'
}
py -3.12 -m venv '.venv'
if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed. Check py -3.12 --version.' }
& '.\.venv\Scripts\python.exe' -m pip install --index-url https://pypi.org/simple -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
# opencv-contrib-python already supplies cv2 for the Windows capture wrapper.
& '.\.venv\Scripts\python.exe' -m pip install --index-url https://pypi.org/simple --no-deps --only-binary=:all: 'windows-capture==2.0.1'
if ($LASTEXITCODE -ne 0) { throw 'Windows capture dependency installation failed.' }
if ($Cuda) {
    & '.\.venv\Scripts\python.exe' -m pip install --index-url https://pypi.org/simple 'nvidia-cublas-cu12>=12.4,<13' 'nvidia-cudnn-cu12>=9,<10'
    if ($LASTEXITCODE -ne 0) { throw 'NVIDIA CUDA libraries could not be installed.' }
}
& '.\.venv\Scripts\python.exe' tools/setup_models.py
if ($LASTEXITCODE -ne 0) { throw 'Model setup failed. Retry with the model preparation button.' }
Write-Host 'Ready. Double-click start.bat.'
