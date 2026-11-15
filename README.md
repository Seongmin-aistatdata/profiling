# 수사면담 분석 스튜디오

Windows에서 선택한 창의 영상과 재생음을 기록하고, 관찰 구간과 시간대별 전사를 검토하는 프로그램입니다. 로컬 영상 분석, Whisper 전사, sherpa-onnx 화자 분리, PDF 내보내기를 지원합니다.

## 설치 및 실행

1. Windows에 Python 3.12(64비트)를 설치하고 PowerShell에서 `py -3.12 --version`으로 확인합니다.
2. 저장소를 내려받아 경로에 한글 등 비ASCII 문자가 없는 폴더에 둡니다. 일부 영상 라이브러리가 비ASCII 경로에서 모델과 이미지 파일을 열지 못합니다.
3. 프로젝트 폴더에서 `./install.ps1`을 실행합니다. 최초 설치와 모델 다운로드에 인터넷이 필요합니다. NVIDIA CUDA 전사 라이브러리가 필요하면 `./install.ps1 -Cuda`를 실행합니다.
4. `start.bat`을 엽니다. 프로그램의 **튜토리얼 열기**에서 영상 선택부터 보고서 생성까지의 순서를 볼 수 있습니다. 실데이터 없이 화면을 확인하려면 `demo.bat`을 엽니다.

모델 다운로드가 중단되면 앱의 **영상·음성 모델 준비**에서 다시 시도할 수 있습니다.

## AI 기능 설정

AI 번역, 화자 교정, 검토의견에 사용하는 BAZE Gateway 기능은 기관이 발급한 키가 필요합니다. 환경 변수 `BAZE_API_KEY`에 설정하거나, `.env.example`을 `.env`로 복사해 빈 값에 키를 입력합니다.

AI 기능을 실행하면 요청에 필요한 전사와 관찰 일부가 외부 서비스로 전송됩니다. 스튜디오에서 전송 내용을 확인한 후 해당 기능을 실행하세요.

## 테스트 및 EXE 빌드

```powershell
./.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
$env:QT_QPA_PLATFORM = 'offscreen'
./.venv/Scripts/python.exe -m pytest -q
./build.ps1
```

빌드 결과는 `dist/InterviewStudio2/`에 생성됩니다. EXE는 해당 폴더 전체와 함께 실행하며, 최초 사용 시 **영상·음성 모델 준비**로 모델을 내려받습니다.

작업 중 생성되는 세션, 모델, 로그, 개인 설정은 각각 프로그램 폴더의 로컬 파일에 저장됩니다.
