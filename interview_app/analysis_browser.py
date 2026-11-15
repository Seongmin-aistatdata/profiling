"""Start a dedicated Edge profile for video that keeps rendering when covered."""
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit


def open_analysis_browser(url, *, executable=None, profile=None):
    if sys.platform != 'win32':
        raise RuntimeError('분석용 Edge는 Windows에서 사용할 수 있습니다.')
    if executable is None:
        candidates = [
            Path(os.environ[key]) / 'Microsoft' / 'Edge' / 'Application' / 'msedge.exe'
            for key in ('ProgramFiles(x86)', 'ProgramFiles', 'LOCALAPPDATA')
            if os.environ.get(key)
        ]
        executable = next((path for path in candidates if path.is_file()), None)
        if executable is None:
            raise FileNotFoundError('Microsoft Edge 실행 파일을 찾을 수 없습니다.')
    if profile is None:
        profile = Path(os.environ['LOCALAPPDATA']) / 'InterviewStudio2' / 'AnalysisEdge'
    url = url.strip() or 'https://www.youtube.com/'
    local = Path(url)
    if local.is_absolute() and local.is_file():
        url = local.resolve().as_uri()
    parsed = urlsplit(url)
    if parsed.scheme not in ('https', 'http', 'file') or (parsed.scheme != 'file' and not parsed.hostname):
        raise ValueError('영상 출처에 웹 주소나 로컬 영상 파일을 입력하세요.')

    return subprocess.Popen([
        str(executable), f'--user-data-dir={profile}', '--no-first-run',
        '--no-default-browser-check', '--disable-background-mode',
        '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding',
        '--disable-features=CalculateNativeWinOcclusion', '--new-window', url,
    ])
