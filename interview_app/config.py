from pathlib import Path
import json
import sys
import os

ROOT = Path(sys.executable).parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent.parent
RESOURCE_ROOT = Path(getattr(sys, '_MEIPASS', ROOT))
MODEL_DIR = ROOT / 'models'
SESSION_DIR = ROOT / 'sessions'
DEFAULT_WHISPER_MODEL = 'small'
# Keep model/library caches inside the project, including on restricted Windows accounts.
for name, folder in [('MPLCONFIGDIR', 'matplotlib'), ('NUMBA_CACHE_DIR', 'numba')]:
    os.environ.setdefault(name, str(ROOT / 'tmp' / folder))
MODEL_URLS = {
    'face_detection_yunet_2023mar.onnx': 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx',
    'face_landmarker.task': 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
    'pose_landmarker_lite.task': 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
    'hand_landmarker.task': 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
}

def load_template():
    local = ROOT / 'templates' / 'report.json'
    path = local if local.exists() else RESOURCE_ROOT / 'templates' / 'report.json'
    return json.loads(path.read_text(encoding='utf-8'))

def timestamp(seconds):
    seconds = max(0, int(seconds or 0))
    return f'{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}'

def minute_timestamp(seconds, *, decimals=2):
    scale = 10 ** decimals
    value = max(0, round(seconds * scale))
    minutes, remainder = divmod(value, 60 * scale)
    seconds, fraction = divmod(remainder, scale)
    return f'{minutes:02}:{seconds:02}.{fraction:0{decimals}d}'

def parse_timestamp(value):
    parts = value.strip().split(':')
    if len(parts) not in (1, 2, 3):
        raise ValueError('초 또는 HH:MM:SS 형식으로 입력하세요.')
    result = 0.0
    for index, part in enumerate(parts):
        n = float(part)
        if not __import__('math').isfinite(n) or n < 0 or n >= 60 and index > 0:
            raise ValueError('시간 형식을 확인하세요.')
        result = result * 60 + n
    return result
