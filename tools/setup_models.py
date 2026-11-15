import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from interview_app.config import MODEL_DIR, MODEL_URLS, DEFAULT_WHISPER_MODEL

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--whisper',default=DEFAULT_WHISPER_MODEL,choices=['tiny','base','small']);args=parser.parse_args()
    import urllib.request
    MODEL_DIR.mkdir(exist_ok=True)
    for name,url in MODEL_URLS.items():
        path=MODEL_DIR/name
        if not path.exists():
            print('Downloading',name,flush=True)
            part=path.with_suffix('.part');urllib.request.urlretrieve(url,part);part.replace(path)
    from faster_whisper.utils import download_model
    from interview_app.diarization import prepare_models
    prepare_models()
    print('Downloading whisper',args.whisper,flush=True)
    download_model(args.whisper,output_dir=str(MODEL_DIR/f'whisper-{args.whisper}'))
    manifest={name:{'source':url,'sha256':hashlib.sha256((MODEL_DIR/name).read_bytes()).hexdigest()} for name,url in MODEL_URLS.items()}
    (MODEL_DIR/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Models ready:',MODEL_DIR,flush=True)
if __name__=='__main__':main()
