"""Checks real inference engines, including DLLs in the packaged EXE."""
import json
import time
import traceback
from pathlib import Path

def verify_baze_runtime():
    """Exercise packaged SDK/TLS dependencies without a real key or network."""
    import httpx
    from .baze import BazeClient,BASE_URL,DEFAULT_MODEL
    paths=[]
    data={'range':{'start':0,'end':10},'transcript':[{'id':1,'start':1,'end':2,'speaker':'unassigned','text':'Synthetic check.','translation':''}],'events':[]}
    def handler(request):
        paths.append(str(request.url))
        if request.url.path.endswith('/models/'):
            return httpx.Response(200,json={'data':[{'id':DEFAULT_MODEL,'type':'llm'}]})
        if request.url.path.endswith('/credits/'):
            return httpx.Response(200,json={'object':'credit_balance','monthly_allocated':{'remaining':1},
                'org_granted':{'remaining':0},'purchased':{'remaining':0},'total':{'remaining':1}})
        payload=json.loads(request.content)
        assert payload['model']==DEFAULT_MODEL
        draft={'observations':[{'text':'Synthetic runtime check.','transcript_ids':[1],'event_ids':[]}],
            'followup_questions':[],'limitations':['Mock response; no account access tested.'],
            'profiler_opinion':{'summary':{'text':'Synthetic review.','transcript_ids':[1],'event_ids':[]},
                'investigative_significance':{'text':'Source review.','transcript_ids':[1],'event_ids':[]},'recommendations':[]}}
        return httpx.Response(200,json={'id':'mock-runtime','object':'chat.completion','created':1,'model':DEFAULT_MODEL,
            'choices':[{'index':0,'finish_reason':'stop','message':{'role':'assistant','content':json.dumps(draft)}}]})
    with BazeClient('test-runtime-key-not-a-real-key',httpx.MockTransport(handler)) as client:
        record=client.create_draft(data,DEFAULT_MODEL,allocated_use_confirmed=True,send_confirmed=True)
    assert paths==[BASE_URL+'/models/?type=llm',BASE_URL+'/credits/',BASE_URL+'/chat/completions/']
    return {'mode':'mock_transport_no_network','account_verified':False,'selected_model':record['requested_model'],'endpoints':paths}


def verify_runtime(fixtures, device='cpu'):
    fixtures = Path(fixtures)
    result = {'ok': False, 'device': device}
    try:
        import cv2
        import ctranslate2
        from .config import MODEL_DIR, DEFAULT_WHISPER_MODEL
        from .vision import VisionAnalyzer
        from .audio import devices
        from faster_whisper import WhisperModel
        result['gpu_devices'] = ctranslate2.get_cuda_device_count()
        analyzer = VisionAnalyzer()
        try:
            frame = cv2.imread(str(fixtures / 'portrait_clean.jpg'))
            if frame is None:
                raise FileNotFoundError('portrait_clean.jpg test fixture is missing')
            t = time.perf_counter()
            features, quality, _ = analyzer.analyze(frame)
            result['vision'] = {'quality': quality, 'feature_count': len(features), 'seconds': time.perf_counter()-t}
            assert quality == 1 and len(features) >= 5, result['vision']
            import numpy as np
            _,blank_quality,_=analyzer.analyze(np.zeros_like(frame))
            assert blank_quality==0 and not analyzer.status_info['face_detected']
            result['blank_frame_rejected']=True
        finally:
            analyzer.close()
        model = WhisperModel(str(MODEL_DIR/f'whisper-{DEFAULT_WHISPER_MODEL}'), device=device, compute_type='int8', cpu_threads=4)
        t = time.perf_counter()
        segments, _ = model.transcribe(str(fixtures/'speech.wav'), language='en', vad_filter=True)
        result['transcript'] = ' '.join(s.text.strip() for s in segments)
        result['asr_seconds'] = time.perf_counter()-t
        assert 'happened' in result['transcript'].lower() and 'phone' in result['transcript'].lower(), result['transcript']
        result['loopback_devices'] = devices()
        assert result['loopback_devices'], 'No WASAPI loopback device found'
        result['baze_mock'] = verify_baze_runtime()
        result['ok'] = True
    except Exception:
        result['error'] = traceback.format_exc()
        raise
    finally:
        (fixtures/f'runtime_{device}.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    return result
