import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
from PySide6.QtCore import QThread, Signal
from .capture import open_capture
from .framing import LandmarkZoomFilter
from .window_capture import WindowCaptureError
from .vision import VisionAnalyzer
from .scoring import BaselineScorer, EventDetector, FaceTrackingGate

class JobCancelled(Exception):
    pass


class InterruptibleWorker(QThread):
    def checkpoint(self):
        if self.isInterruptionRequested():
            raise JobCancelled()


class CaptureWorker(QThread):
    frame = Signal(object, object)
    measurement = Signal(float, object)
    event = Signal(object)
    status = Signal(str)
    ready = Signal()
    source_failed = Signal(str)
    rate = Signal(float, str)
    def __init__(self, session, clock, region, fps=8, baseline_seconds=30, threshold=2.5, *, analyzer=None):
        super().__init__()
        self.session, self.clock, self.region, self.fps = session, clock, region, fps
        self.preloaded_analyzer = analyzer
        self.scorer = BaselineScorer(baseline_seconds)
        self.tracking = FaceTrackingGate(allow_partial=True)
        self.zoom_filter = LandmarkZoomFilter()
        self.detector = EventDetector(threshold)
        self.stop_event = threading.Event()
        self.reset_event = threading.Event()
        self.last_frame = None
        self.last_snapshot = -10
        self.baseline_saved = False

    def stop(self):
        self.stop_event.set()

    def reset_baseline(self):
        self.reset_event.set()

    def save_event(self, event):
        if not event:
            return
        name = f'event_{event["start"]:010.3f}.jpg'
        if self.last_frame is not None:
            cv2.imwrite(str(self.session.folder / 'frames' / name), self.last_frame)
        event['id'] = self.session.event(event['start'], event['end'], event['peak'], event['details'], f'frames/{name}')
        self.event.emit(event)

    def run(self):
        source = None
        analyzer, self.preloaded_analyzer = self.preloaded_analyzer, None
        pending_samples = []
        pending_snapshots = []
        writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='session-storage')
        write_future = None

        def save_batch(samples, snapshots):
            if samples:
                self.session.save_samples(samples)
            for path, image in snapshots:
                cv2.imwrite(str(path), image)

        def flush_samples(wait=False):
            nonlocal write_future, pending_samples, pending_snapshots
            if write_future is not None:
                # Bound queued samples if storage falls several seconds behind.
                if not wait and not write_future.done() and len(pending_samples) < 32:
                    return
                previous, write_future = write_future, None
                previous.result()
            if pending_samples or pending_snapshots:
                write_future = writer.submit(save_batch, pending_samples, pending_snapshots)
                pending_samples, pending_snapshots = [], []
            if wait and write_future is not None:
                previous, write_future = write_future, None
                previous.result()

        try:
            if analyzer is None:
                self.status.emit('영상 모델 로딩 중')
                analyzer = VisionAnalyzer()
            if self.stop_event.is_set():
                return
            source = open_capture(self.region, analysis=True)
            limit_copy_rate = getattr(source, 'limit_copy_rate', None)
            if limit_copy_rate:
                limit_copy_rate(self.fps)
            if self.clock.paused:
                source.grab()
                if self.stop_event.is_set():
                    return
            self.ready.emit()
            next_frame = time.perf_counter()
            rate_start, frame_count = next_frame, 0
            backend_name = None
            grab_frame = getattr(source, 'grab_live', source.grab)
            waiting_for_frame = False
            model_names = getattr(analyzer, 'model_names', ())
            last_model = None
            zoom_active = False
            last_preview = 0.
            last_slow_log = -30.
            capture_cost = inference_cost = 0.
            while not self.stop_event.is_set():
                if self.clock.paused:
                    flush_samples(wait=True)
                    self.tracking.reset()
                    analyzer.previous_hands = None
                    self.save_event(self.detector.flush(self.clock.elapsed()))
                    time.sleep(.05)
                    next_frame = time.perf_counter()
                    rate_start, frame_count = next_frame, 0
                    capture_cost = inference_cost = 0.
                    continue
                if self.reset_event.is_set():
                    self.save_event(self.detector.flush(self.clock.elapsed()))
                    self.scorer.reset(); self.baseline_saved = False; self.reset_event.clear()
                    self.zoom_filter.reset()
                    self.tracking.reset()
                    analyzer.previous_hands = None
                frame_start = time.perf_counter()
                frame = grab_frame()
                grabbed = time.perf_counter()
                if self.stop_event.is_set():
                    break
                t = self.clock.elapsed()
                if frame is None:
                    if not waiting_for_frame:
                        waiting_for_frame = True
                        self.tracking.reset()
                        self.scorer.history.clear()
                        analyzer.previous_hands = None
                        self.save_event(self.detector.flush(t))
                        flush_samples(wait=True)
                        self.status.emit('선택한 창의 프레임 공급이 멈췄습니다. 영상 재생·창 상태를 확인하세요.')
                        self.rate.emit(0., source.name)
                    self.stop_event.wait(1 / self.fps)
                    next_frame = rate_start = time.perf_counter()
                    frame_count = 0
                    capture_cost = inference_cost = 0.
                    continue
                if waiting_for_frame:
                    waiting_for_frame = False
                    self.status.emit('선택한 창의 영상이 다시 들어와 분석을 재개합니다.')
                if source.name != backend_name:
                    backend_name = source.name
                    self.session.set_meta('capture_backend', backend_name)
                    message = f'화면 캡처 · {backend_name}'
                    if 'window' in self.region:
                        message += f' · {self.region["window"]["title"]}'
                    if source.fallback_reason:
                        message += f' · {source.fallback_reason}'
                    self.session.log(t, message)
                    self.status.emit(message)
                inference_start = time.perf_counter()
                features, quality, points = analyzer.analyze(frame)
                capture_cost += grabbed - frame_start
                inference_cost += time.perf_counter() - inference_start
                if model_names:
                    self.session.set_meta('vision_models', model_names)
                    model_names = ()
                tracking = self.tracking.update(t, quality, analyzer.status_info)
                zoom, background = self.zoom_filter.analyze(
                    t, frame, getattr(analyzer, 'zoom_landmarks', {}), getattr(analyzer, 'face_bounds', None), points)
                if zoom:
                    if not zoom_active:
                        self.save_event(self.detector.flush(t))
                        self.session.log(t, '줌 인·아웃 감지 · 해당 프레임 미검출')
                    tracking, quality, features = 'zoom', 0., {}
                elif tracking == 'tracked':
                    features = self.zoom_filter.align_position(features, self.scorer.reference_value('torso_x'))
                zoom_active = zoom
                scored = self.scorer.add(t, features, quality if tracking == 'tracked' else 0.)
                if tracking != 'tracked':
                    analyzer.previous_hands = None
                    scored['reason'] = ('줌 인·아웃 감지 · 미검출' if zoom else
                                        '얼굴 추적 안정화 중' if tracking == 'reacquiring' else '얼굴 추적 미측정')
                data = {'features': features, 'vision':dict(analyzer.status_info), 'tracking': tracking, **scored}
                pending_samples.append((t, scored['score'], quality, data))
                if t - self.last_snapshot >= 5:
                    path = self.session.folder / 'frames' / f'frame_{t:010.3f}.jpg'
                    pending_snapshots.append((path, frame))
                    self.last_snapshot = t
                if len(pending_samples) >= 8 or t - pending_samples[0][0] >= .75:
                    flush_samples()
                self.last_frame = frame
                preview_time = time.perf_counter()
                if preview_time - last_preview >= .1:
                    self.frame.emit(frame, [*points, *background])
                    last_preview = preview_time
                started = self.scorer.started_at
                baseline_progress = None
                if self.scorer.collecting and not zoom:
                    baseline_progress = (int(t - started) if started is not None else 0,
                                         self.scorer.seconds, self.scorer.samples)
                self.measurement.emit(t, {**data, 'quality': quality, 'baseline_progress': baseline_progress})
                score_model = (scored.get('baseline_revision'), scored.get('score_features'))
                if last_model != score_model:
                    self.save_event(self.detector.flush(t))
                    last_model = score_model
                self.save_event(self.detector.add(t, scored['score'], scored['contributions']))
                if not self.scorer.collecting and self.scorer.revision != self.baseline_saved:
                    history = self.session.meta().get('baseline_history', [])
                    history.append(self.scorer.serialize())
                    self.session.set_meta('baseline_history', history)
                    self.session.set_meta('baseline', self.scorer.serialize())
                    if self.baseline_saved is False:
                        self.status.emit('행동 변화 분석 중')
                    self.baseline_saved = self.scorer.revision
                next_frame += 1/self.fps
                now = time.perf_counter()
                frame_count += 1
                if now - rate_start >= 2.:
                    actual = frame_count / (now - rate_start)
                    self.rate.emit(actual, backend_name)
                    if actual < self.fps * .75 and t - last_slow_log >= 30:
                        self.session.log(t, f'영상 처리 지연 · {actual:.1f}/{self.fps} FPS · '
                                            f'프레임당 캡처 {1000*capture_cost/frame_count:.0f}ms / '
                                            f'영상 추론 {1000*inference_cost/frame_count:.0f}ms')
                        last_slow_log = t
                    rate_start, frame_count = now, 0
                    capture_cost = inference_cost = 0.
                delay = next_frame-now
                if delay > 0:
                    self.stop_event.wait(delay)
                else:
                    next_frame = time.perf_counter()
            flush_samples(wait=True)
            self.save_event(self.detector.flush(self.clock.elapsed()))
            self.session.set_meta('baseline', self.scorer.serialize())
            self.session.index_sharp_changes()
        except Exception as exc:
            self.session.log(self.clock.elapsed(), traceback.format_exc())
            self.status.emit(f'영상 분석 실패: {exc}')
            self.session.set_meta('capture_error', str(exc) or type(exc).__name__)
            if isinstance(exc, WindowCaptureError):
                self.source_failed.emit(str(exc))
        finally:
            try:
                flush_samples(wait=True)
            finally:
                writer.shutdown(wait=True)
                try:
                    if source: source.close()
                finally:
                    if analyzer: analyzer.close()

class VideoModelWorker(InterruptibleWorker):
    def __init__(self):
        super().__init__()
        self.analyzer = None
        self.error = ''

    def run(self):
        try:
            self.analyzer = VisionAnalyzer()
            self.checkpoint()
        except JobCancelled:
            if self.analyzer is not None:
                self.analyzer.close()
                self.analyzer = None
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class ModelSetupWorker(InterruptibleWorker):
    status = Signal(str)
    done = Signal(bool)
    def __init__(self, whisper='base'):
        super().__init__()
        self.whisper = whisper
        self.succeeded = False

    def run(self):
        try:
            from .config import MODEL_DIR, MODEL_URLS
            import urllib.request
            import os
            MODEL_DIR.mkdir(exist_ok=True)
            for name, url in MODEL_URLS.items():
                self.checkpoint()
                path = MODEL_DIR / name
                if path.exists() and path.stat().st_size > 100000:
                    continue
                self.status.emit(f'모델 다운로드: {name}')
                temp = path.with_suffix('.part')
                with urllib.request.urlopen(url, timeout=15) as response, temp.open('wb') as output:
                    while block := response.read(256 * 1024):
                        self.checkpoint()
                        output.write(block)
                self.checkpoint()
                os.replace(temp, path)
            whisper = MODEL_DIR / f'whisper-{self.whisper}'
            if not (whisper / 'model.bin').is_file():
                self.status.emit(f'음성 모델 다운로드: {self.whisper}')
                from faster_whisper.utils import download_model
                download_model(self.whisper, output_dir=str(whisper))
            self.checkpoint()
            from .diarization import prepare_models
            self.status.emit('화자 분리·잡음 제거 모델 확인')
            prepare_models()
            self.checkpoint()
            self.succeeded = True
            self.status.emit('영상·음성 모델 준비 완료')
            self.done.emit(True)
        except JobCancelled:
            return
        except Exception as exc:
            self.status.emit(f'모델 준비 실패: {exc}')
            self.done.emit(False)

class ReportWorker(InterruptibleWorker):
    completed = Signal(str)
    failed = Signal(str)
    notice = Signal(str)
    progress = Signal(str, int, int)
    def __init__(self, session, output):
        super().__init__()
        self.session, self.output = session, output

    def run(self):
        try:
            from .report import generate_report
            def report_progress(stage, done):
                self.checkpoint()
                self.progress.emit(stage, done, 4)
            report_progress('기록 불러오기', 0)
            path = generate_report(self.session, self.output, progress=report_progress)
            self.completed.emit(str(path))
            try:
                self.checkpoint()
                self.progress.emit('세션 기록 내보내기', 3, 4)
                self.session.export(self.checkpoint)
            except OSError:
                self.notice.emit('PDF는 저장했지만 CSV·메타데이터 내보내기에 실패했습니다. 원본 기록은 세션 DB에 보존됩니다.')
            self.progress.emit('PDF 저장 완료', 4, 4)
        except JobCancelled:
            return
        except Exception as exc:
            self.failed.emit(str(exc))

class SpeakerWorker(InterruptibleWorker):
    status = Signal(str)
    progress = Signal(str, int, int)

    def __init__(self, session, speaker_count=0, *, denoise=True, parameters=None):
        super().__init__()
        self.session = session
        self.speaker_count = speaker_count
        self.denoise = denoise
        self.parameters = parameters
        self.error = ''
        self.reviews = 0

    def run(self):
        try:
            from multiprocessing import get_context
            from .diarization import run_speaker_process

            # Whole-audio native/Python conversions and model allocations stay away from the GUI process.
            context = get_context('spawn')
            receiver, sender = context.Pipe(duplex=False)
            process = context.Process(target=run_speaker_process,
                                      args=(self.session.folder, self.speaker_count, self.denoise, self.parameters, sender))
            with receiver, sender:
                process.start()
                sender.close()
                result = None
                try:
                    while result is None:
                        self.checkpoint()
                        try:
                            if not receiver.poll(.25):
                                if not process.is_alive():
                                    break
                                continue
                            kind, payload = receiver.recv()
                        except EOFError:
                            break
                        except OSError as exc:
                            if getattr(exc, 'winerror', None) != 109:
                                raise
                            break
                        if kind == 'progress':
                            self.progress.emit(*payload)
                        elif kind == 'status':
                            self.status.emit(payload)
                        else:
                            result = kind, payload
                    self.checkpoint()
                    process.join()
                    if result and result[0] == 'error':
                        raise RuntimeError(result[1])
                    if process.exitcode or not result:
                        raise RuntimeError(f'화자 분리 작업 프로세스가 중단되었습니다. 종료 코드 {process.exitcode}')
                    self.reviews = result[1]
                finally:
                    if process.is_alive():
                        process.terminate()
                        process.join()
                    process.close()
        except JobCancelled:
            return
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            self.session.log(0, f'화자 분리 실패: {self.error}')


class AdvancedWorker(QThread):
    status = Signal(str)
    completed = Signal()
    def __init__(self, session, mode, token=''):
        super().__init__(); self.session, self.mode, self.token = session, mode, token
    def run(self):
        try:
            import argostranslate.translate
            self.status.emit('설치된 영한 번역 모델로 번역 중')
            langs = argostranslate.translate.get_installed_languages()
            en = next((l for l in langs if l.code == 'en'), None)
            ko = next((l for l in langs if l.code == 'ko'), None)
            if not en or not ko:
                raise RuntimeError('tools/setup_optional.py translate로 영한 모델을 먼저 설치하세요.')
            translator = en.get_translation(ko)
            for row in self.session.rows('transcript'):
                self.session.edit_utterance(row['id'], row['speaker'], row['text'], translator.translate(row['text']))
            self.status.emit('처리 완료 · 보고서를 다시 생성할 수 있습니다.')
        except Exception as exc:
            self.session.log(0, f'{self.mode} 실패: {exc}')
            self.status.emit(f'추가 분석 실패: {exc}')
        self.completed.emit()

class BazeInfoWorker(QThread):
    completed=Signal(object)
    failed=Signal(str)
    def __init__(self):
        super().__init__()
    def run(self):
        try:
            from .baze import BazeClient
            with BazeClient() as client:self.completed.emit(client.connection_info())
        except Exception as exc:
            from .baze import BazeError
            self.failed.emit(str(exc) if isinstance(exc,BazeError) else 'BAZE 모델·잔액 조회에 실패했습니다.')

class FaceCheckWorker(InterruptibleWorker):
    frame=Signal(object, object)
    completed=Signal(object)
    failed=Signal(str)
    def __init__(self, region):
        super().__init__()
        self.region = region
    def run(self):
        source=analyzer=None
        try:
            source=open_capture(self.region);frame=source.grab()
            analyzer = VisionAnalyzer()
            _, _, points = analyzer.analyze(frame)
            self.checkpoint()
            self.frame.emit(frame, points)
            self.completed.emit(dict(analyzer.status_info))
        except JobCancelled:
            return
        except WindowCaptureError as exc:self.failed.emit(str(exc))
        except Exception:self.failed.emit('현재 화면 측정에 실패했습니다. 캡처 영역·모델 파일과 화면 가림을 확인하세요.')
        finally:
            if analyzer:analyzer.close()
            if source:source.close()

class BazeTranslationWorker(InterruptibleWorker):
    status=Signal(str)
    progress=Signal(str, int, int)
    failed=Signal(str)
    def __init__(self,session,rows,model):
        super().__init__();self.session=session;self.rows=rows;self.model=model;self.succeeded=False
    def run(self):
        try:
            from .baze import BazeClient,BazeError
            from .storage import now_iso
            batches=[];current=[];size=0
            for row in self.rows:
                if len(row['text'])>15000:raise BazeError('input_too_large','한 전사 문장이 너무 깁니다. 원문을 수정하거나 구간을 나누세요.')
                if current and (len(current)>=25 or size+len(row['text'])>15000):batches.append(current);current=[];size=0
                current.append(row);size+=len(row['text'])
            if current:batches.append(current)
            runs=[]
            with BazeClient() as client:
                for i,batch in enumerate(batches,1):
                    self.checkpoint()
                    self.status.emit(f'BAZE 한국어 번역 {i}/{len(batches)} · {len(batch)}문장')
                    self.progress.emit(f'{i}번째 묶음 번역 중', i - 1, len(batches))
                    result=client.translate_rows(batch,self.model,allocated_use_confirmed=True,send_confirmed=True)
                    self.checkpoint()
                    live={r['id']:r for r in self.session.rows('transcript')}
                    for row in batch:
                        now=live[row['id']]
                        if now['text']!=row['text'] or now['translation'].strip():continue
                        self.session.edit_utterance(row['id'],now['speaker'],now['text'],result['translations'][row['id']])
                    runs.append({'created_at':now_iso(),'model':result['model'],'requested_model':self.model,
                        'ids':[r['id'] for r in batch],'usage':result['usage']})
                    existing=self.session.meta().get('translation_runs',[])
                    self.session.set_meta('translation_runs',(existing+[runs[-1]])[-100:])
            self.progress.emit('번역 저장 완료', len(batches), len(batches))
            self.session.log(0,f'BAZE 한국어 번역 완료 / 모델 {self.model} / {len(self.rows)}문장')
            self.succeeded=True;self.status.emit('한국어 번역 저장 완료 · 원문과 대조하세요.')
        except JobCancelled:
            return
        except Exception as exc:
            if self.isInterruptionRequested():
                return
            from .baze import BazeError
            message=str(exc) if isinstance(exc,BazeError) else '한국어 번역 또는 저장에 실패했습니다. 원문을 유지합니다.'
            self.session.log(0,message);self.status.emit(message);self.failed.emit(message)

class SpeakerCorrectionWorker(InterruptibleWorker):
    progress = Signal(str, int, int)
    status = Signal(str)

    def __init__(self, session, model):
        super().__init__()
        self.session = session
        self.model = model
        self.error = ''
        self.changed = 0
        self.skipped = False
        self.checked_batches = 0
        self.rejected = 0

    def record_status(self, message):
        self.session.log(0, message)
        self.status.emit(message)

    def run(self):
        from .baze import BazeClient, BazeError
        from .speaker_correction import correction_batches

        try:
            meta = self.session.meta()
            run_id = meta.get('speaker_run_id')
            selected = (meta.get('speaker_diagnostics') or {}).get('selected') or {}
            rows = self.session.rows('transcript')
            reviews = self.session.speaker_reviews()
            roles = selected.get('fixed_roles') or selected.get('known_roles') or selected.get('reference_roles', ())
            batches = list(correction_batches(rows, reviews, self.session.word_timings(), roles))
            if not batches:
                self.skipped = True
                return
            changes, models = [], []
            with BazeClient() as client:
                for index, batch in enumerate(batches):
                    self.checkpoint()
                    self.progress.emit('전사 문맥 대조', index, len(batches))
                    try:
                        result = client.correct_speakers(batch, self.model, allocated_use_confirmed=True, send_confirmed=True)
                    except BazeError as exc:
                        self.error = str(exc)
                        self.record_status(f'AI 화자 교정 {index + 1}/{len(batches)} 묶음 · {exc.code} · {exc}')
                        if exc.code in ('invalid_response', 'invalid_speaker_items', 'speaker_refused', 'speaker_incomplete'):
                            continue
                        break
                    self.checked_batches += 1
                    changes.extend(result['corrections'])
                    models.append(result['model'])
                    if rejected := result['rejected']:
                        self.rejected += sum(rejected.values())
                        details = ', '.join(f'{reason} {count}건' for reason, count in rejected.items())
                        self.record_status(f'AI 화자 교정 {index + 1}/{len(batches)} 묶음 · 제외 {details}')
            self.checkpoint()
            if self.checked_batches:
                self.changed = self.session.apply_speaker_corrections(
                    run_id, {row['id']: row for row in rows}, changes, self.model, list(dict.fromkeys(models)))
                self.progress.emit('교정 결과 저장', len(batches), len(batches))
        except JobCancelled:
            return
        except BazeError as exc:
            self.error = str(exc)
            self.record_status(f'AI 화자 교정 준비 실패 · {exc.code} · {exc}')
        except Exception as exc:
            self.checked_batches = 0
            self.error = f'교정 처리 오류 ({type(exc).__name__})'
            self.record_status(f'AI 화자 교정 실패 · {self.error}')


class BazeReportWorker(InterruptibleWorker):
    status = Signal(str)
    progress = Signal(str, int, int)
    completed = Signal()
    failed = Signal(str)
    def __init__(self,session,data,model):
        super().__init__();self.session,self.data,self.model=session,data,model;self.succeeded=False
    def run(self):
        try:
            from .baze import BazeClient, BazeError
            from .gpt_report import DEFAULT_REVIEW_LIMIT, build_input
            from .storage import now_iso
            import json,uuid,os
            self.progress.emit('전사·관찰 근거 준비', 0, 0)
            try:
                limit = DEFAULT_REVIEW_LIMIT
                if isinstance(self.data, tuple):
                    start, end, limit = self.data
                    data = build_input(self.session, start, end, char_limit=limit)
                else:
                    data = self.data
            except ValueError as exc:
                raise BazeError('invalid_input', str(exc)) from exc
            self.checkpoint()
            self.status.emit('BAZE Gateway 면담 검토 초안 작성 중')
            self.progress.emit('AI 응답 대기', 0, 0)
            with BazeClient() as client:
                record = client.create_draft(data, self.model, allocated_use_confirmed=True,
                                             send_confirmed=True, char_limit=limit)
            self.checkpoint()
            self.progress.emit('검토의견 저장 중', 1, 2)
            record['created_at']=now_iso()
            folder=self.session.folder/'ai_runs';folder.mkdir(exist_ok=True)
            name=f'baze_{uuid.uuid4().hex[:12]}.json'
            record['archive']=f'ai_runs/{name}'
            target=folder/name;temporary=target.with_suffix('.json.part')
            temporary.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(temporary,target)
            self.session.set_meta('ai_draft',record)
            self.session.log(0,f'BAZE 검토 초안 저장 / 모델 {record["model"]} / {record["archive"]}')
            self.status.emit('AI 초안 저장 완료 · 원문과 대조하여 검토하세요.')
            self.succeeded=True
        except JobCancelled:
            return
        except Exception as exc:
            if self.isInterruptionRequested():
                return
            # Never emit a raw exception from credential handling or persistence.
            from .baze import BazeError
            message=str(exc) if isinstance(exc,BazeError) else 'BAZE 초안 처리 또는 저장에 실패했습니다.'
            self.session.log(0,message);self.status.emit(message);self.failed.emit(message)
