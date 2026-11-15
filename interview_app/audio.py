import os
import queue
import sys
import threading
import time
import wave
from pathlib import Path
import numpy as np
from math import gcd, isfinite
from PySide6.QtCore import QThread, Signal
from .config import MODEL_DIR, DEFAULT_WHISPER_MODEL

def devices():
    try:
        import pyaudiowpatch as pyaudio
        with pyaudio.PyAudio() as p:
            try:
                default_index = p.get_default_wasapi_loopback()['index']
            except Exception:
                default_index = None
            return [{'index': d['index'], 'name': d['name'], 'rate': int(d['defaultSampleRate']),
                     'channels': int(d['maxInputChannels']), 'default': d['index'] == default_index}
                    for d in p.get_loopback_device_info_generator() if d['maxInputChannels'] > 0]
    except Exception:
        return []


def resolve_loopback(audio, selection):
    """Resolve the selected endpoint in the same PortAudio instance that opens it."""
    if isinstance(selection, dict) and selection.get('default'):
        try:
            device = audio.get_default_wasapi_loopback()
            if device.get('isLoopbackDevice') and device['maxInputChannels'] > 0:
                return device
        except (OSError, LookupError):
            pass
    for device in audio.get_loopback_device_info_generator():
        if device['maxInputChannels'] <= 0:
            continue
        if isinstance(selection, dict):
            if device['name'] == selection.get('name'):
                return device
        elif device['index'] == selection:
            return device
    raise ValueError('선택한 PC 재생음 장치를 사용할 수 없습니다. 분석 설정에서 장치를 새로고침하세요.')

def audio_features(mono, rate):
    rms = float(np.sqrt(np.mean(mono.astype(float)**2))) if len(mono) else 0.0
    result = {'rms': rms}
    if rms > .006 and len(mono) > rate // 10:
        try:
            import librosa
            x = mono.astype(np.float32)
            if rate != 16000:
                from scipy.signal import resample_poly
                factor = gcd(rate, 16000)
                x = resample_poly(x,16000//factor,rate//factor).astype(np.float32)
            pitch = librosa.yin(x, fmin=65, fmax=450, sr=16000,
                                frame_length=1024, hop_length=512)
            if len(pitch):
                result['pitch'] = float(np.median(pitch))
                result['pitch_variation'] = float(np.std(pitch))
        except Exception:
            pass
    return result

class AudioPacketClock:
    # Advance contiguous packets by sample count on the capture timeline.
    def __init__(self):
        self.epoch = None
        self.end = 0.
        self.adc_end = None

    def position(self, observed, epoch, adc, duration, discontinuity):
        same_take = self.epoch == epoch
        has_device_delta = adc is not None and self.adc_end is not None and same_take
        measured_gap = adc - self.adc_end if has_device_delta else 0.
        split = not same_take or discontinuity or measured_gap > .15
        if not same_take or discontinuity and not has_device_delta:
            start = max(self.end, observed)
        elif split:
            start = self.end + max(0., measured_gap)
        else:
            start = self.end
        self.end = start + duration
        self.epoch = epoch
        self.adc_end = adc + duration if adc is not None else None
        return start, split


class AudioRecorder(QThread):
    status = Signal(str)
    ready = Signal()
    chunk = Signal(str, float, float)
    recording_status = Signal(bool, float)
    pause_saved = Signal()

    def __init__(self, session, clock, device_index, chunk_seconds=8, *, process_pid=None):
        super().__init__()
        self.session, self.clock, self.device_index = session, clock, device_index
        self.chunk_seconds = chunk_seconds
        self.process_pid = process_pid
        self.flush_requested = threading.Event()
        self.stop_event = threading.Event()

    def stop(self):
        self.stop_event.set()

    def run(self):
        try:
            import pyaudiowpatch as pyaudio
            if self.process_pid is None:
                audio = pyaudio.PyAudio()
            else:
                from .process_audio import ProcessLoopback
                audio = ProcessLoopback(self.process_pid)
            with audio as p:
                if self.process_pid is None:
                    d = resolve_loopback(p, self.device_index)
                else:
                    d = dict(index=None, defaultSampleRate=p.sample_rate, maxInputChannels=p.channels,
                             name=f'선택 앱 재생음 · PID {self.process_pid}')
                rate, channels = int(d['defaultSampleRate']), int(d['maxInputChannels'])
                packets = queue.Queue(maxsize=128)
                packet_lock = threading.Lock()
                dropped = host_overflows = 0
                pending_gap = False

                def callback(data, frame_count, time_info, status_flags):
                    with packet_lock:
                        return enqueue(data, frame_count, time_info, status_flags)

                def enqueue(data, frame_count, time_info, status_flags):
                    nonlocal dropped, host_overflows, pending_gap
                    if self.stop_event.is_set():
                        return None, pyaudio.paComplete
                    position = self.clock.audio_position()
                    if position is not None:
                        elapsed, epoch = position
                        adc = time_info.get('input_buffer_adc_time', 0.)
                        current = time_info.get('current_time', 0.)
                        valid = isfinite(adc) and isfinite(current) and adc > 0. and 0 <= current - adc < 1.
                        delay = current - adc if valid else frame_count / rate
                        overflow = bool(status_flags & pyaudio.paInputOverflow)
                        host_overflows += overflow
                        pending_gap |= overflow
                        try:
                            packets.put_nowait((data, max(0., elapsed - delay), epoch, adc if valid else None, pending_gap))
                            pending_gap = False
                        except queue.Full:
                            dropped += 1
                            pending_gap = True
                    return None, pyaudio.paContinue
                # Blocking read() can wait indefinitely when WASAPI playback is silent.
                # A callback and timed queue let pause/stop finish even with no sound.
                stream = p.open(format=pyaudio.paInt16, channels=channels, rate=rate,
                                input=True, input_device_index=d['index'], frames_per_buffer=4096,
                                stream_callback=callback, start=False)
                buffers, count, start, index = [], 0, self.clock.elapsed(), 0
                last_recording_status = 0.
                heard_sound = False
                timing = AudioPacketClock()

                def flush():
                    nonlocal buffers, count, index
                    if count == 0:
                        return
                    path = self.session.folder / 'audio' / f'{index:06}.wav'
                    temporary = path.with_suffix('.part')
                    with wave.open(str(temporary), 'wb') as f:
                        f.setnchannels(channels); f.setsampwidth(2); f.setframerate(rate)
                        f.writeframes(b''.join(buffers))
                    temporary.replace(path)
                    self.chunk.emit(str(path), start, count / rate)
                    index += 1; buffers = []; count = 0

                def consume(data, observed, epoch, adc, discontinuity):
                    nonlocal count, start, last_recording_status, heard_sound
                    frames = len(data) // (2 * channels)
                    packet_start, split = timing.position(observed, epoch, adc, frames / rate, discontinuity)
                    if split:
                        flush()
                    if not count:
                        start = packet_start
                    buffers.append(data)
                    count += frames
                    now = time.monotonic()
                    if now - last_recording_status >= .25:
                        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                        audible = np.mean(samples**2) > .0005**2
                        self.recording_status.emit(bool(audible), count / rate)
                        last_recording_status = now
                        if not heard_sound and audible:
                            heard_sound = True
                            self.status.emit('PC 재생음 수집 중 · ' + d['name'])
                    if count >= self.chunk_seconds * rate:
                        flush()

                try:
                    self.session.set_meta('audio_endpoint', d['name'])
                    if not self.stop_event.is_set():
                        stream.start_stream()
                        self.status.emit('PC 재생음 대기 · ' + d['name'])
                        self.ready.emit()
                    poll = getattr(stream, 'poll', None)
                    timeout = .015 if poll else .1
                    while not self.stop_event.is_set():
                        if poll:
                            poll()
                        if self.flush_requested.is_set():
                            # Pausing closes the capture epoch before the queued packets are drained.
                            with packet_lock:
                                while not packets.empty():
                                    consume(*packets.get_nowait())
                            flush()
                            self.flush_requested.clear()
                            self.pause_saved.emit()
                        try:
                            consume(*packets.get(timeout=timeout))
                        except queue.Empty:
                            if self.clock.paused:
                                flush()
                            if not stream.is_active() and not self.stop_event.is_set():
                                raise RuntimeError('재생음 스트림이 종료되었습니다. 재생 장치를 확인하세요.')
                    if stream.is_active():
                        stream.stop_stream()
                    if dropped or host_overflows:
                        self.session.log(self.clock.elapsed(),
                                         f'오디오 패킷 누락 {dropped}개 · WASAPI 오버플로 {host_overflows}회')
                finally:
                    try:
                        stream.close()
                    finally:
                        while not packets.empty():
                            consume(*packets.get_nowait())
                        flush()
        except Exception as exc:
            hint = ' · 분석 설정에서 장치 전체 재생음으로 변경할 수 있습니다.' if self.process_pid else ''
            self.status.emit(f'오디오 수집 실패: {exc}{hint}')
            self.session.log(self.clock.elapsed(), f'오디오 수집 실패: {exc}{hint}')
            self.session.set_meta('audio_capture_error', str(exc))

_CUDA_DLL_DIRECTORIES = []

def whisper_device(preference):
    if preference == 'cpu':
        return 'cpu'
    if sys.platform == 'win32' and not _CUDA_DLL_DIRECTORIES:
        # Wheels keep native libraries in nvidia/<component>/bin.
        import site
        for root in site.getsitepackages():
            for folder in (Path(root) / 'nvidia').glob('*/bin'):
                _CUDA_DLL_DIRECTORIES.append(os.add_dll_directory(str(folder)))
                os.environ['PATH'] = str(folder) + os.pathsep + os.environ.get('PATH', '')
    if preference == 'cuda':
        return 'cuda'
    import ctranslate2
    try:
        return 'cuda' if ctranslate2.get_cuda_device_count() else 'cpu'
    except RuntimeError:
        return 'cpu'


class Transcriber(QThread):
    status = Signal(str)
    utterance = Signal(float, float, str)
    progress = Signal(int)
    def __init__(self, session, model=DEFAULT_WHISPER_MODEL, language='en', device='cpu'):
        super().__init__()
        self.session, self.model_name, self.language, self.device = session, model, language, device
        self.jobs = queue.Queue()
        self.stop_event = threading.Event()
        self.finish_requested = threading.Event()
        self.loaded = False
        self.processed = 0

    def submit(self, path, start, duration):
        self.jobs.put((path, start, duration))

    def finish(self):
        self.finish_requested.set()

    def cancel(self):
        self.stop_event.set()

    def run(self):
        try:
            if self.stop_event.is_set():
                return
            from faster_whisper import WhisperModel
            model_path = MODEL_DIR / f'whisper-{self.model_name}'
            if not model_path.exists():
                raise FileNotFoundError('음성 모델을 먼저 준비하세요.')
            self.status.emit(f'Whisper {self.model_name} 모델 로딩 중')
            actual_device = self.device
            if self.device != 'cpu':
                actual_device = whisper_device(self.device)
            try:
                model = WhisperModel(str(model_path), device=actual_device, compute_type='int8', cpu_threads=4)
            except Exception as exc:
                if actual_device == 'cpu':
                    raise
                self.session.log(0, f'GPU 로드 실패 / CPU 전환: {exc}')
                self.status.emit('GPU 연결 실패: CPU로 전사합니다.')
                model = WhisperModel(str(model_path), device='cpu', compute_type='int8', cpu_threads=4)
                actual_device = 'cpu'
            self.session.set_meta('asr_actual_device', actual_device)
            self.session.set_meta('asr_model', f'Whisper {self.model_name} (faster-whisper, INT8)')
            self.loaded = True
            while not self.stop_event.is_set():
                try:
                    path, start, duration = self.jobs.get(timeout=.2)
                except queue.Empty:
                    if self.finish_requested.is_set():
                        break
                    continue
                try:
                    self.status.emit(f'음성 전사 중 · 대기 {self.jobs.qsize()}개')
                    with wave.open(str(path), 'rb') as audio_file:
                        sample_rate, channels = audio_file.getframerate(), audio_file.getnchannels()
                        mono = np.frombuffer(audio_file.readframes(audio_file.getnframes()), dtype=np.int16).reshape(-1, channels).mean(axis=1).astype(np.float32)/32768.0
                    def transcribe_chunk():
                        segments, _ = model.transcribe(path, language=self.language or None, beam_size=3,
                                                       vad_filter=True, condition_on_previous_text=False, word_timestamps=True)
                        # CUDA DLLs may only load when the generator is consumed. Finish
                        # inference before writing rows, avoiding duplicate text on retries.
                        return list(segments)
                    try:
                        segments = transcribe_chunk()
                    except Exception as exc:
                        if actual_device == 'cpu':
                            raise
                        self.session.log(start, f'GPU 전사 실패 / CPU 전환: {exc}')
                        self.status.emit('GPU 전사 실패: CPU로 다시 처리합니다.')
                        model = WhisperModel(str(model_path), device='cpu', compute_type='int8', cpu_threads=4)
                        actual_device = 'cpu'
                        self.session.set_meta('asr_actual_device', actual_device)
                        segments = transcribe_chunk()
                    name = Path(path).name
                    spoken, lines = [], []
                    for seg in segments:
                        if self.stop_event.is_set():
                            break
                        text = seg.text.strip()
                        if text:
                            row_start = min(start + duration, start + max(0., seg.start))
                            row_end = min(start + duration, start + seg.end)
                            if row_end <= row_start:
                                continue
                            words = [(max(row_start, start + word.start), min(row_end, start + word.end), word.word)
                                     for word in (getattr(seg, 'words', None) or ())
                                     if word.start is not None and word.end is not None
                                     and max(row_start, start + word.start) < min(row_end, start + word.end)]
                            lines.append((row_start, row_end, text, words))
                            spoken.append(seg)
                    if self.stop_event.is_set():
                        continue
                    self.session.save_chunk_transcript(name, lines)
                    self.processed += 1
                    if lines:
                        self.utterance.emit(*lines[-1][:3])
                    # Publish the transcript before loading or computing pitch features.
                    for seg in spoken:
                        if self.stop_event.is_set():
                            break
                        voice = audio_features(mono[int(seg.start*sample_rate):int(seg.end*sample_rate)], sample_rate)
                        self.session.write('INSERT INTO voice(start,end,rms,pitch,pitch_variation) VALUES (?,?,?,?,?)',
                            (start+seg.start, min(start+duration,start+seg.end),voice['rms'],voice.get('pitch'),voice.get('pitch_variation')))
                    self.progress.emit(self.jobs.qsize())
                except Exception as exc:
                    name = Path(path).name
                    if name in self.session.transcribed_chunks():
                        self.session.log(start, f'음성 특징 계산 실패 ({name}): {exc}')
                    else:
                        self.session.log(start, f'전사 실패 ({name}): {exc}')
                        self.status.emit(f'전사 실패 / 원음 보존: {exc}')
                finally:
                    self.jobs.task_done()
            self.status.emit('전사 종료')
        except Exception as exc:
            self.session.log(0, f'전사 시작 실패: {exc}')
            self.status.emit(f'전사 시작 실패: {exc}')

SESSION_AUDIO_RATE = 16000

def audio_frame(t, rate=SESSION_AUDIO_RATE):
    return round(t * rate)

def assemble_audio(session):
    """Reconstruct the active session clock, filling dropped audio with silence."""
    manifest = session.meta().get('audio_chunks', [])
    if not manifest:
        raise ValueError('저장된 음성이 없습니다.')
    total = max(start + duration for _, start, duration in manifest)
    result = recorded_audio_span(session, 0., total, manifest=manifest)
    path = session.folder / 'audio' / 'session_16k.wav'
    import soundfile as sf
    partial = path.with_suffix('.part')
    sf.write(partial, result, SESSION_AUDIO_RATE, format='WAV', subtype='PCM_16')
    partial.replace(path)
    return path


def recorded_audio_span(session, start, end, *, manifest=None):
    from scipy.signal import resample_poly

    manifest = session.meta().get('audio_chunks', []) if manifest is None else manifest
    target_rate = SESSION_AUDIO_RATE
    left, right = audio_frame(start), audio_frame(end)
    if right <= left:
        raise ValueError('원음의 시작과 끝 시간을 확인하세요.')
    result = np.zeros(right - left, dtype=np.float32)
    found = False
    for name, chunk_start, duration in manifest:
        chunk_left, chunk_right = audio_frame(chunk_start), audio_frame(chunk_start + duration)
        if chunk_right <= left or right <= chunk_left:
            continue
        with wave.open(str(session.folder / 'audio' / name), 'rb') as f:
            sr, channels = f.getframerate(), f.getnchannels()
            x = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).reshape(-1, channels).mean(axis=1) / 32768.0
        factor = gcd(sr, target_rate)
        x = resample_poly(x, target_rate//factor, sr//factor).astype(np.float32)
        first = max(left, chunk_left)
        last = min(right, chunk_right, chunk_left + len(x))
        if first < last:
            result[first - left:last - left] = x[first - chunk_left:last - chunk_left]
            found = True
    if not found:
        raise ValueError('이 구간에 저장된 원음이 없습니다.')
    return result
