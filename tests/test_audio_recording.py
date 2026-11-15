import sys
import queue
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from interview_app.audio import AudioRecorder, resolve_loopback
from interview_app import audio as audio_module
from interview_app.capture import SessionClock
from interview_app.storage import Session


@pytest.mark.parametrize('stop_during_wait', [False, True])
def test_reopened_loopback_index_and_queued_tail_are_recorded(monkeypatch, tmp_path, stop_during_wait):
    session = Session.new(tmp_path, {})
    endpoint = dict(index=14, name='Speaker [Loopback]', maxInputChannels=2, defaultSampleRate=48000)
    worker = AudioRecorder(session, SessionClock(), dict(index=7, name=endpoint['name']))
    pcm = np.full((1024, 2), 1000, dtype=np.int16).tobytes()

    class Stream:
        active = False

        def start_stream(self):
            self.active = True
            for _ in range(3):
                self.callback(pcm, 1024, {}, 0)
            if not stop_during_wait:
                worker.stop()

        def is_active(self):
            return self.active

        def stop_stream(self):
            self.active = False

        def close(self):
            self.active = False

    stream = Stream()

    class Audio:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def get_loopback_device_info_generator(self):
            return iter([dict(index=7, name='Old endpoint', maxInputChannels=0), endpoint])

        def open(self, *, input_device_index, stream_callback, start, **_):
            assert input_device_index == 14 and start is False
            stream.callback = stream_callback
            return stream

    if stop_during_wait:
        class StoppingQueue(queue.Queue):
            def get(self, *args, **kwargs):
                if self.empty():
                    worker.stop()
                    stream.active = False
                    raise queue.Empty
                return super().get(*args, **kwargs)

        monkeypatch.setattr(audio_module, 'queue', SimpleNamespace(
            Queue=StoppingQueue, Empty=queue.Empty, Full=queue.Full))

    monkeypatch.setitem(sys.modules, 'pyaudiowpatch', SimpleNamespace(
        PyAudio=Audio, paInt16=8, paContinue=0, paComplete=1, paInputOverflow=2))
    chunks = []
    worker.chunk.connect(lambda *chunk: chunks.append(chunk))
    try:
        worker.run()
        assert len(chunks) == 1, session.rows('log')
        with wave.open(chunks[0][0], 'rb') as recorded:
            assert recorded.getnchannels() == 2
            assert recorded.getnframes() == 3072
            assert recorded.readframes(3072) == pcm * 3
        assert session.meta()['audio_endpoint'] == endpoint['name']
        assert 'audio_capture_error' not in session.meta()
    finally:
        session.close()


def test_removed_explicit_loopback_does_not_record_another_endpoint():
    audio = SimpleNamespace(get_loopback_device_info_generator=lambda: iter([
        dict(index=7, name='Different speaker', maxInputChannels=2)]))
    with pytest.raises(ValueError, match='재생음 장치'):
        resolve_loopback(audio, dict(index=7, name='Selected speaker'))
