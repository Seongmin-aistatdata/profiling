"""Exercise real splash event delivery, failure retention and startup errors."""
import io
import json
import os
import sys
import time
from types import SimpleNamespace

import pytest

from interview_app import startup


@pytest.fixture
def startup_log(monkeypatch, tmp_path):
    path = tmp_path / 'startup.jsonl'
    path.touch()
    monkeypatch.setattr(startup, '_log_path', path)
    monkeypatch.setattr(startup, '_progress', 0)
    return path


def test_partial_utf8_event_waits_for_complete_line():
    encoded = (json.dumps({'message': '초기화'}, ensure_ascii=False) + '\n').encode('utf-8')
    stream = io.BytesIO(encoded[:16])
    assert startup.read_events(stream) == []
    assert stream.tell() == 0
    stream.seek(0, 2)
    stream.write(encoded[16:])
    stream.seek(0)
    assert startup.read_events(stream) == [{'message': '초기화'}]
    assert startup.read_events(stream) == []


def test_progress_never_moves_backwards_and_ready_is_terminal(startup_log):
    startup.progress('음성 준비', 58)
    startup.progress('이전 단계에서 추가 로그', 10)
    startup.ready()
    events = [json.loads(line) for line in startup_log.read_text(encoding='utf-8').splitlines()]
    assert [event['progress'] for event in events] == [58, 58, 100]
    assert events[-1]['kind'] == 'ready'


@pytest.fixture
def splash(startup_log, monkeypatch):
    monkeypatch.setattr(startup, '_parent_alive', lambda pid: True)
    window = startup.LoadingWindow(startup_log, os.getpid())
    window.application.setQuitOnLastWindowClosed(False)
    window.application.processEvents()
    yield window
    window.close()
    window.application.processEvents()


def test_slow_stage_stays_responsive_with_heartbeat(splash):
    startup.progress('음성 처리 모듈 불러오는 중', 58)
    splash.last_heartbeat -= 6
    splash.poll()
    splash.application.processEvents()
    assert splash.bar.value() == 58
    assert '음성 처리' in splash.status.text()
    assert '초기화 진행 중' in splash.logs.toPlainText()
    assert not splash.failed and not splash.finished
    assert splash.root.isVisible()


def test_ready_closes_splash_after_main_window_is_ready(splash):
    startup.ready()
    splash.poll()
    assert splash.finished
    assert splash.bar.value() == 100
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        splash.application.processEvents()
        if not splash.root.isVisible():
            break
        time.sleep(.01)
    else:
        pytest.fail('Ready splash did not close')


def test_startup_error_keeps_log_visible(splash):
    startup.progress('Qt 준비 중', 34)
    startup.progress('ImportError: required DLL could not be loaded', kind='error')
    splash.poll()
    splash.application.processEvents()
    assert splash.failed and not splash.finished
    assert splash.root.isVisible()
    assert '시작 실패' in splash.status.text()
    assert 'ImportError' in splash.logs.toPlainText()
    assert splash.close_button.text() == '닫기'


def test_unexpected_parent_exit_retains_last_stage(splash, monkeypatch):
    startup.progress('OpenCV 불러오는 중', 22)
    monkeypatch.setattr(startup, '_parent_alive', lambda pid: False)
    splash.poll()
    assert splash.failed
    assert 'OpenCV' in splash.logs.toPlainText()
    assert '준비 완료 전에 종료' in splash.logs.toPlainText()


def test_launch_catches_import_error_and_persists_traceback(monkeypatch, tmp_path):
    monkeypatch.setattr(startup, 'ROOT', tmp_path)
    monkeypatch.setattr(startup, '_log_path', None)
    monkeypatch.setattr(startup, '_progress', 0)
    monkeypatch.setattr(sys, 'argv', ['main.py'])
    monkeypatch.setattr(startup.subprocess, 'Popen', lambda *a, **kw: SimpleNamespace(poll=lambda: 1))
    def fail():
        raise ImportError('Test startup failure')
    monkeypatch.setitem(sys.modules, 'interview_app.app', SimpleNamespace(main=fail))
    assert startup.launch() == 1
    log = next((tmp_path / 'logs').glob('*.jsonl'))
    events = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
    assert events[-1]['kind'] == 'error'
    assert 'Traceback' in events[-1]['message']
    assert 'ImportError: Test startup failure' in events[-1]['message']


def test_help_does_not_launch_splash_or_create_logs(monkeypatch, tmp_path):
    monkeypatch.setattr(startup, 'ROOT', tmp_path)
    monkeypatch.setattr(startup, '_log_path', None)
    monkeypatch.setattr(sys, 'argv', ['main.py', '--help'])
    def help_exit():
        raise SystemExit(0)
    monkeypatch.setitem(sys.modules, 'interview_app.app', SimpleNamespace(main=help_exit))
    assert startup.launch() == 0
    assert not (tmp_path / 'logs').exists()
