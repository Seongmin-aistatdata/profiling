"""Early, independent loading window; analysis imports stay in the main process."""
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(sys.executable).parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parents[1]
_log_path = None
_progress = 0


def progress(message, value=None, kind='progress'):
    """Record a completed milestone or the operation about to start."""
    global _progress
    if _log_path is None:
        return
    if value is not None:
        _progress = max(_progress, min(100, value))
    event = {'time': datetime.now().isoformat(timespec='seconds'),
             'kind': kind, 'progress': _progress, 'message': message}
    with _log_path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + '\n')


def ready():
    progress('메인 화면 준비 완료', 100, 'ready')


def read_events(stream):
    """Leave an incomplete UTF-8/JSON line for the next polling cycle."""
    events = []
    while True:
        position = stream.tell()
        line = stream.readline()
        if not line:
            break
        if not line.endswith(b'\n'):
            stream.seek(position)
            break
        try:
            events.append(json.loads(line.decode('utf-8')))
        except (ValueError, UnicodeDecodeError):
            continue
    return events


def _parent_alive(pid):
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE only
        if not handle:
            return ctypes.get_last_error() == 5  # Access denied does not mean exited.
        try:
            return kernel.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


class LoadingWindow:
    def __init__(self, log_path, parent_pid):
        # Only the splash process imports Qt here; analysis imports stay in the parent.
        from PySide6.QtCore import QTimer, Qt
        from PySide6.QtGui import QFont, QFontDatabase
        from PySide6.QtWidgets import (
            QApplication, QWidget, QLabel, QProgressBar, QPlainTextEdit,
            QPushButton, QVBoxLayout, QHBoxLayout,
        )
        from . import __version__
        self.application = QApplication.instance() or QApplication(['InterviewStudio2 startup'])
        font_path = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts' / 'malgun.ttf'
        family = 'Malgun Gothic'
        if font_path.exists():
            font_id = QFontDatabase.addApplicationFont(str(font_path))
            families = QFontDatabase.applicationFontFamilies(font_id)
            if families:
                family = families[0]
        self.application.setFont(QFont(family, 10))
        self.path = Path(log_path)
        self.parent_pid = parent_pid
        self.started = time.monotonic()
        self.last_activity = self.started
        self.last_heartbeat = self.started
        self.finished = False
        self.failed = False
        self.root = QWidget()
        self.root.setWindowTitle('수사면담 분석 스튜디오 · 시작 중')
        self.root.setFixedSize(660, 440)
        self.root.setStyleSheet("""
            QWidget { background: #edf2f7; color: #243d59; }
            QLabel#header { background: #172d46; color: white; padding: 18px;
                            font-size: 20px; font-weight: bold; border-radius: 6px; }
            QLabel#subtitle, QLabel#elapsed, QLabel#hint { color: #60748c; font-size: 11px; }
            QProgressBar { border: none; background: #d9e3ef; border-radius: 5px;
                           height: 12px; text-align: center; }
            QProgressBar::chunk { background: #347cce; border-radius: 5px; }
            QPlainTextEdit { background: #101f31; color: #c9dbec; border: none;
                             border-radius: 5px; padding: 8px; font-size: 11px; }
            QPushButton { background: white; border: 1px solid #c5d3e3;
                          border-radius: 4px; padding: 5px 10px; }
            QPushButton:hover { background: #dceafa; }
        """)
        box = QVBoxLayout(self.root)
        box.setContentsMargins(20, 20, 20, 18)
        box.setSpacing(10)
        title = QLabel('수사면담 분석 스튜디오')
        title.setObjectName('header')
        box.addWidget(title)
        subtitle = QLabel(f'{__version__}  ·  프로그램을 준비하고 있습니다')
        subtitle.setObjectName('subtitle')
        box.addWidget(subtitle)
        self.status = QLabel('시작 준비 중…')
        self.status.setWordWrap(True)
        box.addWidget(self.status)
        row = QHBoxLayout()
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setValue(0)
        row.addWidget(self.bar, 1)
        self.percent = QLabel('0%')
        self.percent.setFixedWidth(40)
        self.percent.setAlignment(Qt.AlignmentFlag.AlignRight)
        row.addWidget(self.percent)
        box.addLayout(row)
        self.elapsed = QLabel('경과 0초')
        self.elapsed.setObjectName('elapsed')
        box.addWidget(self.elapsed)
        log_title = QLabel('실시간 시작 로그')
        box.addWidget(log_title)
        self.logs = QPlainTextEdit()
        self.logs.setReadOnly(True)
        self.logs.setFont(QFont(family, 9))
        self.logs.setMaximumBlockCount(300)
        box.addWidget(self.logs, 1)
        footer = QHBoxLayout()
        self.hint = QLabel('진행률은 초기화 단계 기준입니다.')
        self.hint.setObjectName('hint')
        footer.addWidget(self.hint, 1)
        open_button = QPushButton('로그 폴더')
        open_button.clicked.connect(self.open_logs)
        footer.addWidget(open_button)
        self.close_button = QPushButton('창 숨기기')
        self.close_button.clicked.connect(self.close)
        footer.addWidget(self.close_button)
        box.addLayout(footer)
        screen = self.application.primaryScreen().availableGeometry()
        self.root.move(screen.center() - self.root.rect().center())
        self.stream = self.path.open('rb')
        self.timer = QTimer(self.root)
        self.timer.timeout.connect(self.poll)
        self.timer.start(150)
        self.poll()
        if not self.finished:
            self.root.show()

    def append(self, message):
        scroll = self.logs.verticalScrollBar()
        follow = scroll.value() >= scroll.maximum() - 2
        position = scroll.value()
        self.logs.appendPlainText(message)
        scroll.setValue(scroll.maximum() if follow else position)

    def fail(self, message):
        self.failed = True
        self.status.setText('시작 실패 · 아래 로그를 확인하세요')
        self.root.setWindowTitle('수사면담 분석 스튜디오 · 시작 실패')
        self.hint.setText('전체 오류는 로그 파일에 저장됩니다.')
        self.close_button.setText('닫기')
        self.append(message)

    def poll(self):
        from PySide6.QtCore import QTimer
        now = time.monotonic()
        for event in read_events(self.stream):
            self.last_activity = now
            self.append(f"[{event['time'][11:]}] {event['message']}")
            self.bar.setValue(event['progress'])
            self.percent.setText(f"{event['progress']}%")
            if event['kind'] == 'error':
                self.fail('오류가 발생한 단계와 위의 상세 내용을 확인하세요.')
            elif event['kind'] == 'ready':
                self.finished = True
                self.status.setText('준비 완료 · 메인 화면으로 이동합니다')
                QTimer.singleShot(0, self.close)
            elif event['kind'] == 'exit':
                self.finished = True
                QTimer.singleShot(0, self.close)
            else:
                self.status.setText(event['message'])
        self.elapsed.setText(f'경과 {now - self.started:.0f}초  ·  현재 단계 {now - self.last_activity:.0f}초')
        if not self.finished and not self.failed:
            if not _parent_alive(self.parent_pid):
                self.fail('프로그램이 준비 완료 전에 종료되었습니다. 마지막 단계를 확인하세요.')
            elif now - self.last_heartbeat >= 5:
                self.last_heartbeat = now
                self.append(f'[{time.strftime("%H:%M:%S")}] 초기화 진행 중 · 현재 단계 {now - self.last_activity:.0f}초 경과')
        if self.finished:
            self.timer.stop()

    def open_logs(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path.parent))):
            self.append(f'로그 폴더를 열 수 없습니다: {self.path.parent}')

    def close(self):
        # Hiding the splash never terminates an application still starting up.
        self.timer.stop()
        self.stream.close()
        self.root.close()

    def run(self):
        if not self.finished:
            self.application.exec()
        if not self.stream.closed:
            self.stream.close()


def launch():
    global _log_path
    if len(sys.argv) == 4 and sys.argv[1] == '--startup-splash':
        LoadingWindow(sys.argv[2], int(sys.argv[3])).run()
        return 0
    # Command-line diagnostics keep their existing non-interactive behavior.
    interactive = not any(arg in sys.argv for arg in ('--help', '-h', '--qa-runtime'))
    if interactive:
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
        folder = ROOT / 'logs'
        try:
            folder.mkdir(parents=True, exist_ok=True)
            # Verify writability before starting a window that tails this file.
            _log_path = folder / f'startup-{stamp}-{os.getpid()}.jsonl'
            _log_path.touch()
        except OSError:
            folder = Path(tempfile.gettempdir()) / 'InterviewStudio2' / 'logs'
            folder.mkdir(parents=True, exist_ok=True)
        _log_path = folder / f'startup-{stamp}-{os.getpid()}.jsonl'
        progress('실행 요청 확인 · 로딩 화면 준비', 2)
        command = [sys.executable]
        if not getattr(sys, 'frozen', False):
            command.append(str(ROOT / 'main.py'))
        command.extend(['--startup-splash', str(_log_path), str(os.getpid())])
        try:
            splash = subprocess.Popen(command, cwd=str(ROOT))
            if splash.poll() is not None:
                progress('로딩 창을 표시하지 못했습니다 · 메인 프로그램 시작을 계속합니다', kind='warning')
        except OSError:
            progress('로딩 창 실행 실패 · 메인 프로그램 시작을 계속합니다', kind='warning')
    try:
        progress(f'Python {sys.version.split()[0]} · 초기화 시작', 5)
        from .app import main
        main()
    except SystemExit as exc:
        if exc.code in (None, 0):
            progress('프로그램이 정상 종료되었습니다', kind='exit')
            return 0
        progress(traceback.format_exc(), kind='error')
        return exc.code if isinstance(exc.code, int) else 1
    except Exception:
        progress(traceback.format_exc(), kind='error')
        if _log_path is None:
            raise
        return 1
    return 0
