import argparse
from bisect import bisect_left, bisect_right
import json
import re
import sqlite3
import time
import sys
import os
from pathlib import Path
from .startup import progress as startup_progress, ready as startup_ready
startup_progress('수치 계산 라이브러리 불러오는 중 · NumPy', 10)
import numpy as np
startup_progress('영상 처리 라이브러리 불러오는 중 · OpenCV', 22)
import cv2
startup_progress('화면 구성 라이브러리 불러오는 중 · Qt', 34)
from PySide6.QtCore import Qt, QTimer, QThread, QRectF, QPointF, QUrl, QEvent, Slot
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QDesktopServices, QFontDatabase, QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QDialog, QLabel, QPushButton, QLineEdit, QTextEdit,
    QVBoxLayout, QHBoxLayout, QFormLayout, QScrollArea, QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox,
    QSplitter, QTabWidget, QListWidget, QListWidgetItem, QTableWidget, QTableWidgetItem, QHeaderView, QFileDialog,
    QMessageBox, QInputDialog, QProgressBar, QFrame, QAbstractItemView, QDialogButtonBox, QSizePolicy,
)
from . import __version__
from .config import ROOT, RESOURCE_ROOT, SESSION_DIR, MODEL_DIR, DEFAULT_WHISPER_MODEL, minute_timestamp, timestamp, parse_timestamp
from .storage import Session, SPEAKER_ROLES, automatic_speaker, is_speaker_role, now_iso
from .report_files import report_filename, saved_reports
from .capture import SessionClock
from .scoring import SPIKE_NOTE, TRACKING_GAP_SECONDS, colored_gap_lines, describe_event, saved_tracking, unmeasured_intervals
startup_progress('음성 처리 모듈 불러오는 중', 58)
from .audio import devices, AudioRecorder, Transcriber
startup_progress('분석 작업 모듈 불러오는 중', 68)
from .workers import CaptureWorker, ModelSetupWorker, VideoModelWorker, ReportWorker, BazeInfoWorker, BazeReportWorker, SpeakerWorker, SpeakerCorrectionWorker

from .workspace_v2 import SPEAKER_ROW_COLORS, STYLE, build_plot


class GraphLoader(QThread):
    def __init__(self, parent):
        super().__init__(parent)
        self.module = None
        self.error = None

    def run(self):
        try:
            import pyqtgraph
            self.module = pyqtgraph
        except Exception as exc:
            self.error = str(exc)

def image_pixmap(frame):
    pixels = np.ascontiguousarray(frame)
    h, w = pixels.shape[:2]
    return QPixmap.fromImage(QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_BGR888))

PREVIEW_POINT_COLORS = {
    'face': QColor('#38C9F1'),
    'body': QColor('#58DE85'),
    'hand': QColor('#FFAE63'),
    'background': QColor('#F6E36A'),
}


class RegionCanvas(QWidget):
    def __init__(self):
        super().__init__(); self.pix = None; self.selection = QRectF(); self.origin = None
        self.setMinimumSize(720, 420)
    def set_frame(self, frame, preserve_selection=False):
        pix = image_pixmap(frame)
        if not preserve_selection or self.pix is None or self.pix.size() != pix.size():
            self.selection = QRectF()
        self.pix = pix; self.origin = None; self.update()
    def image_rect(self, size=None):
        if not self.pix: return QRectF()
        size = self.size() if size is None else size
        scaled = self.pix.size().scaled(size, Qt.AspectRatioMode.KeepAspectRatio)
        return QRectF((size.width()-scaled.width())/2, (size.height()-scaled.height())/2, scaled.width(), scaled.height())
    def resizeEvent(self, event):
        if self.pix and not self.selection.isEmpty() and event.oldSize().width() > 0:
            old = self.image_rect(event.oldSize()); new = self.image_rect()
            if old.width() > 0 and old.height() > 0:
                self.selection = QRectF(new.left()+(self.selection.left()-old.left())/old.width()*new.width(),
                    new.top()+(self.selection.top()-old.top())/old.height()*new.height(),
                    self.selection.width()/old.width()*new.width(), self.selection.height()/old.height()*new.height())
        super().resizeEvent(event)
    def paintEvent(self, event):
        p = QPainter(self); p.fillRect(self.rect(), QColor('#101C2D'))
        if self.pix: p.drawPixmap(self.image_rect().toRect(), self.pix)
        if not self.selection.isNull():
            p.setPen(QPen(QColor('#3B82F6'), 3)); p.setBrush(QColor(59, 130, 246, 35)); p.drawRect(self.selection)
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.image_rect().contains(event.position()):
            self.origin = event.position(); self.selection = QRectF(self.origin, self.origin)
    def mouseMoveEvent(self, event):
        if self.origin is not None:
            self.selection = QRectF(self.origin, event.position()).normalized().intersected(self.image_rect()); self.update()
    def mouseReleaseEvent(self, event):
        self.mouseMoveEvent(event); self.origin = None
    def physical_rect(self, monitor):
        area = self.image_rect()
        if self.selection.width() < 20 or self.selection.height() < 20:
            raise ValueError('영상 속 피면담자 영역을 드래그하세요.')
        sx, sy = monitor['width']/area.width(), monitor['height']/area.height()
        x0 = round((self.selection.left()-area.left())*sx)
        y0 = round((self.selection.top()-area.top())*sy)
        x1 = round((self.selection.right()-area.left())*sx)
        y1 = round((self.selection.bottom()-area.top())*sy)
        return {'left': monitor['left']+x0, 'top': monitor['top']+y0, 'width': x1-x0, 'height': y1-y0}

class RegionDialog(QDialog):
    def __init__(self, parent=None, *, video_region=None, initial_region=None, windows_only=False):
        super().__init__(parent)
        import mss
        self.setWindowTitle('영상 영역 선택'); self.resize(1050, 690)
        self.region = None
        self._refreshing = False
        self._window_exclusion = None
        self._frame_monitor = None
        self._frame_bounds = None
        self._capture_timer = QTimer(self)
        self._capture_timer.setSingleShot(True)
        self._capture_timer.setInterval(180)
        self._capture_timer.timeout.connect(self._capture_refresh)
        self.monitor_list = [dict(video_region)] if video_region is not None else []
        if video_region is None:
            if not windows_only:
                with mss.mss() as s:
                    self.monitor_list = [dict(m) for m in s.monitors[1:]]
            from .window_capture import list_capture_windows
            self.monitor_list.extend({'window': window} for window in list_capture_windows())
        if not self.monitor_list:
            raise RuntimeError('캡처할 수 있는 화면이나 창이 없습니다.')
        layout = QVBoxLayout(self)
        self.instructions = QLabel('가려진 상태에서도 분석하려면 목록에서 영상이 재생되는 창 제목을 선택하세요. 모니터는 화면에 보이는 부분을 캡처합니다.')
        if windows_only:
            self.instructions.setText('분석할 창을 고르고 미리보기에서 영역을 드래그하세요.')
        self.instructions.setWordWrap(True); layout.addWidget(self.instructions)
        self.monitors = QComboBox()
        self.monitors.setPlaceholderText('분석할 창 또는 모니터를 선택하세요')
        selected_index = 0 if video_region is not None else -1
        previous = (initial_region or {}).get('window')
        for i, m in enumerate(self.monitor_list):
            label = f'창 · {m["window"]["title"][:85]}' if 'window' in m else f'화면 {i+1} · {m["width"]} × {m["height"]}'
            self.monitors.addItem(label)
            if previous and m.get('window', {}).get('hwnd') == previous['hwnd'] and m['window']['pid'] == previous['pid']:
                selected_index = i
        self.monitors.setCurrentIndex(selected_index)
        layout.addWidget(self.monitors)
        self.monitors.setVisible(video_region is None)
        self.refresh_status = QLabel('소스를 선택한 뒤 미리보기에서 영상 영역을 드래그하세요.')
        self.refresh_status.setTextFormat(Qt.TextFormat.PlainText)
        self.refresh_status.setWordWrap(True); layout.addWidget(self.refresh_status)
        self.canvas = RegionCanvas(); layout.addWidget(self.canvas, 1)
        self.actions = row = QHBoxLayout(); self.refresh_button = QPushButton('화면 새로고침'); self.refresh_button.clicked.connect(self.refresh); row.addWidget(self.refresh_button); row.addStretch()
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept_region); self.buttons.rejected.connect(self.reject); row.addWidget(self.buttons); layout.addLayout(row)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self.monitors.currentIndexChanged.connect(self.refresh)
        self.finished.connect(self._restore_capture_windows)

    def showEvent(self, event):
        super().showEvent(event)
        if self.canvas.pix is None and not self._refreshing:
            # Finish native window creation/modality before excluding windows.
            QTimer.singleShot(0, self.refresh)

    def refresh(self):
        if self._refreshing or not self.isVisible():
            return
        index = self.monitors.currentIndex()
        if index < 0:
            return
        self._refreshing = True
        self._capture_monitor = dict(self.monitor_list[index])
        self.refresh_button.setEnabled(False); self.monitors.setEnabled(False)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        if 'window' in self._capture_monitor:
            self.refresh_status.setText('선택한 창에서 최신 프레임을 가져오는 중…')
            self._capture_timer.start()
            return
        self.refresh_status.setText('프로그램 창을 캡처에서 제외하고 최신 원본 화면을 가져오는 중…')
        # hide() can end QDialog.exec(); transparent/protected windows can still
        # appear in GDI captures. Move our windows off all monitors briefly.
        from .capture import PreviewWindowExclusion
        self._window_exclusion = PreviewWindowExclusion([w for w in QApplication.topLevelWidgets() if w.isVisible()])
        try:
            self._window_exclusion.exclude()
            self._capture_timer.start()
        except Exception as exc:
            self._restore_capture_windows()
            self.refresh_status.setText(f'원본 화면 준비 실패: {exc} · 화면 새로고침을 다시 시도하세요.')

    def _capture_refresh(self):
        if not self._refreshing:
            return
        try:
            window_mode = 'window' in self._capture_monitor
            if sys.platform == 'win32' and QApplication.platformName() == 'windows' and not window_mode:
                import ctypes
                # Wait for pending compositor updates after the timer delay.
                try: ctypes.WinDLL('dwmapi').DwmFlush()
                except OSError: pass
            from .capture import open_capture
            source = open_capture(self._capture_monitor)
            try: frame = source.grab()
            finally: source.close()
            keep_selection = self._frame_monitor == self._capture_monitor
            self.canvas.set_frame(frame, preserve_selection=keep_selection)
            self._frame_monitor = dict(self._capture_monitor)
            height, width = frame.shape[:2]
            self._frame_bounds = dict(left=0, top=0, width=width, height=height) if window_mode else self._frame_monitor
            if window_mode:
                title = self._capture_monitor['window']['title']
                self.refresh_status.setText(f'분석 소스 · 창 · {title}')
            else:
                self.refresh_status.setText('최신 원본 화면입니다. 모니터에 보이는 화면이 분석됩니다.')
        except Exception as exc:
            if 'window' in self._capture_monitor:
                self._frame_monitor = None
            self.refresh_status.setText(f'화면 새로고침 실패: {exc} · 화면 연결을 확인하고 다시 시도하세요.')
        finally:
            self._restore_capture_windows()

    def _restore_capture_windows(self, *_):
        self._capture_timer.stop()
        exclusion, self._window_exclusion = self._window_exclusion, None
        if exclusion is not None:
            exclusion.restore()
        self._refreshing = False
        self.refresh_button.setEnabled(True); self.monitors.setEnabled(True)
        index = self.monitors.currentIndex()
        matching_frame = index >= 0 and self._frame_monitor == self.monitor_list[index]
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(self.canvas.pix is not None and matching_frame)

    def reject(self):
        self._restore_capture_windows()
        super().reject()

    def accept_region(self):
        if self._refreshing:
            return
        index = self.monitors.currentIndex()
        if index < 0 or self._frame_monitor != self.monitor_list[index]:
            self.refresh_status.setText('선택한 화면의 미리보기를 먼저 새로고침하세요.')
            return
        try:
            self.region = self.canvas.physical_rect(self._frame_bounds)
            if 'window' in self._frame_monitor:
                self.region.update(window=self._frame_monitor['window'],
                                   window_size=[self._frame_bounds['width'], self._frame_bounds['height']])
            self.accept()
        except Exception as exc:
            QMessageBox.information(self, '영역 선택', str(exc))

class TranscriptDialog(QDialog):
    def __init__(self, row, parent=None, review=None, audio_path=None, words=()):
        super().__init__(parent); self.setWindowTitle('대화 기록 수정'); self.resize(650, 420)
        layout = QVBoxLayout(self); form = QFormLayout()
        layout.addWidget(QLabel(f'{timestamp(row["start"])} - {timestamp(row["end"])} · 원문'))
        from .diarization import review_label
        label = review_label(review, words)
        if label:
            message = QLabel(label)
            message.setWordWrap(True)
            layout.addWidget(message)
        self.speaker = QLineEdit(row['speaker'])
        self.speaker.setMaxLength(60)
        form.addRow('화자', self.speaker)
        self.confirm_speaker = QCheckBox('원음을 확인하고 이 화자 배정을 확정')
        self.confirm_speaker.setVisible(bool(label))
        form.addRow('', self.confirm_speaker)
        layout.addLayout(form)
        if audio_path and audio_path.is_file() and sys.platform == 'win32':
            play = QPushButton('이 구간 원음 듣기')
            play.clicked.connect(lambda: self.play_audio(audio_path, row['start'], row['end']))
            layout.addWidget(play)
            self.finished.connect(self.stop_audio)
        self.audio_preview = None
        self.text = QTextEdit(row['text']); layout.addWidget(self.text)
        layout.addWidget(QLabel('한국어 번역 (선택)')); self.translation = QTextEdit(row['translation']); layout.addWidget(self.translation)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject); layout.addWidget(buttons)

    def play_audio(self, path, start, end):
        import tempfile
        import wave
        import winsound

        self.stop_audio()
        try:
            self.audio_preview = tempfile.TemporaryDirectory()
            clip = Path(self.audio_preview.name) / 'speech.wav'
            with wave.open(str(path), 'rb') as source:
                rate = source.getframerate()
                left = min(source.getnframes(), max(0, int(start * rate)))
                right = min(source.getnframes(), int(end * rate))
                if right <= left:
                    raise ValueError('이 구간에 저장된 원음이 없습니다.')
                source.setpos(left)
                with wave.open(str(clip), 'wb') as output:
                    output.setparams(source.getparams())
                    output.writeframes(source.readframes(right - left))
            winsound.PlaySound(str(clip), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        except (OSError, RuntimeError, ValueError, wave.Error) as exc:
            self.stop_audio()
            QMessageBox.warning(self, '원음 재생', str(exc))

    def stop_audio(self, *_):
        if self.audio_preview is not None:
            import winsound
            winsound.PlaySound(None, 0)
            self.audio_preview.cleanup()
            self.audio_preview = None

AI_HELP = '분석 종료 후 AI 검토의견 작성을 실행하세요. 전사·관찰 근거를 포함한 의견을 보고서에 반영합니다.'


class BazeSettingsDialog(QDialog):
    def __init__(self,parent, *, proceed=False):
        super().__init__(parent);self.owner=parent;self.worker=None;self.loading=True
        self.setWindowTitle('AI 설정 · BAZE API Gateway');self.resize(690,450)
        box=QVBoxLayout(self)
        label=QLabel('키: BAZE_API_KEY 환경 변수 또는 아래 .env 파일\n'+str(ROOT/'.env')+'\n키를 화면·소스·설정·로그에 저장하지 않습니다.');label.setWordWrap(True);box.addWidget(label)
        self.models=QComboBox();self.models.setEnabled(False);box.addWidget(QLabel('현재 계정의 사용 가능 LLM 모델'));box.addWidget(self.models)
        self.balance=QLabel('크레딧 잔액: 조회 대기');self.balance.setWordWrap(True);box.addWidget(self.balance)
        self.message=QLabel('모델 목록을 조회합니다.');self.message.setWordWrap(True);box.addWidget(self.message)
        policy=QLabel('기관 지급 크레딧만 사용합니다. 구매 잔액이 있거나 잔액을 구분하지 못하면 분석을 차단합니다.\n텍스트 분석의 정확한 차감 크레딧은 호출 전에 조회할 수 없습니다.');policy.setWordWrap(True);box.addWidget(policy)
        row=QHBoxLayout();self.refresh_button=QPushButton('모델·잔액 새로고침');self.refresh_button.clicked.connect(self.reload);row.addWidget(self.refresh_button)
        docs = QPushButton('공식 안내')
        docs.clicked.connect(self.open_docs)
        row.addWidget(docs)
        self.proceed = proceed
        self.close_button = QPushButton('AI 의견 작성 진행' if proceed else '닫기')
        if proceed:
            self.close_button.setEnabled(False)
        self.close_button.clicked.connect(self.accept if proceed else self.reject)
        row.addWidget(self.close_button)
        box.addLayout(row)
        self.models.currentIndexChanged.connect(self.changed);QTimer.singleShot(0,self.reload)
    def open_docs(self):
        from .baze import DOCS_URL
        QDesktopServices.openUrl(QUrl(DOCS_URL))

    def reload(self):
        if self.worker and self.worker.isRunning():return
        self.loading=True;self.models.setEnabled(False);self.refresh_button.setEnabled(False);self.close_button.setEnabled(False)
        self.message.setText('BAZE 모델·잔액 조회 중…')
        self.owner.ai_models=[];self.owner.ai_balance=None
        self.worker=BazeInfoWorker();self.worker.completed.connect(self.loaded);self.worker.failed.connect(self.failed)
        self.worker.finished.connect(self.lookup_finished)
        self.worker.start()

    def lookup_finished(self):
        self.refresh_button.setEnabled(True)
        ready = bool(self.owner.ai_models and self.owner.ai_balance and self.owner.ai_balance.get('allowed'))
        self.close_button.setEnabled(ready or not self.proceed)
    def loaded(self,info):
        from .baze import choose_model
        self.owner.ai_models=info['models'];self.owner.ai_balance=info['balance']
        selected,notice=choose_model(info['models'],self.owner.ai_model_id)
        self.models.clear()
        for item in info['models']:self.models.addItem(item['label'],item['id'])
        self.models.setCurrentIndex(self.models.findData(selected));self.owner.ai_model_id=selected;self.owner.save_settings()
        self.loading=False;self.models.setEnabled(True)
        b=info['balance']
        if b:
            self.balance.setText(f'월별 할당 {b["monthly_allocated"]:,.4f} / 기관 부여 {b["org_granted"]:,.4f}\n구매 {b["purchased"]:,.4f} / 전체 {b["total"]:,.4f} 크레딧')
            state='기관 지급분 사용 가능' if b['allowed'] else '구매 잔액 또는 기관 지급분 부족으로 분석 차단'
        else:
            self.balance.setText('크레딧 잔액: 확인 실패 · 분석 차단');state=info.get('credit_error','잔액 확인 실패')
        self.message.setText((notice+'\n' if notice else '')+state)
        if notice:self.owner.status(notice)
    def failed(self,message):
        self.loading=False;self.models.clear();self.models.setEnabled(False);self.balance.setText('크레딧 잔액: 미확인');self.message.setText(message)
        self.owner.status(message)
    def changed(self,index):
        if not self.loading and index>=0:
            self.owner.ai_model_id=self.models.itemData(index);self.owner.save_settings()
            self.owner.status('이후 AI 분석 모델: '+self.owner.ai_model_id)
    def reject(self):
        if self.worker and self.worker.isRunning():return
        super().reject()
    def closeEvent(self,event):
        if self.worker and self.worker.isRunning():event.ignore()
        else:super().closeEvent(event)

class AIReportDialog(QDialog):
    def __init__(self,duration,model,parent=None,purpose=None):
        super().__init__(parent);self.setWindowTitle('AI 보고서 초안 · BAZE');self.resize(660,350)
        box=QVBoxLayout(self);label=QLabel('선택 구간의 전사·화자·번역과 영상·음성 측정값을 BAZE Gateway와 선택 모델 제공업체에 전송합니다.\n기관 지급 크레딧을 소비하며, 결과는 원문 대조가 필요한 검토 전 초안입니다.');label.setWordWrap(True);box.addWidget(label)
        form=QFormLayout();form.addRow('선택 모델',QLabel(model));self.start=QLineEdit('00:00:00');self.end=QLineEdit(timestamp(np.ceil(duration)))
        form.addRow('캡처 시작',self.start);form.addRow('캡처 종료',self.end);box.addLayout(form)
        if purpose=='translation':
            self.setWindowTitle('한국어 번역 · BAZE');label.setText('선택 구간의 미번역 전사 문장을 BAZE Gateway와 선택 모델 제공업체에 보내 한국어로 번역합니다. 기관 지급 크레딧을 사용합니다. 이미 저장된 번역과 원문은 보존합니다.');buttons_text='한국어 번역 시작'
        else:buttons_text='AI 의견 작성 진행'
        self.consent=QCheckBox('기관 지급 크레딧 사용과 선택 자료의 외부 전송에 동의');box.addWidget(self.consent)
        if purpose != 'translation':
            self.consent.setToolTip('선택 구간의 전사와 영상·음성 측정값을 AI 모델에 전송합니다.')
        if purpose != 'translation':
            from .gpt_report import DEFAULT_REVIEW_LIMIT
            self.char_limit = QLineEdit(str(getattr(parent, 'ai_char_limit', DEFAULT_REVIEW_LIMIT)))
            from PySide6.QtGui import QIntValidator
            self.char_limit.setValidator(QIntValidator(1, 2_147_483_647, self.char_limit))
            self.char_count = QLabel('현재 입력 글자 수 계산 중…')
            self.char_count.setWordWrap(True)
            form.addRow('AI 입력 글자 수 한도', self.char_limit)
            form.addRow(self.char_count)
        box.addWidget(QLabel('한도·오류 시 자동 재시도·결제 전환 없음'))
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(buttons_text);buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self.proceed = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if purpose == 'translation':
            self.consent.toggled.connect(self.proceed.setEnabled)
        else:
            self.count_timer = QTimer(self)
            self.count_timer.setSingleShot(True)
            self.count_timer.setInterval(170)
            self.count_timer.timeout.connect(self.update_char_count)
            for entry in (self.start, self.end, self.char_limit):
                entry.textChanged.connect(self.schedule_char_count)
            self.consent.toggled.connect(self.update_char_count)
            self.schedule_char_count()
        buttons.accepted.connect(self.accept);buttons.rejected.connect(self.reject);box.addWidget(buttons)

    def schedule_char_count(self):
        self.proceed.setEnabled(False)
        self.count_timer.start()

    def input_limit(self):
        value = self.char_limit.text()
        if not value.isascii() or not value.isdigit() or not self.char_limit.hasAcceptableInput():
            raise ValueError('AI 입력 글자 수 한도를 양의 정수로 입력하세요.')
        return int(value)

    def update_char_count(self):
        from .gpt_report import build_input

        self.proceed.setEnabled(False)
        if self.parent() is None or self.parent().session is None:
            self.char_count.setText('전사가 있는 세션을 열어 주세요.')
            return
        try:
            limit = self.input_limit()
            start, end = parse_timestamp(self.start.text()), parse_timestamp(self.end.text())
            data = build_input(self.parent().session, start, end, char_limit=None)
            count = len(json.dumps(data, ensure_ascii=False))
        except ValueError as exc:
            self.char_count.setText(str(exc))
            return
        text = f'현재 입력 {count:,}자 / 설정 한도 {limit:,}자'
        if count > limit:
            text += f' · {count - limit:,}자 초과'
        self.char_count.setText(text)
        self.proceed.setEnabled(self.consent.isChecked() and count <= limit)

class MainWindow(QMainWindow):
    def __init__(self, demo=None, *, defer_plot=False):
        super().__init__()
        self.setWindowTitle('면담 분석 스튜디오 · Multimodal Interview Studio'); self.resize(1450, 940)
        self.setMinimumSize(1150, 780)
        self.session = None; self.clock = None; self.region = None; self.running = False; self.ending = False
        self.video = self.audio = self.asr = self.report_worker = self.setup_worker = self.advanced = None
        self.video_model_worker = None
        self.speaker_worker = None
        self.speaker_source_available = False
        self.speaker_has_run = False
        self.report_blocker = ''
        self.tutorial_hidden = False
        self.tutorial = None
        self.ai_settings = None
        self.work_stage = ('', 0, 0)
        self.work_stage_started = None
        self.waiting_for_video = False
        self.preloaded_analyzer = None
        self.latest_pixmap = None
        self.preview_points = ()
        self.times = []; self.scores = []
        self.audio_manifest = []; self.duration = 0; self.selected_row = None
        self.ai_models=[];self.ai_balance=None;self.ai_model_id=None;self.face_worker=None;self.report_fields={}
        self.ai_writing=False
        self.graph_features={key:[] for key in ('head_yaw','head_pitch','yunet_yaw','yunet_pitch','jaw','torso_x')};self.graph_reason=''
        self.graph_gaps = ([], [])
        self.graph_zoom_gaps = ([], [])
        self.zoom_times = []
        self.graph_period = .125
        self.graph_dirty = False
        self.graph_full_range = True
        self.graph_series = (np.empty(0), np.empty(0))
        self.last_graph_draw = 0.
        self.events_dirty = False
        self.voice_rows = []
        self.last_events_draw = 0.
        self.plot = None
        self.graph_loader = None
        self.graph_threshold = 2.5
        self.graph_cursor = 0.
        self.analysis_completion_pending = False
        self.audio_capture_done = True
        self.video_capture_done = True
        self.transcription_done = True
        self.asr_recovery_started = False
        self.pause_pending = self.resuming = False
        self.interrupt_analysis = False
        self.cancelled_worker = None
        self.transcription_pending = False
        self.speaker_parameters = {}
        self.speaker_correcting = False
        self.starting = False
        self.resetting = False
        self.video_ready = False
        self.audio_ready = False
        self.countdown_step = 0
        self.countdown_timer = QTimer(self)
        self.countdown_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.countdown_timer.setInterval(1000)
        self.countdown_timer.timeout.connect(self.advance_countdown)
        startup_progress('메인 화면 구성 중', 86)
        self.build_ui()
        if not defer_plot:
            import pyqtgraph
            build_plot(self, pyqtgraph)
        startup_progress('사용자 설정 불러오는 중', 93)
        self.load_settings()
        self.timer = QTimer(self); self.timer.timeout.connect(self.tick); self.timer.start(400)
        if demo:
            startup_progress('면담 세션 불러오는 중', 96)
            self.open_session(demo)

    def load_plot(self):
        self.graph_loader = GraphLoader(self)
        self.graph_loader.finished.connect(self.finish_plot_loading)
        self.graph_loader.start()

    @Slot()
    def finish_plot_loading(self):
        loader = self.graph_loader
        if loader.module is not None:
            build_plot(self, loader.module)
            startup_progress('그래프 준비 완료')
        else:
            self.graph_placeholder.setText('그래프를 불러오지 못했습니다.')
            self.status(f'그래프 초기화 실패 · {loader.error}')
            startup_progress(f'그래프 초기화 실패 · {loader.error}', kind='warning')

    def card(self):
        card = QFrame(); card.setObjectName('card'); return card
    def button(self, text, callback, kind=''):
        b = QPushButton(text); b.clicked.connect(callback)
        if kind: b.setObjectName(kind)
        return b
    def table(self, columns):
        t = QTableWidget(0, len(columns)); t.setHorizontalHeaderLabels(columns)
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection);t.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel);t.setAlternatingRowColors(True);t.verticalHeader().hide(); t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        t.horizontalHeader().setStretchLastSection(True); t.setWordWrap(True)
        t.setTextElideMode(Qt.TextElideMode.ElideNone);t.verticalHeader().setMinimumSectionSize(36)
        t.horizontalHeader().sectionResized.connect(lambda:QTimer.singleShot(0,t.resizeRowsToContents))
        return t
    def build_ui(self):
        from .workspace_v2 import build_workspace
        build_workspace(self)

    def show_analysis_settings(self):
        self.analysis_dialog.exec()
    def show_report_settings(self):
        from .workspace_v2 import edit_report_fields
        edit_report_fields(self)
    def navigate_transcript(self,direction):
        if self.running or self.ending:
            return
        table=self.events_table if self.tabs.currentWidget() is self.events_table else self.transcript_table
        self.tabs.setCurrentWidget(table)
        count=table.rowCount()
        if not count:return
        row=0 if direction=='first' else max(0,min(count-1,table.currentRow()+direction))
        table.selectRow(row)
        table.scrollToItem(table.item(row,0))
    def check_face(self):
        if self.running or self.ending or self.busy():return
        if not self.region:self.choose_region()
        if not self.region:return
        from .workers import FaceCheckWorker
        self.face_worker=FaceCheckWorker(self.region)
        self.face_worker.frame.connect(self.show_frame)
        self.face_worker.completed.connect(self.face_checked)
        self.face_worker.failed.connect(lambda message:QMessageBox.information(self,'측정 점검',message))
        self.face_worker.finished.connect(self.tick)
        self.face_worker.start();self.status('현재 캡처 화면의 얼굴 검출을 점검합니다.')
        self.tick()
    def face_checked(self,info):
        label='검출됨' if info.get('face_landmarks') else '부분 검출' if info.get('face_detected') else '미검출'
        self.stats['quality'].setText(label);self.status(info['message'])
    def run_translation(self):
        if not self.session or self.running or self.ending or self.busy():return
        if not self.ai_models and self.show_ai_settings() is not None:
            self.status('AI 연결 설정을 마친 뒤 한국어 번역 실행을 누르세요.')
            return
        if self.ai_model_id not in {m['id'] for m in self.ai_models}:return
        if not self.ai_balance or not self.ai_balance['allowed']:
            QMessageBox.information(self,'BAZE 번역','AI 연결 설정에서 기관 지급 크레딧과 구매 잔액을 확인하세요.');return
        dialog=AIReportDialog(self.duration,self.ai_model_id,self,purpose='translation')
        if dialog.exec()!=QDialog.DialogCode.Accepted:dialog.deleteLater();return
        try:
            start,end=parse_timestamp(dialog.start.text()),parse_timestamp(dialog.end.text())
            if end<=start:raise ValueError('종료 시간은 시작 시간보다 뒤여야 합니다.')
            rows=[r for r in self.session.rows('transcript') if r['end']>=start and r['start']<=end and not r['translation'].strip()]
            if not rows:raise ValueError('선택 구간에 번역되지 않은 문장이 없습니다.')
        except ValueError as exc:
            QMessageBox.information(self,'한국어 번역',str(exc));dialog.deleteLater();return
        dialog.deleteLater()
        from .workers import BazeTranslationWorker
        worker=BazeTranslationWorker(self.session,rows,self.ai_model_id);self.advanced=worker
        worker.status.connect(self.status);worker.failed.connect(lambda text:QMessageBox.information(self,'번역 중단',text))
        worker.progress.connect(self.update_work_progress)
        worker.finished.connect(lambda:self.translation_finished(worker))
        self.work_stage = ('번역 준비', 0, 0)
        worker.start()
        self.tick()
    def translation_finished(self,worker):
        self.refresh_transcript()
        if worker.succeeded:
            self.status('번역을 저장했습니다. PDF 작성을 누르면 보고서에 반영됩니다.')
        self.tick()

    def refresh_audio(self):
        self.audio_devices.clear()
        selected=0
        for i,d in enumerate(devices()):
            label = d['name'] + (' · Windows 기본값' if d.get('default') else '')
            self.audio_devices.addItem(label, d)
            if d.get('default'):selected=i
        if self.audio_devices.count():self.audio_devices.setCurrentIndex(selected)
        if not self.audio_devices.count(): self.audio_devices.addItem('PC 재생음 장치를 찾지 못했습니다.', None)
    @Slot(str)
    def status(self, message):
        self.status_label.setText(message)
        self.status_label.setToolTip(message)
        if self.log_box.document().lastBlock().text() != message:
            self.log_box.append(message)
    def load_settings(self):
        try:
            data = json.loads((ROOT/'settings.local.json').read_text(encoding='utf-8'))
            self.region = data.get('region') if data.get('monitor_confirmed') else None
            self.audio_source.setCurrentIndex(max(0, self.audio_source.findData(data.get('audio_source', 'process'))))
            self.model.setCurrentText(data.get('post_analysis_whisper', DEFAULT_WHISPER_MODEL))
            self.fps.setCurrentIndex(max(0, self.fps.findData(data.get('analysis_fps', 8))))
            self.tutorial_hidden = data.get('tutorial_hidden', False)
            self.ai_model_id=data.get('ai_model_id');self.report_fields=data.get('report_fields',{})
            if self.region: self.show_region_label()
        except Exception: pass
    def save_settings(self):
        target=ROOT/'settings.local.json';temporary=target.with_suffix('.json.part')
        # Window handles only identify a live window during this app run.
        desktop = self.region if self.region and 'window' not in self.region else None
        temporary.write_text(json.dumps({'region':desktop,'monitor_confirmed':bool(desktop),'post_analysis_whisper':self.model.currentText(),'analysis_fps':self.fps.currentData(),'audio_source':self.audio_source.currentData(),'tutorial_hidden':self.tutorial_hidden,'ai_model_id':self.ai_model_id,'report_fields':self.report_fields},indent=2),encoding='utf-8');os.replace(temporary,target)
    def show_region_label(self):
        region = self.region
        origin = f'창 · {region["window"]["title"]}' if 'window' in region else '모니터 · 앞에 보이는 화면'
        self.region_label.setText(f'{region["width"]} × {region["height"]} · {origin}')
        self.capture_source.setText(origin)
        self.capture_source.setToolTip(origin)

    def launch_analysis_browser(self):
        from .analysis_browser import open_analysis_browser

        if self.running or self.ending:
            return
        try:
            open_analysis_browser(self.source.text())
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, '분석용 Edge', str(exc))
            return
        self.status('재생 창을 열었습니다. 분석용 창 열기에서 해당 창을 선택하세요.')
    def open_analysis_file(self):
        if self.running or self.ending:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, '분석용 영상 파일 열기', '', '영상 파일 (*.mp4 *.webm *.m4v *.mov *.ogv);;모든 파일 (*)')
        if path:
            self.source.setText(path)
            self.launch_analysis_browser()

    def show_tutorial(self):
        if self.tutorial is not None:
            self.tutorial.raise_()
            self.tutorial.activateWindow()
            return
        dialog = QDialog(self)
        self.tutorial = dialog
        dialog.setWindowTitle('튜토리얼')
        dialog.resize(720, 600)
        layout = QVBoxLayout(dialog)
        content = QTextEdit(dialog)
        content.setReadOnly(True)
        try:
            text = (RESOURCE_ROOT / 'templates' / 'quick_start.txt').read_text(encoding='utf-8')
        except (OSError, UnicodeError):
            text = '시작 안내를 읽을 수 없습니다. 프로그램 파일을 확인하세요.'
        content.setPlainText(text)
        layout.addWidget(content, 1)
        footer = QHBoxLayout()
        hide = QCheckBox('튜토리얼 다시 보지 않기')
        hide.setChecked(self.tutorial_hidden)
        footer.addWidget(hide)
        footer.addStretch()
        footer.addWidget(self.button('닫기', dialog.accept))
        layout.addLayout(footer)

        def save_preference(_):
            self.tutorial_hidden = hide.isChecked()
            self.save_settings()
            self.tutorial = None
            dialog.deleteLater()

        dialog.finished.connect(save_preference)
        dialog.show()

    def open_analysis_window(self):
        if self.running or self.ending or self.busy():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('분석용 창 열기')
        layout = QVBoxLayout(dialog)
        options = QDialogButtonBox()
        for label, action in (
                ('열려 있는 창 선택', lambda: self.choose_region(windows_only=True)),
                ('웹 주소 열기', self.launch_analysis_browser),
                ('로컬 영상 열기', self.open_analysis_file)):
            button = options.addButton(label, QDialogButtonBox.ButtonRole.ActionRole)
            button.clicked.connect(lambda checked=False, run=action: (dialog.accept(), run()))
        layout.addWidget(options)
        dialog.exec()
        dialog.deleteLater()

    def choose_region(self, *, windows_only=False):
        if self.running or self.ending: return
        try:
            dialog = RegionDialog(self, initial_region=self.region, windows_only=windows_only)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.region = dialog.region
                self.show_region_label()
                self.save_settings()
            dialog.deleteLater()
        except Exception as exc: QMessageBox.warning(self,'화면 캡처',str(exc))
    def prepare_models(self):
        if self.running or self.ending or self.busy(): return
        self.video_model_button.setEnabled(False)
        self.start_button.setEnabled(False)
        self.setup_worker = ModelSetupWorker(self.model.currentText())
        self.setup_worker.status.connect(self.status)
        self.setup_worker.finished.connect(self.model_setup_finished)
        self.setup_worker.start()

    @Slot()
    def model_setup_finished(self):
        self.video_model_button.setEnabled(True)
        self.start_button.setEnabled(True)
        if self.setup_worker is not self.cancelled_worker and self.setup_worker.succeeded and self.preloaded_analyzer is None:
            self.preload_video_model()
        self.tick()

    def preload_video_model(self):
        if self.running or self.ending or self.busy() or self.preloaded_analyzer is not None:
            return
        self.video_model_worker = VideoModelWorker()
        self.video_model_worker.finished.connect(self.video_model_loaded)
        self.video_model_button.setText('영상 모델 불러오는 중…')
        self.video_model_button.setEnabled(False)
        self.start_button.setEnabled(False)
        self.status('영상 모델을 메모리에 불러오는 중입니다.')
        self.video_model_worker.start()

    @Slot()
    def video_model_loaded(self):
        worker, self.video_model_worker = self.video_model_worker, None
        self.preloaded_analyzer, worker.analyzer = worker.analyzer, None
        error = worker.error
        worker.deleteLater()
        ready = self.preloaded_analyzer is not None
        self.video_model_button.setText('영상·음성 모델 준비 완료' if ready else '영상·음성 모델 준비')
        self.video_model_button.setEnabled(True)
        self.start_button.setEnabled(True)
        if worker is self.cancelled_worker:
            return
        if ready:
            self.status('영상 모델 준비 완료 · 분석 시작을 누르세요.')
        else:
            self.status(f'영상 모델 불러오기 실패 · {error}')
            QMessageBox.warning(self, '영상 모델 불러오기', error)

    def start(self):
        if self.running or self.ending: return
        if self.busy():return
        if not self.region:
            self.choose_region()
            if not self.region: return
        if not (MODEL_DIR/'face_landmarker.task').exists():
            QMessageBox.information(self,'모델 준비','먼저 영상·음성 모델 준비 버튼을 눌러주세요.'); return
        if self.with_audio.isChecked() and not (MODEL_DIR/f'whisper-{self.model.currentText()}'/'model.bin').exists():
            QMessageBox.information(self,'음성 모델',f'종료 후 자동 전사에 사용할 Whisper {self.model.currentText()} 모델을 준비하려면 영상·음성 모델 준비를 누르세요.'); return
        process_pid = self.region.get('window', {}).get('pid') if self.audio_source.currentData() == 'process' and sys.platform == 'win32' else None
        if self.with_audio.isChecked() and not process_pid and self.audio_devices.currentData() is None:
            QMessageBox.information(self,'오디오 장치','영상 재생음 장치를 선택하거나 음성 수집 옵션을 해제하세요.'); return
        try: offset = parse_timestamp(self.source_offset.text())
        except ValueError as exc: QMessageBox.information(self,'원본 시간',str(exc)); return
        self.release_session()
        self.session = Session.new(SESSION_DIR, {'source': self.source.text(), 'region': self.region,
            'whisper':self.model.currentText(), 'language':self.language.currentData(), 'device':self.device.currentData(),
            'fps':self.fps.currentData(), 'baseline_seconds':self.baseline_seconds.value(), 'threshold':self.threshold.value(), 'source_offset':offset,
            'time_mapping':[{'session':0,'source':offset}], 'app_version':__version__, 'audio_enabled':self.with_audio.isChecked(),'audio_source':'process' if process_pid else 'endpoint','report_fields':self.report_fields})
        self.clock = SessionClock(paused=True)
        self.running = self.starting = True
        self.video_ready = False
        self.countdown_step = 0
        self.clear_analysis_view()
        self.show_region_label()
        self.graph_period = 1 / self.fps.currentData()
        self.graph_reason = '재생 신호 대기'
        self.show_baseline_progress((0, self.baseline_seconds.value(), 0))
        self.capture_rate.setText('캡처 준비 중')
        self.preview.setText('선택한 소스 연결 중' if self.preloaded_analyzer else '영상 모델 로딩 중')
        self.playback_guide.setText('영상을 일시정지해 두세요. 여섯 번째 신호음에 영상 재생 버튼을 누르세요.')
        self.playback_guide.show()
        self.set_graph_threshold(self.threshold.value())
        self.set_controls(True)
        self.restart_button.setEnabled(True)
        self.pause_button.setEnabled(False)
        self.reset_button.setEnabled(False)
        self.asr = self.audio = None
        queued = Qt.ConnectionType.QueuedConnection
        self.audio_capture_done = not self.with_audio.isChecked()
        self.audio_ready = self.audio_capture_done
        self.transcription_done = True
        self.asr_recovery_started = False
        self.video_capture_done = False
        if self.with_audio.isChecked():
            audio_options = {'process_pid': process_pid} if process_pid else {}
            self.audio = AudioRecorder(self.session, self.clock, self.audio_devices.currentData(), **audio_options)
            self.audio.status.connect(self.audio_capture_status, queued)
            self.audio.ready.connect(self.audio_stream_ready, queued)
            self.audio.chunk.connect(self.audio_chunk, queued)
            self.audio.recording_status.connect(self.recording_status, queued)
            self.audio.pause_saved.connect(self.audio_pause_saved, queued)
            self.audio.finished.connect(self.audio_finished, queued)
        self.video = CaptureWorker(self.session,self.clock,self.region,self.fps.currentData(),self.baseline_seconds.value(),self.threshold.value(),analyzer=self.preloaded_analyzer)
        self.preloaded_analyzer = None
        self.video_model_button.setText('영상·음성 모델 준비')
        self.video.frame.connect(self.show_frame, queued)
        self.video.measurement.connect(self.measurement, queued)
        self.video.event.connect(self.mark_events_dirty, queued)
        self.video.status.connect(self.status, queued)
        self.video.source_failed.connect(self.window_capture_failed, queued)
        self.video.rate.connect(self.update_capture_rate, queued)
        self.video.ready.connect(self.video_stream_ready, queued)
        self.video.finished.connect(self.video_finished, queued)
        if self.audio:
            self.audio.start()
        self.video.start()
        self.status('세션 생성 · '+str(self.session.folder))
        self.tick()

    def clear_analysis_view(self):
        self.duration = 0
        self.audio_manifest = []
        self.waiting_for_video = False
        self.reference_input.clear()
        self.interrupt_analysis = False
        self.transcription_pending = False
        self.speaker_has_run = False
        self.times = []
        self.scores = []
        self.zoom_times = []
        self.graph_features = {key: [] for key in self.graph_features}
        self.graph_reason = ''
        self.show_baseline_progress(None)
        self.graph_full_range = True
        self.update_graph()
        self.capture_rate.clear()
        self.pause_pending = self.resuming = False
        self.audio_last_signal = None
        self.audio_has_sound = False
        self.audio_buffer_seconds = 0.
        self.audio_recording_failed = False
        self.set_audio_status('대기', '대기')
        self.latest_pixmap = None
        self.preview_points = ()
        self.preview.setText('영상 영역을 선택하고 측정 점검을 실행하세요.')
        self.graph_cursor = 0.
        if self.plot is not None:
            self.cursor.setValue(0.)
        for key, value in [('elapsed', '00:00:00'), ('quality', '대기'), ('speech', '0 / 0')]:
            self.stats[key].setText(value)
        self.transcript_rows = []
        self.event_rows = []
        self.voice_rows = []
        self.events_dirty = False
        for table in (self.transcript_table, self.speaker_review_table, self.events_table,
                      self.bookmarks_table, self.voice_table):
            table.setRowCount(0)
        self.tabs.setTabText(self.tabs.indexOf(self.speaker_review_table), '역할 확인 필요')
        self.gpt_box.setPlainText(AI_HELP)
        self.detail.setText('분석 종료 후 자동 전사 · 원본과 대조 후 확정하세요.')
        self.log_box.clear()
        self.open_pdf_button.setToolTip('')

    @Slot()
    def video_stream_ready(self):
        self.video_ready = True
        self.start_countdown()

    @Slot()
    def audio_stream_ready(self):
        self.audio_ready = True
        self.start_countdown()

    def start_countdown(self):
        if self.starting and self.video_ready and self.audio_ready and not self.countdown_timer.isActive():
            self.countdown_timer.start()

    @Slot()
    def advance_countdown(self):
        if not (self.starting or self.resuming):
            return
        self.countdown_step += 1
        final = self.countdown_step == 6
        if final:
            self.countdown_timer.stop()
            self.playback_guide.setText('지금 영상의 재생 버튼을 누르세요.')
        else:
            self.playback_guide.setText(f'신호음 {self.countdown_step} / 6 · 마지막 소리에 영상 재생')
        self.playback_guide.repaint()
        self.play_countdown_tone(final)
        if final:
            resumed = self.resuming
            self.starting = self.resuming = False
            self.clock.resume()
            self.resume_button.setEnabled(False)
            self.pause_button.setEnabled(True)
            self.reset_button.setEnabled(True)
            if resumed:
                self.session.log(self.clock.elapsed(), 'resume')
            self.status(f'분석 {"재개" if resumed else "시작"} · 지금 영상의 재생 버튼을 누르세요.')
            session = self.session
            QTimer.singleShot(3000, self, lambda: self.playback_guide.hide()
                              if self.session is session and not self.resuming else None)
        self.update_work_status()

    def play_countdown_tone(self, final):
        if sys.platform == 'win32':
            import winsound
            try:
                winsound.Beep(1320 if final else 880, 90)
                return
            except RuntimeError:
                pass
        QApplication.beep()

    @Slot(str)
    def audio_capture_status(self, message):
        if message.startswith('오디오 수집 실패'):
            self.audio_recording_failed = True
        self.status(message)

    @Slot(bool, float)
    def recording_status(self, audible, buffered):
        self.audio_last_signal = time.monotonic()
        self.audio_has_sound = audible
        self.audio_buffer_seconds = buffered

    @Slot()
    def audio_finished(self):
        # Queued WAV notifications, including the final flush, precede finished.
        self.audio_buffer_seconds = 0.
        self.audio_capture_done = True
        if self.pause_pending:
            self.audio_pause_saved()
        self.audio_stream_ready()
        self.capture_finished()

    @Slot()
    def video_finished(self):
        self.video_capture_done = True
        self.capture_finished()

    @Slot(float, str)
    def update_capture_rate(self, fps, backend):
        self.waiting_for_video = fps <= 0
        self.capture_rate.setText(f'{backend} · 분석 {fps:.1f} / {self.fps.currentData()} FPS')
    @Slot(str)
    def window_capture_failed(self, message):
        self.capture_rate.setText('창 캡처 중단')
        self.status(message)
    def set_controls(self, active):
        self.start_button.setEnabled(not active); self.pause_button.setEnabled(active); self.stop_button.setEnabled(active)
        self.resume_button.setEnabled(False)
        for widget in (self.region_button,self.model,self.language,self.device,self.fps,self.threshold,self.baseline_seconds,self.with_audio,self.audio_source,self.audio_devices,self.source,self.source_offset): widget.setEnabled(not active)
        self.input_panel.setEnabled(not active);self.face_check_button.setEnabled(not active)
        self.video_model_button.setEnabled(not active)
        self.analysis_browser_button.setEnabled(not active)
        self.report_button.setEnabled(not active); self.translate_button.setEnabled(not active);self.gpt_button.setEnabled(not active)
    def pause(self):
        if not self.running or self.starting or self.resuming or self.clock.paused:
            return
        self.clock.pause()
        self.session.log(self.clock.elapsed(), 'pause')
        self.pause_button.setEnabled(False)
        self.playback_guide.hide()
        self.pause_pending = self.audio is not None and not self.audio_capture_done
        if self.pause_pending:
            self.audio.flush_requested.set()
            self.status('일시정지 · 마지막 녹음 구간을 저장 중입니다. 원본 영상도 정지하세요.')
        else:
            self.audio_pause_saved()
        self.tick()

    @Slot()
    def audio_pause_saved(self):
        if not self.running or self.starting or self.resuming or not self.clock.paused:
            return
        self.pause_pending = False
        self.resume_button.setEnabled(True)
        if self.audio_recording_failed:
            message = '일시정지 · 녹음 오류를 로그에서 확인하세요.'
        elif self.audio is None:
            message = '일시정지 · 분석 재개를 누를 수 있습니다.'
        else:
            message = '일시정지 · WAV 저장 완료 · 분석 종료 시 전사합니다.'
        self.status(message)
        self.tick()

    def resume_analysis(self):
        if not self.running or self.starting or self.resuming or self.pause_pending or not self.clock.paused:
            return
        self.resuming = True
        self.countdown_step = 0
        self.resume_button.setEnabled(False)
        self.playback_guide.setText('영상은 정지 상태로 두고 여섯 번째 신호음에 다시 재생하세요.')
        self.playback_guide.show()
        self.countdown_timer.start()
        self.status('분석 재개 준비 · 여섯 번째 신호음에 원본 영상을 재생하세요.')
        self.tick()

    def reset_baseline(self):
        if self.running and self.video:
            self.video.reset_baseline(); self.session.log(self.clock.elapsed(),'사용자 기준선 재수집'); self.status('새 기준선 수집 요청')
            self.show_baseline_progress((0, self.baseline_seconds.value(), 0))
    def set_source_time(self):
        if not self.session or self.starting or self.resuming:return
        if self.running and not self.clock.paused:
            QMessageBox.information(self,'원본 시간 매핑','분석을 일시정지한 뒤 원본 재생 위치를 지정하세요.');return
        value, ok = QInputDialog.getText(self,'원본 시간 매핑','현재 원본 재생 위치 (HH:MM:SS)',text='00:00:00')
        if ok:
            try:
                source = parse_timestamp(value); t = self.clock.elapsed() if self.running else self.duration
                mapping = self.session.meta().get('time_mapping',[]); mapping.append({'session':t,'source':source}); self.session.set_meta('time_mapping',mapping)
                self.session.log(t,f'원본 재생시간 매핑: {timestamp(source)}')
                if self.running and self.video:self.video.reset_baseline()
                self.status('원본 시간 매핑 저장 · 구간 변경 시 새 기준선을 수집합니다.'
                            if self.running else '원본 시간 매핑을 저장했습니다.')
            except ValueError as exc: QMessageBox.warning(self,'시간 형식',str(exc))
    @Slot(str, float, float)
    def audio_chunk(self,path,start,duration):
        self.audio_manifest.append([Path(path).name,start,duration]); self.session.set_meta('audio_chunks',self.audio_manifest)
        self.audio_buffer_seconds = 0.
    def stop(self):
        if not self.running:return
        if self.starting and not self.interrupt_analysis:
            self.reset_analysis()
            return
        self.running=False; self.ending=True; self.duration=self.clock.elapsed()
        self.starting = self.resuming = False
        self.countdown_timer.stop()
        self.resume_button.setEnabled(False)
        self.playback_guide.hide()
        self.session.set_meta('duration',self.duration); self.session.set_meta('status','finishing')
        self.stop_button.setEnabled(False); self.pause_button.setEnabled(False); self.reset_button.setEnabled(False)
        if self.video:self.video.stop()
        if self.audio:self.audio.stop()
        self.status('수집 중단 · 저장 중인 기록을 정리합니다.' if self.interrupt_analysis else
                    '수집 종료 중 · 마지막 녹음을 저장하고 자동 전사를 준비합니다.')
        self.tick()
        self.capture_finished()

    def background_work(self):
        return next((worker for worker in (self.report_worker, self.speaker_worker, self.advanced,
                                           self.setup_worker, self.video_model_worker, self.face_worker)
                     if worker and worker.isRunning()), None)

    def cancel_active_work(self):
        if self.running or self.ending:
            if self.resetting or self.interrupt_analysis:
                return
            self.interrupt_analysis = True
            if self.running:
                self.stop()
            else:
                if self.asr is not None:
                    self.asr.cancel()
                self.status('작업 중단 요청 · 완료된 기록을 보존합니다.')
                self.capture_finished()
            self.tick()
            return
        worker = self.background_work()
        if worker and self.cancelled_worker is None:
            self.cancelled_worker = worker
            worker.finished.connect(self.cancelled_work_finished)
            worker.requestInterruption()
            self.status('작업 중단 요청 · 현재 처리 단위를 정리합니다.')
            self.tick()

    @Slot()
    def cancelled_work_finished(self):
        self.cancelled_worker = None
        self.status('작업을 중단했습니다. 완료된 기록은 저장되어 있습니다.')
        self.tick()

    def resume_transcription(self):
        if not self.session or self.running or self.ending or self.busy():
            return
        self.audio_manifest = self.session.meta().get('audio_chunks') or []
        if not self.untranscribed_audio():
            return
        self.ending = True
        self.asr = None
        self.audio = None
        self.audio_capture_done = self.video_capture_done = self.transcription_done = True
        self.interrupt_analysis = self.asr_recovery_started = False
        self.set_controls(True)
        for button in (self.stop_button, self.pause_button):
            button.setEnabled(False)
        self.session.set_meta('status', 'finishing')
        self.capture_finished()
        self.tick()

    def reset_analysis(self):
        if self.resetting or not self.session:
            return
        if not (self.running or self.ending) and self.busy():
            return
        if not self.running and not self.ending:
            self.finish_reset()
            return
        self.resetting = True
        self.running = self.starting = self.resuming = False
        self.resume_button.setEnabled(False)
        self.ending = True
        self.countdown_timer.stop()
        self.playback_guide.hide()
        self.stop_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.reset_button.setEnabled(False)
        self.restart_button.setEnabled(False)
        self.session.set_meta('duration', self.clock.elapsed())
        self.session.set_meta('status', 'reset')
        if self.video:
            self.video.stop()
        if self.audio:
            self.audio.stop()
        if self.asr:
            self.asr.cancel()
        self.status('분석 초기화 중 · 영상과 음성 작업을 정리하고 있습니다.')
        self.capture_finished()

    def finish_reset(self):
        capture_error = self.session.meta().get('capture_error') if self.resetting else None
        self.release_session()
        self.video = self.audio = self.asr = self.clock = None
        self.running = self.ending = self.starting = self.resetting = False
        self.analysis_completion_pending = False
        self.clear_analysis_view()
        self.set_graph_threshold(self.threshold.value())
        self.set_controls(False)
        self.reset_button.setEnabled(False)
        self.pause_button.setText('일시정지')
        self.tabs.setCurrentWidget(self.transcript_table)
        self.tick()
        if capture_error:
            self.status(f'분석을 초기화했습니다. 영상 캡처 오류 · {capture_error}')
        else:
            self.status('분석을 초기화했습니다. 영상을 시작 위치에 두고 분석 시작을 누르세요.')

    @Slot()
    def capture_finished(self):
        if self.running and self.video_capture_done:
            self.stop()
            return
        if not self.ending:return
        if not self.audio_capture_done or not self.video_capture_done:return
        if not self.transcription_done:
            return
        if self.resetting:
            self.finish_reset()
            return
        if self.interrupt_analysis:
            self.finish_session()
            return
        pending = self.untranscribed_audio()
        if pending and self.asr is None:
            self.transcribe_saved_audio(pending, '녹음 저장 완료 · 자동 전사 시작')
            return
        if self.audio_manifest:
            if pending and not self.asr_recovery_started:
                self.asr_recovery_started = True
                self.start_transcription(pending, self.asr.model_name, self.asr.language, 'cpu',
                                         f'전사가 완료되지 않은 {len(pending)}개 음성 파일을 CPU로 다시 처리합니다.')
                return
            self.session.set_meta('asr_failed_chunks', [name for name, _, _ in pending])
        self.finish_session()

    def untranscribed_audio(self):
        completed = self.session.transcribed_chunks() if self.audio_manifest else set()
        return [(name, start, duration) for name, start, duration in self.audio_manifest if name not in completed]

    def transcribe_saved_audio(self, chunks, message):
        metadata = self.session.meta()
        model = metadata.get('whisper', DEFAULT_WHISPER_MODEL)
        self.start_transcription(chunks, model, metadata.get('language'), metadata.get('device', 'cpu'),
                                 f'{message} · Whisper {model}')

    def start_transcription(self, chunks, model, language, device, message):
        self.transcription_done = False
        worker = self.asr = Transcriber(self.session, model, language, device)
        worker.status.connect(self.status)
        worker.finished.connect(self.asr_finished)
        for name, start, duration in chunks:
            worker.submit(str(self.session.folder / 'audio' / name), start, duration)
        worker.finish()
        self.status(message)
        worker.start()

    @Slot()
    def asr_finished(self):
        self.transcription_done = True
        self.capture_finished()
    def finish_session(self):
        if not self.ending:return
        self.ending=False; self.set_controls(False); self.pause_button.setText('일시정지')
        self.show_baseline_progress(None)
        capture_error = self.session.meta().get('capture_error')
        interrupted = self.interrupt_analysis
        self.interrupt_analysis = False
        self.transcription_pending = bool(self.untranscribed_audio())
        self.session.set_meta('status', 'interrupted' if capture_error or interrupted else 'completed')
        self.session.set_meta('audio_chunks', self.audio_manifest)
        self.show_saved_audio_status(self.session.meta())
        self.update_graph()
        self.refresh_transcript()
        self.refresh_events()
        self.analysis_completion_pending = not capture_error and not interrupted
        if interrupted:
            self.status('작업 중단 완료 · 저장된 영상 측정과 원음을 보존했습니다.')
        self.analysis_ready()
        self.tick()

    def analysis_ready(self):
        if not self.analysis_completion_pending:
            return
        self.analysis_completion_pending = False
        message = '분석이 완료되었습니다. 전사 기록을 확인하고 필요한 후속 작업을 실행하세요.'
        missing = self.session.meta().get('asr_failed_chunks', [])
        if missing:
            message += f' 음성 파일 {len(missing)}개의 전사에 실패했습니다. 원음은 저장됐습니다.'
        self.status(message)
        notice = QMessageBox(QMessageBox.Icon.Information, '분석 완료', message,
                             QMessageBox.StandardButton.Ok, self)
        notice.setWindowModality(Qt.WindowModality.NonModal)
        notice.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        notice.show()

    def edit_speaker_options(self):
        from .diarization import SPEAKER_DEFAULTS
        from .workspace_v2 import stepper

        dialog = QDialog(self)
        dialog.setWindowTitle('화자 분리 설정')
        form = QFormLayout(dialog)
        settings = {}
        for key, label, limit, unit in (
            ('threshold', '자동 그룹 분리 임계값', 1.5, ''),
            ('min_duration_on', '최소 발화 길이', 5., ' 초'),
            ('min_duration_off', '같은 화자의 무음 연결 간격', 5., ' 초'),
        ):
            field = QDoubleSpinBox()
            field.setRange(0., limit)
            field.setDecimals(3)
            field.setSingleStep(.05)
            field.setSuffix(unit)
            field.setValue(self.speaker_parameters.get(key, SPEAKER_DEFAULTS[key]))
            form.addRow(label, stepper(field))
            settings[key] = field
        settings['threshold'].stepper_holder.setEnabled(not int(self.speaker_count_input.text() or '0'))
        text = QLabel('임계값은 화자 수가 자동일 때 적용합니다. 설정은 다음 화자 분리부터 사용됩니다.')
        text.setWordWrap(True)
        form.addRow(text)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel |
                                   QDialogButtonBox.StandardButton.RestoreDefaults)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText('적용')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('취소')
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).setText('기본값')
        def restore():
            for key, field in settings.items():
                field.setValue(SPEAKER_DEFAULTS[key])
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(restore)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.speaker_parameters = {key: field.value() for key, field in settings.items()}
            self.save_settings()
        dialog.deleteLater()

    def run_speaker_diarization(self):
        if not self.session or self.running or self.ending or self.busy():
            return
        if not self.session.meta().get('audio_chunks') or not self.session.rows('transcript'):
            self.status('화자 분리에 사용할 저장 음성과 전사가 필요합니다.')
            return
        speaker_count = int(self.speaker_count_input.text() or '0')
        self.speaker_worker = SpeakerWorker(self.session, speaker_count, denoise=self.speaker_denoise_input.isChecked(),
                                           parameters=self.speaker_parameters.copy())
        self.speaker_worker.status.connect(self.status)
        self.speaker_worker.progress.connect(self.update_work_progress)
        self.work_stage = ('저장 원음 준비', 0, 0)
        self.speaker_worker.finished.connect(self.speaker_diarization_finished)
        self.speaker_button.setText('화자 분리 중…')
        self.start_button.setEnabled(False)
        self.status('저장 음성의 화자 분리를 준비하는 중입니다.')
        self.speaker_worker.start()
        self.tick()

    @Slot()
    def speaker_diarization_finished(self):
        worker, self.speaker_worker = self.speaker_worker, None
        error, reviews = worker.error, worker.reviews
        worker.deleteLater()
        self.start_button.setEnabled(True)
        if error:
            message = f'화자 분리 실패 · {error}'
            self.status(message)
            self.refresh_transcript()
            notice = QMessageBox(QMessageBox.Icon.Warning, '화자 분리', message,
                                 QMessageBox.StandardButton.Ok, self)
            notice.setWindowModality(Qt.WindowModality.NonModal)
            notice.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            notice.show()
        else:
            self.refresh_transcript()
            meta = self.session.meta()
            requested = meta.get('speaker_count_requested')
            detected = meta.get('speaker_count_detected')
            diagnostics = meta.get('speaker_diagnostics') or {}
            selected = diagnostics.get('selected') or {}
            fixed_roles = selected.get('fixed_roles', [])
            known_roles = selected.get('known_roles') or selected.get('reference_roles', [])
            method = ('지정 역할 ' + ', '.join(fixed_roles) if fixed_roles else
                      '역할 배정 ' + ', '.join(known_roles) if known_roles else
                      f'{requested}명 지정' if requested else '인원 자동 추정')
            assigned = len({row['speaker'] for row in self.transcript_rows
                            if automatic_speaker(row['speaker']) or row['speaker'] in (fixed_roles or known_roles)})
            comparison = ' · 원음 비교 후 원음 적용' if diagnostics.get('raw') and not meta.get('speaker_denoise') else ''
            self.status(f'화자 분리 완료 · {method} / 모델 그룹 {detected}개 · 전사 배정 그룹 {assigned}개 · 확인 필요 {reviews}줄{comparison}')
        self.tick()

    def run_speaker_correction(self):
        if not self.session or self.running or self.ending or self.busy() or not self.speaker_has_run:
            return
        if not self.ai_model_id:
            QMessageBox.information(self, 'AI 화자 분리 교정', 'AI 모델 사용 설정에서 모델을 선택하세요.')
            return
        consent = QMessageBox.question(
            self, 'AI 화자 분리 교정',
            f'sherpa-onnx 모델로 화자 분리 후 저장된 전사 발췌문과 화자 배정 힌트를 BAZE Gateway의 {self.ai_model_id} 모델로 전송합니다.\n'
            '기관 지급 크레딧을 사용합니다. 문맥 교정을 실행하시겠습니까?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if consent != QMessageBox.StandardButton.Yes:
            return
        self.speaker_correcting = True
        self.speaker_worker = SpeakerCorrectionWorker(self.session, self.ai_model_id)
        self.speaker_worker.status.connect(self.status)
        self.speaker_worker.progress.connect(self.update_work_progress)
        self.speaker_worker.finished.connect(self.speaker_correction_finished)
        self.work_stage = ('전사 문맥 대조 준비', 0, 0)
        self.start_button.setEnabled(False)
        self.status('AI 화자 분리 교정을 준비하는 중입니다.')
        self.speaker_worker.start()
        self.tick()

    @Slot()
    def speaker_correction_finished(self):
        worker, self.speaker_worker = self.speaker_worker, None
        self.speaker_correcting = False
        if worker.error and worker.checked_batches:
            message = f'AI 화자 교정 일부 완료 · {worker.changed}개 배정 변경 · {worker.error} · 로그 확인'
        elif worker.error:
            message = f'AI 화자 교정 실패 · sherpa-onnx 결과 사용 · {worker.error}'
        elif worker.skipped:
            message = 'AI 화자 교정 대상 없음 · 문맥을 비교할 화자 그룹 또는 발화가 부족합니다.'
        else:
            message = f'AI 화자 교정 완료 · {worker.changed}개 배정 변경 · 화자 역할과 교정 근거를 확인하세요.'
        if worker.rejected:
            message += f' · 근거 검증 미통과 {worker.rejected}건'
        worker.deleteLater()
        self.start_button.setEnabled(True)
        self.refresh_transcript()
        self.status(message)
        self.tick()

    def set_audio_status(self, input_state, storage_state):
        message = f'오디오 입력 · {input_state}\n오디오 저장 · {storage_state}'
        if self.audio_status_label.text() != message:
            self.audio_status_label.setText(message)

    def update_recording_status(self):
        if self.audio is None:
            self.set_audio_status('꺼짐', '꺼짐')
            return
        saved = f'WAV {len(self.audio_manifest)}개 저장됨'
        if self.audio_recording_failed:
            self.set_audio_status('수집 오류 · 로그 확인', saved + ' · 녹음 중단')
        elif self.audio_capture_done:
            self.set_audio_status('종료', saved)
        elif self.ending:
            self.set_audio_status('종료 중', saved + ' · 마지막 구간 저장 중')
        elif not self.audio_ready:
            self.set_audio_status('녹음 소스 연결 중', '대기')
        elif self.starting:
            self.set_audio_status('재생 신호 대기', '대기')
        elif getattr(self.clock, 'paused', False):
            self.set_audio_status('일시정지', saved + (' · 마지막 구간 저장 중' if self.pause_pending else ' · 저장 완료'))
        else:
            if self.audio_last_signal is None or time.monotonic() - self.audio_last_signal >= 1.:
                signal = '재생음 신호 대기'
            else:
                signal = '재생음 감지' if self.audio_has_sound else '무음 입력'
            self.set_audio_status(signal, saved + f' · {self.audio_buffer_seconds:.1f}초 수집 중')

    def show_saved_audio_status(self, metadata):
        chunks = len(metadata.get('audio_chunks') or [])
        if metadata.get('audio_enabled', bool(chunks)):
            signal = '수집 오류 · 로그 확인' if metadata.get('audio_capture_error') else '종료'
            if chunks:
                sentences = len(self.session.rows('transcript'))
                saved = f'WAV {chunks}개 저장됨 · 전사 {sentences}문장'
            else:
                saved = '저장된 원음 없음 · 재생 장치 확인'
            self.set_audio_status(signal, saved)
        else:
            self.set_audio_status('꺼짐', '꺼짐')
    @Slot(object, object)
    def show_frame(self, frame, points):
        self.latest_pixmap = image_pixmap(frame)
        self.preview_points = points
        self.update_preview()

    def update_preview(self):
        if not self.latest_pixmap:
            return
        pixmap = self.latest_pixmap.scaled(self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation)
        if self.preview_points and not pixmap.isNull():
            width, height = pixmap.width() - 1, pixmap.height() - 1
            with QPainter(pixmap) as painter:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                painter.setPen(QPen(QColor('#101E30'), 1))
                for x, y, kind in self.preview_points:
                    if 0 <= x <= 1 and 0 <= y <= 1:
                        painter.setBrush(PREVIEW_POINT_COLORS[kind])
                        painter.drawEllipse(QPointF(x * width, y * height), 2.5, 2.5)
        self.preview.setPixmap(pixmap)
    def eventFilter(self, obj, event):
        if obj is getattr(self,'preview',None) and event.type()==QEvent.Type.Resize:
            self.update_preview()
        return super().eventFilter(obj,event)
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'preview'):self.update_preview()
    def show_baseline_progress(self, progress):
        if progress is None:
            self.baseline_indicator.hide()
            return
        elapsed, target, samples = progress
        message = f'기준선 수집 · {min(elapsed, target)} / {target}초'
        if not samples:
            message += ' · 유효 측정 대기'
        elif elapsed >= target:
            message += ' · 유효 표본 추가 수집 중'
        if self.baseline_indicator.text() != message:
            self.baseline_indicator.setText(message)
        if self.baseline_indicator.isHidden():
            self.baseline_indicator.show()

    @Slot(float, object)
    def measurement(self,t,data):
        self.waiting_for_video = False
        tracked = data.get('tracking', 'tracked' if data['quality'] >= .55 else 'missing') == 'tracked'
        self.times.append(t); self.scores.append(data['score'] if tracked and data['score'] is not None else np.nan)
        for key,values in self.graph_features.items():
            value=data.get('features',{}).get(key)
            values.append(float(value) if tracked and value is not None and np.isfinite(value) else np.nan)
        self.graph_reason = data['reason']
        if self.running and 'baseline_progress' in data:
            self.show_baseline_progress(data['baseline_progress'])
        if self.running:
            self.graph_dirty = True
        else:
            self.update_graph()
        tracking = data.get('tracking')
        if tracking == 'zoom':
            self.zoom_times.append(t)
        self.stats['quality'].setText('미검출 · 줌' if tracking == 'zoom' else '안정화 중' if tracking == 'reacquiring'
                                      else '검출됨' if data.get('vision', {}).get('face_landmarks')
                                      else '부분 검출' if data['quality'] >= .55 else '미검출')
    def graph_changed(self,*args):
        self.update_graph();self.fit_graph()
    def update_graph(self):
        self.graph_dirty = False
        if self.plot is None:
            return
        key=self.graph_metric.currentData();values=self.scores if key=='score' else self.graph_features[key]
        self.last_graph_draw = time.monotonic()
        origin, end_time = 0., self.duration
        if self.graph_full_range or not self.times:
            first, last = 0, len(self.times)
        else:
            if self.graph_live.isChecked():
                self.track_latest_graph()
            left, right = self.plot.viewRange()[0]
            first = max(0, bisect_left(self.times, left) - 1)
            last = min(len(self.times), bisect_right(self.times, right) + 1)
            origin = max(0., min(left, self.times[first]))
            end_time = min(self.duration, max(right, self.times[last - 1]))
        x = np.asarray(self.times[first:last], dtype=float)
        y = np.asarray(values[first:last], dtype=float)
        self.graph_series = x, y
        valid = np.isfinite(x) & np.isfinite(y)
        # The blue line joins consecutive measurements; separate items draw the gaps.
        connections=np.zeros(len(x),dtype=bool)
        if len(x)>1:connections[:-1]=valid[:-1]&valid[1:]&(np.diff(x)<=TRACKING_GAP_SECONDS)&(np.diff(x)>0)
        isolated=valid&~connections&~np.r_[False,connections[:-1]] if len(x) else valid
        self.curve.setData(x,y,connect=connections);self.graph_points.setData(x[isolated],y[isolated])
        self.graph_gaps = unmeasured_intervals(x, ~valid, self.graph_period, end_time, origin=origin)
        self.graph_zoom_gaps = ([], [])
        if len(x) and self.zoom_times:
            zooms = self.zoom_times[bisect_left(self.zoom_times, x[0]):bisect_right(self.zoom_times, x[-1])]
            if zooms:
                self.graph_zoom_gaps = unmeasured_intervals(x, np.isin(x, zooms), self.graph_period,
                                                           origin=origin, samples_only=True)
        self.update_missing_line()
        self.plot.setLabel('left','변화 점수' if key=='score' else self.graph_metric.currentText())
        self.limit_line.setVisible(key=='score');has_measurements = valid.any();self.graph_empty.setVisible(not has_measurements)
        if not has_measurements:
            state = self.graph_reason or '측정값 대기'
            self.graph_empty.setText(state if key == 'score' else '선택한 특징의 유효 측정값이 없습니다.')
        if self.graph_full_range:
            self.fit_graph()

    def graph_x_changed(self, *_):
        if not self.graph_full_range and not self.graph_live.isChecked():
            self.graph_dirty = True

    def update_missing_line(self, *_):
        low, high = self.plot.viewRange()[1]
        times, values = self.graph_series
        red, orange = ([], []), ([], [])
        gaps = list(zip(*self.graph_gaps))
        for a, ya, b, yb, zoom in colored_gap_lines(times, values, gaps, self.graph_zoom_gaps, (low + high) / 2):
            xs, ys = orange if zoom else red
            xs.extend((a, b))
            ys.extend((ya, yb))
        self.missing_line.setData(*red)
        self.zoom_line.setData(*orange)

    def set_graph_threshold(self, value):
        self.graph_threshold = value
        if self.plot is not None:
            self.limit_line.setValue(value)

    def graph_live_changed(self, checked):
        if checked:
            self.graph_full_range = False
            self.track_latest_graph()
            self.graph_dirty = True

    def graph_pan_started(self, *_):
        self.graph_dirty = True
        self.graph_full_range = False
        self.graph_live.setChecked(False)

    def track_latest_graph(self):
        if self.plot is None:
            return
        lo, hi = self.plot.viewRange()[0]
        width = hi - lo
        latest = max(self.duration, self.times[-1] if self.times else 0.)
        right = max(width, latest + width * .03)
        if abs(hi - right) > .001:
            self.plot.setXRange(right - width, right, padding=0)

    def fit_graph(self,*args):
        was_full = self.graph_full_range
        self.graph_full_range = True
        self.graph_live.setChecked(False)
        if self.plot is None:
            return
        if not was_full:
            self.update_graph()
            return
        key=self.graph_metric.currentData();values=np.asarray(self.scores if key=='score' else self.graph_features[key],dtype=float)
        finite=values[np.isfinite(values)];right=max(10.,self.duration,self.times[-1] if self.times else 0.)
        self.plot.setXRange(0,right,padding=.025)
        if key=='score':low,high=0.,max(3.,float(self.limit_line.value())*1.15,float(finite.max())*1.12 if len(finite) else 0.)
        else:
            low,high=(float(finite.min()),float(finite.max())) if len(finite) else (0.,1.)
            margin=max(.025,(high-low)*.12);low-=margin;high+=margin
        self.plot.setYRange(low,high,padding=0)
        self.graph_empty.setPos(right/2,(low+high)/2)
    @Slot(str, int, int)
    def update_work_progress(self, stage, done, total):
        if done < self.work_stage[1] or total != self.work_stage[2]:
            self.work_stage_started = time.monotonic()
        self.work_stage = (stage, done, total)
        self.update_work_status()

    def update_work_status(self):
        active = lambda worker: worker is not None and worker.isRunning()
        stage, done, total = self.work_stage
        show_bar = True
        if self.cancelled_worker is not None or self.interrupt_analysis:
            mode = '작업 중단 중'
            stage = '완료된 기록 보존'
            done = total = 0
        elif self.speaker_correcting:
            mode = 'AI 화자 분리 교정 중'
        elif self.speaker_worker is not None:
            mode = ('화자 분리용 전처리 작업 중' if stage in ('저장 원음 준비', '저장 음성 조립', 'DPDFNet 잡음 제거')
                    else '화자 분리 중')
        elif active(self.report_worker):
            mode = 'PDF 보고서 작성 중'
        elif self.ai_writing:
            mode = 'AI 검토의견 작성 중'
        elif self.ai_settings is not None and self.ai_settings.loading:
            mode = 'AI 연결 확인 중'
            stage = '모델·크레딧 조회'
            done = total = 0
        elif active(self.advanced):
            mode = '한국어 번역 중'
        elif self.ending:
            if self.asr is not None and not self.transcription_done and not self.resetting:
                mode = '종료 후 음성 전사 중'
                stage = f'Whisper {self.asr.model_name} · WAV 처리'
                total = len(self.audio_manifest)
                done = len(self.session.transcribed_chunks())
            else:
                mode = '분석 초기화 중' if self.resetting else '분석 종료 처리 중'
                stage = '수집 종료 및 기록 저장'
                done = total = 0
        elif self.starting or self.resuming:
            mode = '분석 재개 준비 중' if self.resuming else '실시간 분석 준비 중'
            stage = '재생 신호' if self.countdown_timer.isActive() else '캡처·모델 준비'
            done = self.countdown_step
            total = 6 if self.countdown_timer.isActive() else 0
        elif self.running:
            paused = getattr(self.clock, 'paused', False)
            mode = '일시정지' if paused else '영상 프레임 대기 중' if self.waiting_for_video else '실시간 영상 분석 중'
            stage = ('마지막 WAV 저장 중' if self.pause_pending else
                     '행동 분석·원음 녹음' if self.audio is not None and not paused else '')
            show_bar = False
        elif active(self.setup_worker) or self.video_model_worker is not None or active(self.face_worker):
            mode = '측정 점검 중' if active(self.face_worker) else '모델 준비 중'
            stage = ''
            done = total = 0
        else:
            mode = '세션 검토 중' if self.session else '대기'
            stage = ''
            show_bar = False
        if show_bar and self.work_mode.text() != mode:
            self.work_stage_started = time.monotonic()
        if not show_bar:
            self.work_stage_started = None
        self.work_mode.setText(mode)
        detail = f'{stage} · {done}/{total}' if stage and total else stage
        stage_elapsed = time.monotonic() - self.work_stage_started if self.work_stage_started is not None else 0.
        if stage_elapsed >= 1. and 0 < done < total and (
                stage == '음성 특징 비교' or mode == '한국어 번역 중'):
            remaining = max(1, round(stage_elapsed * (total - done) / done))
            eta = f'{remaining // 60}분 {remaining % 60}초' if remaining >= 60 else f'{remaining}초'
            detail = f'{detail} · 약 {eta}'
        self.work_detail.setText(detail)
        self.work_detail.setVisible(bool(detail))
        self.work_progress.setVisible(show_bar)
        if show_bar:
            self.work_progress.setRange(0, total)
            if total:
                self.work_progress.setValue(done)

    def tick(self):
        self.update_work_status()
        if self.running or self.ending:
            self.update_recording_status()
        if self.running:
            elapsed = self.clock.elapsed()
            self.stats['elapsed'].setText(timestamp(elapsed))
            if elapsed > self.duration:
                self.duration = elapsed
                self.graph_dirty = True
        graph_interval = .8 if self.graph_full_range and len(self.times) > 10000 else 0.
        if self.graph_dirty and (not self.running or time.monotonic() - self.last_graph_draw >= graph_interval):
            self.update_graph()
        if self.events_dirty and self.tabs.currentWidget() is self.events_table and time.monotonic() - self.last_events_draw >= 1.:
            self.refresh_events()
        busy=self.speaker_worker is not None or any(worker and worker.isRunning() for worker in (self.report_worker,self.setup_worker,self.advanced,self.face_worker,self.video_model_worker))
        ready=bool(self.session) and not self.running and not self.ending and not busy and not self.ai_writing
        self.restart_button.setEnabled(bool(self.session) and not self.resetting and (self.running or self.ending or ready))
        self.speaker_button.setEnabled(ready and self.speaker_source_available)
        self.speaker_button.setText('화자 분리 중…' if self.speaker_worker is not None and not self.speaker_correcting else
                                    '화자 분리 재실행' if self.speaker_has_run else '화자 분리 실행')
        self.speaker_correction_button.setEnabled(ready and self.speaker_has_run and bool(self.transcript_rows))
        self.speaker_correction_button.setText('AI 화자 교정 중…' if self.speaker_correcting else 'AI 화자 분리 교정')
        for control in self.record_navigation:
            control.setEnabled(ready)
        self.speaker_count_control.setEnabled(not busy and not self.running and not self.ending)
        self.speaker_denoise_input.setEnabled(not busy and not self.running and not self.ending)
        role_table = self.speaker_review_table if self.tabs.currentWidget() is self.speaker_review_table else self.transcript_table
        self.speaker_manual_button.setEnabled(ready and role_table.rowCount() > 0)
        for button in (self.translate_button,self.gpt_button,self.report_button):
            button.setEnabled(ready)
            button.setToolTip('' if ready else '분석 종료와 현재 작업 완료 후 사용할 수 있습니다.' if self.session else '먼저 분석을 종료하거나 저장 세션을 여세요.')
        self.gpt_button.setEnabled(not self.running and not self.ending and not busy and not self.ai_writing)
        if ready and self.report_blocker:
            self.report_button.setEnabled(False)
            self.report_button.setToolTip(self.report_blocker)
        self.gpt_button.setText('AI 의견 작성 중…' if self.ai_writing else 'AI 검토의견 작성')
        can_switch_session = not (self.running or self.ending or busy or self.ai_writing)
        self.choose_session_button.setEnabled(can_switch_session)
        self.new_session_button.setEnabled(can_switch_session)
        self.current_session_folder_button.setEnabled(self.session is not None)
        self.continue_asr_button.setVisible(ready and self.transcription_pending)
        self.kill_button.setEnabled(self.cancelled_worker is None and not self.interrupt_analysis and not self.resetting
                                    and (self.running or self.ending or busy))
        self.open_pdf_button.setEnabled(bool(self.session) and not self.running and not self.ending and not busy)
        self.speaker_options_button.setEnabled(not busy and not self.running and not self.ending)

    @Slot()
    def refresh_transcript(self, *, focus_row=None):
        if not self.session:return
        from .diarization import review_label

        self.transcript_rows=self.session.rows('transcript')
        meta = {} if self.running else self.session.meta()
        self.speaker_source_available = bool(self.transcript_rows and meta.get('audio_chunks'))
        self.speaker_has_run = bool(meta.get('speaker_model'))
        self.speaker_reviews = {} if self.running else self.session.speaker_reviews()
        word_timings = self.session.word_timings() if self.speaker_reviews else {}
        roles = meta.get('speaker_roles', {})
        if not self.running:
            self.report_blocker = self.session.report_blocker()
        table = self.transcript_table
        scroll = table.verticalScrollBar().value()
        selected = table.currentRow() if focus_row is None else focus_row
        table.blockSignals(True)
        first = table.rowCount() if self.running else 0
        table.setRowCount(len(self.transcript_rows))
        pending_roles = []
        for i in range(first, len(self.transcript_rows)):
            r = self.transcript_rows[i]
            time_span = f'{timestamp(r["start"])} - {timestamp(r["end"])}'
            row_title = f'대화 #{r["id"]}\n{time_span}'
            time_item = QTableWidgetItem(row_title)
            review = self.speaker_reviews.get(r['id'])
            label = review_label(review, word_timings.get(r['id']))
            speaker = roles.get(r['speaker'], r['speaker']) if r['speaker'] != '미지정' and (review or r['speaker'] in roles) else ''
            if not speaker and label and review.get('candidate'):
                candidate = review['candidate']
                speaker = f'{roles.get(candidate, candidate)} 추정'
            if review and not review.get('manual'):
                groups = list(dict.fromkeys(roles.get(group, group) for _, _, group in review.get('turns', ())))
                if len(groups) > 1 or groups and not speaker:
                    speaker = ' · '.join(groups)
            translation = f'[번역] {r["translation"]}' if r['translation'] else ''
            row_text = '\n'.join(part for part in (speaker or r['speaker'], r['text'], translation, label) if part)
            transcript_item = QTableWidgetItem(row_text)
            if review:
                color = SPEAKER_ROW_COLORS.get((bool(review.get('manual')), bool(review.get('reference'))))
                if color is not None:
                    time_item.setBackground(color)
                    transcript_item.setBackground(color)
            table.setItem(i, 0, time_item)
            table.setItem(i, 1, transcript_item)
            if review and not (review.get('manual') or review.get('ai_correction')) and (
                    review.get('reference') or review.get('reason') not in (None, '', '겹쳐 말함')):
                pending_roles.append((i, row_title, row_text))
        if self.running:
            for i in range(first, len(self.transcript_rows)):
                table.resizeRowToContents(i)
        else:
            table.resizeRowsToContents()
        if 0 <= selected < table.rowCount():
            table.selectRow(selected)
        table.verticalScrollBar().setValue(scroll)
        if focus_row is not None and 0 <= focus_row < table.rowCount():
            table.scrollToItem(table.item(focus_row, 0), QAbstractItemView.ScrollHint.EnsureVisible)
        table.blockSignals(False)
        translated=sum(bool(r['translation'].strip()) for r in self.transcript_rows)
        self.stats['speech'].setText(f'{len(self.transcript_rows)} / {translated}')
        if self.running:
            return
        review_table = self.speaker_review_table
        selected_review = review_table.currentRow()
        review_table.setRowCount(len(pending_roles))
        for index, (transcript_index, title, text) in enumerate(pending_roles):
            item = QTableWidgetItem(title)
            item.setData(Qt.ItemDataRole.UserRole, transcript_index)
            review_table.setItem(index, 0, item)
            review_table.setItem(index, 1, QTableWidgetItem(text))
        if pending_roles:
            review_table.selectRow(max(0, min(selected_review, len(pending_roles) - 1)))
        review_table.resizeRowsToContents()
        title = f'역할 확인 필요 ({len(pending_roles)})' if pending_roles else '역할 확인 필요'
        self.tabs.setTabText(self.tabs.indexOf(review_table), title)
        self.voice_rows = self.session.rows('voice')
        self.voice_table.setRowCount(len(self.voice_rows))
        for i, row in enumerate(self.voice_rows):
            values = [f'{timestamp(row["start"])} - {timestamp(row["end"])}', f'{row["rms"]:.4f}',
                      f'{row["pitch"]:.1f}' if row['pitch'] is not None else '미측정',
                      f'{row["pitch_variation"]:.1f}' if row['pitch_variation'] is not None else '미측정']
            for col, value in enumerate(values):
                self.voice_table.setItem(i, col, QTableWidgetItem(value))
        self.refresh_gpt()

    @Slot()
    def mark_events_dirty(self):
        self.events_dirty = True

    @Slot()
    def refresh_events(self):
        self.events_dirty = False
        self.last_events_draw = time.monotonic()
        if not self.session:return
        self.event_rows = self.session.chronological_events()
        self.events_table.setRowCount(len(self.event_rows))
        for i,r in enumerate(self.event_rows):
            fmt = minute_timestamp if r['note'].startswith(SPIKE_NOTE) else timestamp
            for col,value in enumerate([f'행동 #{r["number"]} · {fmt(r["start"])} - {fmt(r["end"])}',
                                        f'{r["peak"]:.2f}', describe_event(r['details'], duration=r['end']-r['start'], note=r['note'])]):
                self.events_table.setItem(i,col,QTableWidgetItem(value))
        self.events_table.resizeRowsToContents()
        if not self.running:
            self.refresh_gpt()
    def select_transcript(self):
        index = self.transcript_table.currentRow()
        if index < 0 or not self.session:
            return
        row=self.transcript_rows[index];self.show_time(row['start'])
        label = f'선택 구간  {timestamp(row["start"])} — {timestamp(row["end"])}  ·  두 번 클릭하여 교정'
        self.detail.setText(label)
        self.detail.setToolTip(label)

    def select_event(self):
        index=self.events_table.currentRow()
        if index<0 or not self.session:return
        row = self.event_rows[index]
        self.show_time(row['start'], row['image'])
        description = describe_event(row['details'], duration=row['end'] - row['start'], note=row['note'])
        label = f'최고 점수 {row["peak"]:.2f} · {description}'
        self.detail.setText(label)
        self.detail.setToolTip(label)
    def select_voice(self, index, _column):
        if not self.session or self.running or self.ending or not 0 <= index < len(self.voice_rows):
            return
        row = self.voice_rows[index]
        start, end = row['start'], row['end']
        self.show_time(start)
        self.pan_graph_to_range(start, end)
        label = f'선택 음성 구간  {timestamp(start)} — {timestamp(end)}'
        self.detail.setText(label)
        self.detail.setToolTip(label)

    def jump_to_reference(self):
        if self.running or self.ending:
            return
        query = self.reference_input.text().strip()
        match = re.fullmatch(r'(?:(행동|변화|대화)\s*)?#?\s*([0-9]{1,18})', query)
        if not match:
            self.status('번호를 입력하세요. 예시 · 행동 #3, 대화 #12')
            return
        kind, number = ('행동' if match[1] == '변화' else match[1]), int(match[2])
        sources = [
            ('행동', getattr(self, 'event_rows', ()), 'number', self.events_table, self.select_event),
            ('대화', getattr(self, 'transcript_rows', ()), 'id', self.transcript_table, self.select_transcript),
        ]
        matches = [(name, table, select, i, row) for name, rows, field, table, select in sources
                   if self.session and kind in (None, name)
                   for i, row in enumerate(rows) if row[field] == number]
        if not matches:
            self.status(f'{query}에 해당하는 기록이 없습니다.')
            return
        name, table, select, index, row = matches[0]
        self.tabs.setCurrentWidget(table)
        table.blockSignals(True)
        table.selectRow(index)
        table.blockSignals(False)
        table.scrollToItem(table.item(index, 0), QAbstractItemView.ScrollHint.PositionAtCenter)
        select()
        self.pan_graph_to_range(row['start'], row['end'])
        alternative = f' · 대화 #{number}로 찾을 수도 있습니다.' if len(matches) > 1 else ''
        self.status(f'{name} #{number} · {timestamp(row["start"])} 구간으로 이동{alternative}')

    def pan_graph_to_range(self, start, end):
        if self.plot is None:
            return
        low, high = self.plot.viewRange()[0]
        if not low <= start <= high:
            self.graph_pan_started()
            width = max(high - low, end - start)
            left = max(0., (start + end - width) / 2)
            self.plot.setXRange(left, left + width, padding=0)

    def show_time(self,t,image=None):
        self.graph_cursor = t
        if self.plot is not None:
            self.cursor.setValue(t)
        if self.running:return
        path=self.session.folder/image if image else None
        if path is None or not path.is_file():
            candidates=list((self.session.folder/'frames').glob('frame_*.jpg'))
            if candidates:path=min(candidates,key=lambda p:abs(float(p.stem.removeprefix('frame_'))-t))
        if path and path.exists():
            self.latest_pixmap = QPixmap(str(path))
            self.preview_points = ()
            self.update_preview()
    def edit_transcript(self,row,col):
        if not self.session or row<0 or self.running or self.ending or self.busy():return
        data = self.transcript_rows[row]
        dialog = TranscriptDialog(data, self, self.speaker_reviews.get(data['id']),
                                  self.session.folder / 'audio' / 'session_16k.wav',
                                  self.session.word_timings().get(data['id']))
        if dialog.exec()==QDialog.DialogCode.Accepted:
            speaker = dialog.speaker.text().strip() or '미지정'
            confirm = speaker != data['speaker'] or (speaker != '미지정' and dialog.confirm_speaker.isChecked())
            if confirm:
                speaker = self.session.meta().get('speaker_roles', {}).get(speaker, speaker)
            self.session.edit_utterance(data['id'], speaker, dialog.text.toPlainText(),
                                        dialog.translation.toPlainText(), confirm_speaker=confirm)
            self.refresh_transcript(focus_row=row)
        dialog.deleteLater()



    def refresh_bookmarks(self):
        rows=self.session.rows('bookmarks');self.bookmarks_table.setRowCount(len(rows))
        for i,r in enumerate(rows):
            for col,value in enumerate([timestamp(r['t']),r['label'],r['note']]):self.bookmarks_table.setItem(i,col,QTableWidgetItem(value))
    def new_session(self):
        if self.running or self.ending or self.busy():
            return
        self.source.clear()
        self.source_offset.setText('00:00:00')
        self.region = None
        self.region_label.setText('선택된 영역 없음')
        self.capture_source.setText('분석 소스 미선택')
        self.capture_source.setToolTip('')
        self.finish_reset()
        self.status('새 세션 준비 · 분석 설정을 확인하고 영상 영역을 선택하세요.')
        self.show_analysis_settings()

    def choose_session(self):
        if self.running or self.ending or self.busy():
            return
        directory = SESSION_DIR if SESSION_DIR.is_dir() else SESSION_DIR.parent
        folders = sorted((path for path in SESSION_DIR.glob('*/session.sqlite3') if path.is_file()),
                         key=lambda path: path.parent.name, reverse=True)
        dialog = QDialog(self)
        dialog.setWindowTitle('다른 세션 열기')
        dialog.resize(520, 400)
        layout = QVBoxLayout(dialog)
        listing = QListWidget()
        for database in folders:
            folder = database.parent
            item = QListWidgetItem(folder.name)
            item.setData(Qt.ItemDataRole.UserRole, str(folder))
            item.setToolTip(str(folder))
            listing.addItem(item)
        layout.addWidget(listing)
        if not folders:
            layout.addWidget(QLabel('저장된 세션이 없습니다. 다른 위치의 세션 폴더를 선택할 수 있습니다.'))

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel)
        open_button = buttons.button(QDialogButtonBox.StandardButton.Open)
        open_button.setText('열기')
        open_button.setEnabled(bool(folders))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('취소')
        browse_button = buttons.addButton('다른 위치에서 선택…', QDialogButtonBox.ButtonRole.ActionRole)
        layout.addWidget(buttons)

        selected = None

        def select(item):
            nonlocal selected
            if item is not None:
                selected = item.data(Qt.ItemDataRole.UserRole)
                dialog.accept()

        def browse():
            nonlocal selected
            path = QFileDialog.getExistingDirectory(dialog, '세션 폴더 선택', str(directory))
            if path and (Path(path) / 'session.sqlite3').is_file():
                selected = path
                dialog.accept()
            elif path:
                QMessageBox.information(dialog, '다른 세션 열기', 'session.sqlite3가 있는 세션 폴더를 선택하세요.')

        listing.setCurrentRow(0)
        listing.itemActivated.connect(select)
        listing.itemDoubleClicked.connect(select)
        buttons.accepted.connect(lambda: select(listing.currentItem()))
        buttons.rejected.connect(dialog.reject)
        browse_button.clicked.connect(browse)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        dialog.deleteLater()
        if accepted and selected:
            self.open_session(selected)

    def open_session(self, path):
        if self.running or self.ending or self.busy():
            return
        path = Path(path)
        if not (path / 'session.sqlite3').is_file():
            QMessageBox.information(self, '다른 세션 열기', 'session.sqlite3가 있는 세션 폴더를 선택하세요.')
            return

        candidate = None
        try:
            candidate = Session(path)
            meta = candidate.meta()
            samples = candidate.rows('samples')
            candidate.index_sharp_changes(samples)
            if meta.get('status') in ('recording', 'finishing'):
                candidate.set_meta('status', 'interrupted')
            saved_log = candidate.rows('log')
        except (OSError, sqlite3.Error, ValueError):
            if candidate is not None:
                candidate.close()
            QMessageBox.warning(self, '다른 세션 열기', '선택한 세션의 SQLite 기록을 열 수 없습니다.')
            return

        self.release_session()
        self.session = candidate
        self.duration = meta.get('duration', 0)
        speaker_count = meta.get('speaker_count_requested') or 0
        self.speaker_count_input.setText(str(speaker_count) if speaker_count else '')
        diagnostics = meta.get('speaker_diagnostics') or {}
        self.speaker_denoise_input.setChecked(diagnostics.get('denoise_requested', meta.get('speaker_denoise', True)))
        self.speaker_parameters = meta.get('speaker_parameters') or {}
        self.source.setText(meta.get('source') or '')
        self.times = [r['t'] for r in samples]
        self.zoom_times = [r['t'] for r in samples if r['data'].get('tracking') == 'zoom']
        tracked = list(saved_tracking(samples))
        self.scores = [row['score'] if ok and row['score'] is not None else np.nan
                       for row, ok in zip(samples, tracked)]
        self.graph_features = {
            key: [float(row['data']['features'][key])
                  if ok and row['data'].get('features', {}).get(key) is not None else np.nan
                  for row, ok in zip(samples, tracked)]
            for key in self.graph_features
        }
        self.graph_period = 1 / max(1, meta.get('fps', 8))
        self.capture_rate.setText(meta.get('capture_backend', '저장된 세션'))
        self.show_saved_audio_status(meta)
        self.audio_manifest = meta.get('audio_chunks') or []
        self.transcription_pending = bool(self.untranscribed_audio())
        self.graph_reason=samples[-1]['data'].get('reason','') if samples else '저장된 측정값 없음'
        self.duration=meta.get('duration',max(self.times or [0]))
        vision=samples[-1]['data'].get('vision',{}) if samples else {}
        tracking = samples[-1]['data'].get('tracking') if samples else None
        label = ('미검출 · 줌' if tracking == 'zoom' else '구도 전환' if tracking == 'framing'
                 else '검출됨' if vision.get('face_landmarks') else '부분 검출' if vision.get('face_detected')
                 else '이전 측정 유효' if samples and samples[-1]['quality'] >= .55 else '이전 측정 미검출')
        self.stats['quality'].setText(label)
        self.latest_pixmap = None
        self.preview_points = ()
        self.preview.clear()
        self.preview.setText('저장된 화면 없음')
        capture_window = (meta.get('region') or {}).get('window') or {}
        session_name = meta.get('name') or path.name
        title = f'저장된 세션 · {session_name}'
        if window_title := capture_window.get('title'):
            title += f' · {window_title}'
        self.capture_source.setText(title)
        self.capture_source.setToolTip(f'{title}\n{path}')
        self.set_graph_threshold(meta.get('threshold', 2.5))
        self.graph_full_range = True
        self.update_graph()
        self.stats['elapsed'].setText(timestamp(self.duration))
        self.reference_input.clear()
        self.detail.setText('전사 행을 두 번 클릭하여 교정할 수 있습니다.')
        self.detail.setToolTip('')
        for table in (self.transcript_table, self.speaker_review_table, self.events_table,
                      self.bookmarks_table, self.voice_table):
            table.setRowCount(0)
        self.refresh_transcript()
        self.refresh_events()
        self.refresh_bookmarks()
        self.tabs.setCurrentWidget(self.transcript_table)
        self.show_time(0)
        self.log_box.setPlainText('\n'.join(f'{timestamp(row["t"])}  {row["message"]}' for row in saved_log))
        self.status(f'세션 열기 완료 · {session_name} · {path.name}')
        self.tick()
    def release_session(self):
        if self.session:self.session.close();self.session=None
    def assign_manual_speaker(self):
        if not self.session or not self.transcript_rows or self.running or self.ending or self.busy():
            return
        table = self.transcript_table
        if self.tabs.currentWidget() is self.speaker_review_table:
            queue = self.speaker_review_table
            item = queue.item(queue.currentRow(), 0)
            if item is None:
                return
            index = item.data(Qt.ItemDataRole.UserRole)
        else:
            self.tabs.setCurrentWidget(table)
            index = table.currentRow()
            if index < 0:
                index = 0
                table.selectRow(index)
        row = self.transcript_rows[index]
        entry = self.session.speaker_reviews().get(row['id'], {})
        has_audio = bool(self.session.meta().get('audio_chunks'))
        from .workspace_v2 import MinuteSecondInput, stepper
        from .speaker_reference import MIN_REFERENCE_SECONDS

        dialog = QDialog(self)
        dialog.setWindowTitle(f'화자 수동 지정 · 대화 #{row["id"]}')
        dialog.resize(480, 300)
        layout = QVBoxLayout(dialog)
        text = QLabel(row['text'])
        text.setWordWrap(True)
        text.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(text)
        form = QFormLayout()
        layout.addLayout(form)
        role = QComboBox()
        role.setEditable(True)
        role.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        role.lineEdit().setPlaceholderText('예: 주임 수사관, 참고인')
        mapped_roles = self.session.meta().get('speaker_roles', {})
        saved_roles = (item['speaker'] for item in self.transcript_rows if is_speaker_role(item['speaker']))
        role.addItems(list(dict.fromkeys((*SPEAKER_ROLES, *mapped_roles.values(), *saved_roles, '미지정'))))
        current_role = mapped_roles.get(row['speaker'], row['speaker'])
        role.setCurrentIndex(-1)
        if is_speaker_role(current_role):
            role.setEditText(current_role)
            role.lineEdit().selectAll()
        form.addRow('화자 역할', role)
        use_reference = QCheckBox('기준 음성으로 사용')
        use_reference.setChecked(bool(entry.get('reference')))
        form.addRow(use_reference)
        start, end = MinuteSecondInput(), MinuteSecondInput()
        bounds = entry.get('reference') or (row['start'], row['end'])
        for field, label, value in zip((start, end), ('기준 시작', '기준 끝'), bounds):
            field.setSingleStep(.1)
            field.setToolTip('분:초.밀리초')
            field.setRange(max(0., row['start'] - .001), row['end'] + .001)
            field.setValue(value)
            form.addRow(label, stepper(field))
        references = self.session.speaker_references()
        role_count = len({item['role'] for item in references})
        hint = QLabel(f'원음을 듣고 혼자 말하는 {MIN_REFERENCE_SECONDS:g}초 이상의 부분을 고르세요. '
                      '같은 역할로 여러 행을 등록할 수 있습니다.\n'
                      f'저장한 기준 음성 {len(references)}개 · 역할 {role_count}개')
        hint.setWordWrap(True)
        layout.addWidget(hint)

        def span():
            start.interpretText()
            end.interpretText()
            return max(row['start'], start.value()), min(row['end'], end.value())

        def update_fields():
            use_reference.setEnabled(has_audio and is_speaker_role(role.currentText()))
            enabled = use_reference.isEnabled() and use_reference.isChecked()
            for field in (start, end):
                field.stepper_holder.setEnabled(enabled)

        role.currentTextChanged.connect(update_fields)
        use_reference.toggled.connect(update_fields)
        update_fields()
        playback = None
        if has_audio and sys.platform == 'win32':
            import tempfile
            import wave
            import winsound
            from .audio import SESSION_AUDIO_RATE, recorded_audio_span

            def stop_playback():
                nonlocal playback
                if playback is not None:
                    winsound.PlaySound(None, 0)
                    playback.cleanup()
                    playback = None

            def listen():
                nonlocal playback
                stop_playback()
                try:
                    left, right = span() if start.isEnabled() else (row['start'], row['end'])
                    pcm = recorded_audio_span(self.session, left, right)
                    playback = tempfile.TemporaryDirectory()
                    path = Path(playback.name) / 'preview.wav'
                    with wave.open(str(path), 'wb') as output:
                        output.setparams((1, 2, SESSION_AUDIO_RATE, 0, 'NONE', ''))
                        output.writeframes(np.round(np.clip(pcm, -1., 1.) * 32767).astype('<i2').tobytes())
                    winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
                except (wave.Error, OSError, RuntimeError, ValueError) as exc:
                    stop_playback()
                    QMessageBox.warning(dialog, '원음 재생', str(exc))

            layout.addWidget(self.button('원음 듣기', listen))
            dialog.finished.connect(stop_playback)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText('저장')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('취소')
        layout.addWidget(buttons)

        def save():
            reference = span() if use_reference.isEnabled() and use_reference.isChecked() else None
            try:
                self.session.set_manual_speaker(row['id'], role.currentText(), reference)
            except ValueError as exc:
                QMessageBox.warning(dialog, '화자 수동 지정', str(exc))
                return
            dialog.accept()

        buttons.accepted.connect(save)
        buttons.rejected.connect(dialog.reject)
        role.setFocus()
        result = dialog.exec()
        reference_saved = use_reference.isEnabled() and use_reference.isChecked()
        dialog.deleteLater()
        if result == QDialog.DialogCode.Accepted:
            self.refresh_transcript(focus_row=index)
            self.tick()
            message = f'대화 #{row["id"]} 화자 지정을 저장했습니다.'
            if reference_saved:
                count = len(self.session.speaker_references())
                message += f' · 기준 음성 {count}개 저장됨'
            self.status(message)

    def make_report(self):
        if not self.session or self.running or self.ending or self.busy():return
        blocker = self.session.report_blocker()
        if blocker:
            self.status(blocker)
            return
        if self.advanced and self.advanced.isRunning():return
        if self.report_worker and self.report_worker.isRunning():return
        selected = self.choose_report_output()
        if selected is None:
            return
        self.report_button.setEnabled(False)
        self.start_button.setEnabled(False)
        self.status('PDF 보고서 생성 중')
        self.report_worker = ReportWorker(self.session, selected)
        self.report_worker.completed.connect(self.report_saved);self.report_worker.failed.connect(self.report_failed)
        self.report_worker.notice.connect(self.status)
        self.report_worker.progress.connect(self.update_work_progress)
        self.work_stage = ('기록 불러오기', 0, 4)
        self.report_worker.finished.connect(lambda:(self.start_button.setEnabled(True),self.tick()));self.report_worker.start();self.tick()
    def choose_report_output(self):
        dialog = QDialog(self)
        dialog.setWindowTitle('PDF 작성')
        layout = QVBoxLayout(dialog)
        form = QFormLayout()
        stamp = now_iso()[:19].replace('-', '').replace(':', '').replace('T', '_')
        name = QLineEdit(f'보고서_{stamp}')
        name.setMaxLength(140)
        form.addRow('파일 이름', name)
        layout.addLayout(form)
        layout.addWidget(QLabel('현재 세션 폴더에 저장합니다. 같은 이름에는 번호를 붙입니다.'))
        error = QLabel()
        error.setWordWrap(True)
        error.hide()
        layout.addWidget(error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText('저장')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('취소')
        layout.addWidget(buttons)

        def accept():
            try:
                report_filename(name.text())
            except ValueError as exc:
                error.setText(str(exc))
                error.show()
                name.setFocus()
                return
            dialog.accept()

        buttons.accepted.connect(accept)
        buttons.rejected.connect(dialog.reject)
        name.setFocus()
        name.selectAll()
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        selected = self.session.folder / report_filename(name.text()) if accepted else None
        dialog.deleteLater()
        return selected

    def report_saved(self, path):
        self.status(f'보고서 저장 완료 · {path}')
        self.open_pdf_button.setToolTip('저장된 PDF 목록을 엽니다.')
    def report_failed(self,message):
        suffix='\nAI 의견은 저장되어 있습니다. AI를 다시 호출할 필요 없이 PDF 작성을 실행하세요.' if self.session and self.session.meta().get('ai_draft') else ''
        self.status('보고서 저장 실패 · 세션 기록은 보존됩니다.')
        QMessageBox.warning(self,'보고서 생성 실패',message+suffix)
    def open_pdf(self):
        if self.running or self.ending or self.busy():
            return
        try:
            reports = saved_reports(self.session.folder) if self.session else []
        except OSError:
            self.status('현재 세션 폴더에서 PDF 목록을 읽을 수 없습니다.')
            return
        if not reports:
            self.status('현재 세션에 저장된 PDF 보고서가 없습니다.')
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('저장된 PDF 열기')
        dialog.resize(560, 400)
        layout = QVBoxLayout(dialog)
        listing = QListWidget()
        for path in reports:
            row = QListWidgetItem(path.name)
            row.setData(Qt.ItemDataRole.UserRole, str(path.resolve()))
            row.setToolTip(str(path))
            listing.addItem(row)
        listing.setCurrentRow(0)
        listing.itemDoubleClicked.connect(dialog.accept)
        layout.addWidget(listing)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Open).setText('열기')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('취소')
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted and listing.currentItem():
            selected = listing.currentItem().data(Qt.ItemDataRole.UserRole)
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(selected)):
                self.status('선택한 PDF를 열 수 없습니다. 저장 위치를 확인하세요.')
        dialog.deleteLater()
    def open_folder(self):
        if self.session:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.session.folder.resolve())))


    def show_ai_settings(self, *, proceed=False):
        if self.ai_settings is not None:
            self.ai_settings.raise_()
            return self.ai_settings
        dialog = BazeSettingsDialog(self, proceed=proceed)
        self.ai_settings = dialog
        dialog.setWindowModality(Qt.WindowModality.WindowModal)

        def finished(result):
            self.ai_settings = None
            dialog.deleteLater()
            if proceed and result == QDialog.DialogCode.Accepted:
                QTimer.singleShot(0, self.run_ai)

        dialog.finished.connect(finished)
        dialog.open()
        return dialog
    def run_ai(self):
        if not self.session or not self.session.rows('transcript'):
            QMessageBox.information(self, 'AI 검토의견', '먼저 분석을 진행해 전사를 완료하거나 전사가 있는 세션을 열어 주세요.')
            return
        if self.running or self.ending:
            QMessageBox.information(self,'AI 검토의견','분석 종료 후 자동 전사가 완료되면 의견을 작성할 수 있습니다.');return
        if self.busy():return
        blocker = self.session.report_blocker()
        if blocker:
            self.status(blocker)
            QMessageBox.information(self, 'AI 검토의견', blocker)
            return
        if not self.ai_models and self.show_ai_settings(proceed=True) is not None:
            return
        if self.ai_model_id not in {m['id'] for m in self.ai_models}:
            message='사용 가능한 AI 모델이 확인되지 않았습니다. AI 모델 사용 설정의 오류 안내와 모델 목록을 확인하세요.'
            self.status(message);QMessageBox.information(self,'AI 검토의견',message);return
        if not self.ai_balance or not self.ai_balance['allowed']:
            QMessageBox.information(self,'BAZE 크레딧','AI 설정에서 기관 지급분과 구매 잔액을 확인하세요. 구매 잔액이 있거나 지급분이 없으면 분석할 수 없습니다.');return
        dialog=AIReportDialog(self.duration,self.ai_model_id,self)
        if dialog.exec()!=QDialog.DialogCode.Accepted:
            self.status('AI 의견 작성을 취소했습니다. 요청을 보내지 않았습니다.');dialog.deleteLater();return
        try:
            data = (parse_timestamp(dialog.start.text()), parse_timestamp(dialog.end.text()), dialog.input_limit())
            if data[0] >= data[1]:
                raise ValueError('종료 시간은 시작 시간보다 뒤여야 합니다.')
        except ValueError as exc:
            QMessageBox.information(self,'AI 초안',str(exc));dialog.deleteLater();return
        self.ai_char_limit = data[2]
        dialog.deleteLater();worker=BazeReportWorker(self.session,data,self.ai_model_id);self.advanced=worker
        self.ai_writing=True;self.tabs.setCurrentWidget(self.gpt_box)
        self.status('AI 검토의견 작성 중 · 모델 '+self.ai_model_id+' · 완료 후 이 화면에 표시됩니다.')
        worker.status.connect(self.status);worker.failed.connect(self.ai_failed)
        if hasattr(worker, 'progress'):
            worker.progress.connect(self.update_work_progress)
        self.work_stage = ('전사·관찰 근거 준비', 0, 0)
        worker.finished.connect(lambda:self.ai_finished(worker));worker.start();self.tick()
    def ai_failed(self,message):
        self.status('AI 의견 작성 중단: '+message)
        QMessageBox.information(self,'BAZE 분석 중단',message)
    def ai_finished(self,worker):
        self.ai_writing=False
        if worker.succeeded:
            self.refresh_gpt();self.tabs.setCurrentWidget(self.gpt_box)
            self.status('AI 의견 저장 완료 · 원문 근거를 확인한 뒤 PDF 작성을 누르세요.')
        self.tick()
    def refresh_gpt(self):
        meta=self.session.meta() if self.session else {};record=meta.get('ai_draft') or meta.get('gpt_draft')
        if not record:
            self.gpt_box.setPlainText(AI_HELP);return
        from .gpt_report import draft_is_stale, draft_text
        try:
            numbers = {row['id']: row['number'] for row in self.session.chronological_events()}
            text = draft_text(record, event_numbers=numbers)
            if draft_is_stale(self.session, record):
                text='원문 또는 관찰 기록이 수정되었습니다. AI 초안을 갱신하세요.\n\n'+text
            self.gpt_box.setPlainText(text)
        except Exception:
            self.gpt_box.setPlainText('저장된 AI 초안 형식을 확인할 수 없습니다.')
    def busy(self):
        if self.ai_writing or self.video_model_worker is not None or self.speaker_worker is not None or any(w and w.isRunning() for w in (self.report_worker,self.setup_worker,self.advanced,self.face_worker)):
            self.status('현재 작업이 끝난 뒤 다음 세션 작업을 실행하세요.');return True
        return False
    def show_datasets(self):
        catalog=ROOT/'datasets'/'catalog.json'
        from .config import RESOURCE_ROOT
        if not catalog.exists():catalog=RESOURCE_ROOT/'datasets'/'catalog.json'
        data=json.loads(catalog.read_text(encoding='utf-8'));dialog=QDialog(self);dialog.setWindowTitle('데이터셋 · 학습 및 검증 자료');dialog.resize(900,570)
        layout=QVBoxLayout(dialog);layout.addWidget(QLabel('학습·평가용 자료를 가져오려면 tools/datasets.py를 사용하세요. 개인 기준선은 해당 면담에서 수집합니다.'))
        t=self.table(['데이터셋','용도','이용 / 접근 조건']);t.setRowCount(len(data))
        for i,d in enumerate(data):
            for j,value in enumerate([d['name'],d['purpose'],d['access']]):t.setItem(i,j,QTableWidgetItem(value))
        t.cellDoubleClicked.connect(lambda row,col:QDesktopServices.openUrl(QUrl(data[row]['url'])));layout.addWidget(t);layout.addWidget(QLabel('행을 두 번 클릭하면 공식 제공 페이지를 엽니다.'));dialog.exec()
    def show_help(self):
        QMessageBox.information(self,'사용 순서','1. 영상 1배속 재생 → 영상 영역 선택 → 측정 점검\n2. 분석 설정에서 PC 재생음 장치·전사 언어 확인 → 분석 시작\n3. 분석 종료 → 전사 완료 → 화자 수동 지정 또는 화자 분리 실행 → PDF 작성\n4. 한국어 번역 → 기관 크레딧·외부 전송 동의 → 한국어 번역 탭 확인\n5. AI 검토의견 작성 → 근거 검토 → PDF 작성\n\n영상 탐색 시 분석도 일시정지하고 원본 시간을 다시 지정하세요.\n세션 저장: '+str(SESSION_DIR))

    def closeEvent(self,event):
        if self.running:
            self.stop()
        if self.running or self.ending:
            message = '분석 초기화가 끝난 뒤 창을 닫아주세요.' if self.resetting else '녹음 저장과 자동 전사가 끝난 뒤 창을 닫아주세요.'
            QMessageBox.information(self,'처리 중',message);event.ignore();return
        if (self.ai_settings is not None or self.video_model_worker is not None or self.speaker_worker is not None
                or any(w and w.isRunning() for w in (self.report_worker,self.setup_worker,self.advanced,self.face_worker))):
            QMessageBox.information(self,'처리 중','현재 작업이 끝난 뒤 창을 닫아주세요.');event.ignore();return
        if self.preloaded_analyzer is not None:
            self.preloaded_analyzer.close()
            self.preloaded_analyzer = None
        self.save_settings();self.release_session();event.accept()

def main():
    # Share the CPU with the MediaPipe inference and Qt rendering threads.
    cv2.setNumThreads(1)
    parser=argparse.ArgumentParser();parser.add_argument('--demo',action='store_true');parser.add_argument('--qa-screenshot');parser.add_argument('--auto-close',type=int,default=0)
    parser.add_argument('--qa-report', action='store_true')
    parser.add_argument('--qa-runtime', metavar='FIXTURE_DIRECTORY')
    parser.add_argument('--qa-ai-settings',action='store_true')
    parser.add_argument('--session',metavar='SESSION_DIRECTORY')
    parser.add_argument('--qa-tab',choices=['original','translation'],default='original')
    args=parser.parse_args()
    if args.qa_runtime:
        from .diagnostics import verify_runtime
        verify_runtime(Path(args.qa_runtime))
        return
    startup_progress('화면 엔진과 글꼴 준비 중', 78)
    app=QApplication.instance() or QApplication(sys.argv);app.setStyle('Fusion')
    import os
    font_path=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/'malgun.ttf'
    family='Malgun Gothic'
    if font_path.exists():
        font_id=QFontDatabase.addApplicationFont(str(font_path))
        families=QFontDatabase.applicationFontFamilies(font_id)
        if families:family=families[0]
    app.setFont(QFont(family,10));app.setStyleSheet(STYLE.replace('Malgun Gothic',family))
    demo=None
    if args.demo:
        startup_progress('합성 데모 자료 준비 중', 82)
        from .demo import create_demo
        demo=create_demo()
    window=MainWindow(demo or args.session, defer_plot=True)
    screen=app.primaryScreen().availableGeometry()
    window.resize(min(window.width(),screen.width()-30),min(window.height(),screen.height()-48));window.show()
    # Report success only after Qt has entered its event loop and painted a window.
    QTimer.singleShot(0, startup_ready)
    QTimer.singleShot(0, window.load_plot)
    if not window.tutorial_hidden and not (args.demo or args.qa_screenshot or args.auto_close or args.qa_ai_settings or args.qa_report):
        QTimer.singleShot(0, window.show_tutorial)
    if args.demo or args.qa_screenshot or args.auto_close:
        window.save_settings=lambda:None
    if args.qa_report:
        QTimer.singleShot(100,window.make_report)
    if args.qa_ai_settings:
        QTimer.singleShot(200,window.show_ai_settings)
    if args.qa_screenshot:
        def screenshot():
            Path(args.qa_screenshot).parent.mkdir(parents=True,exist_ok=True);(app.activeModalWidget() or window).grab().save(args.qa_screenshot)
        QTimer.singleShot(1800,screenshot)
    if args.auto_close:
        def qa_close():
            modal=app.activeModalWidget()
            if modal:
                modal.reject()
                if modal.isVisible():QTimer.singleShot(300,qa_close);return
            window.close()
        QTimer.singleShot(args.auto_close,qa_close)
    result = app.exec()
    if window.graph_loader is not None:
        window.graph_loader.wait()
    sys.exit(result)
