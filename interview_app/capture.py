import threading
import time
import sys
import numpy as np


class PreviewWindowExclusion:
    """Move our windows beyond all monitors briefly, preserving modal dialogs."""
    def __init__(self, windows):
        self.windows = windows
        self.states = []
        self.active_window = None

    def exclude(self):
        from PySide6.QtCore import QPoint, QRect, Qt
        from PySide6.QtWidgets import QApplication
        try:
            desktop = QRect()
            for screen in QApplication.screens():
                desktop = desktop.united(screen.geometry())
            self.active_window = QApplication.activeWindow()
            self.states = [(w, QPoint(w.pos()), w.windowState(), QRect(w.normalGeometry()))
                           for w in self.windows if not w.isMinimized()]
            for window, _, state, _ in self.states:
                if state & (Qt.WindowState.WindowMaximized | Qt.WindowState.WindowFullScreen):
                    window.showNormal()
                window.move(desktop.right()+1024, desktop.bottom()+1024)
                if window.frameGeometry().intersects(desktop):
                    raise RuntimeError('프로그램 창을 캡처 범위 밖으로 이동하지 못했습니다.')
        except Exception:
            self.restore()
            raise

    def restore(self):
        from PySide6.QtCore import Qt
        states, self.states = self.states, []
        for window, position, state, normal_geometry in reversed(states):
            try:
                if state & (Qt.WindowState.WindowMaximized | Qt.WindowState.WindowFullScreen):
                    window.setGeometry(normal_geometry)
                    window.setWindowState(state)
                else:
                    window.move(position)
            except RuntimeError:
                pass  # A window may have been destroyed while waiting.
        active, self.active_window = self.active_window, None
        if active is not None:
            try:
                if active.isVisible(): active.raise_(); active.activateWindow()
            except RuntimeError:
                pass

class SessionClock:
    def __init__(self, *, paused=False):
        self.origin = time.perf_counter()
        self.paused_at = self.origin if paused else None
        self.paused_total = 0.0
        self.audio_epoch = 0
        self.lock = threading.RLock()

    @property
    def paused(self):
        with self.lock:
            return self.paused_at is not None

    def elapsed(self):
        with self.lock:
            return (self.paused_at or time.perf_counter()) - self.origin - self.paused_total

    def audio_position(self):
        with self.lock:
            if self.paused_at is not None:
                return None
            return time.perf_counter() - self.origin - self.paused_total, self.audio_epoch

    def pause(self):
        with self.lock:
            if self.paused_at is None:
                self.paused_at = time.perf_counter()

    def resume(self):
        with self.lock:
            if self.paused_at is not None:
                self.paused_total += time.perf_counter() - self.paused_at
                self.paused_at = None
                self.audio_epoch += 1

class ScreenCapture:
    """MSS supports physical-pixel regions on mixed-DPI, multi-monitor Windows desktops."""
    def __init__(self, region):
        import mss
        self.backend = mss.mss()
        self.region = dict(region)

    def grab(self):
        frame = np.asarray(self.backend.grab(self.region))
        return frame[:, :, :3].copy()

    def close(self):
        self.backend.close()


class AnalysisScreenCapture(ScreenCapture):
    """Use DXGI on a single display with exact region mapping, retaining MSS fallback."""
    def __init__(self, region):
        super().__init__(region)
        self.camera = None
        self.name = 'MSS'
        self.fallback_reason = ''
        if sys.platform != 'win32':
            return
        try:
            displays = self.backend.monitors[1:]
            if len(displays) != 1:
                self.fallback_reason = '다중 모니터 좌표는 MSS로 캡처합니다.'
                return
            display = displays[0]
            x = region['left'] - display['left']
            y = region['top'] - display['top']
            right = x + region['width']
            bottom = y + region['height']
            if x < 0 or y < 0 or right > display['width'] or bottom > display['height']:
                self.fallback_reason = '모니터 밖을 포함한 영역은 MSS로 캡처합니다.'
                return
            import dxcam
            self.camera = dxcam.create(region=(x, y, right, bottom), output_color='BGR')
            if (self.camera.width, self.camera.height) != (display['width'], display['height']):
                raise RuntimeError('DXGI 출력 해상도가 선택한 모니터와 다릅니다.')
        except Exception as exc:
            self.disable_camera(exc)

    def disable_camera(self, error):
        self.fallback_reason = str(error)
        camera, self.camera = self.camera, None
        if camera is not None:
            try:
                camera.release()
            except Exception:
                pass

    def grab(self):
        if self.camera is not None:
            try:
                frame = self.camera.grab(new_frame_only=False)
                if frame is not None:
                    expected = (self.region['height'], self.region['width'], 3)
                    if frame.shape != expected:
                        raise RuntimeError('DXGI 캡처 크기가 선택 영역과 다릅니다.')
                    self.name = 'DXGI'
                    return frame
            except Exception as exc:
                self.disable_camera(exc)
        self.name = 'MSS'
        return super().grab()

    def close(self):
        try:
            if self.camera is not None:
                self.camera.release()
                self.camera = None
        finally:
            super().close()


def open_capture(region, *, analysis=False):
    if 'window' in region:
        from .window_capture import WindowCapture
        return WindowCapture(region)
    return AnalysisScreenCapture(region) if analysis else ScreenCapture(region)
