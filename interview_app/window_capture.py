"""Capture one Windows window in its own physical-pixel coordinates."""
import ctypes
from ctypes import wintypes
import os
import sys
import threading
import time


class WindowCaptureError(RuntimeError):
    pass


def _window_api():
    user = ctypes.WinDLL('user32')
    user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    for name in ('IsWindowVisible', 'IsIconic'):
        getattr(user, name).argtypes = [wintypes.HWND]
    return user


def _process_id(user, handle):
    pid = wintypes.DWORD()
    user.GetWindowThreadProcessId(handle, ctypes.byref(pid))
    return pid.value


def list_capture_windows():
    if sys.platform != 'win32':
        return []
    user = _window_api()
    dwm = ctypes.WinDLL('dwmapi')
    dwm.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
    windows = []
    enum_callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @enum_callback
    def add_window(handle, _):
        if not user.IsWindowVisible(handle):
            return True
        pid = _process_id(user, handle)
        if not pid or pid == os.getpid():
            return True
        cloaked = wintypes.DWORD()
        dwm.DwmGetWindowAttribute(handle, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
        if not cloaked.value:
            title = ctypes.create_unicode_buffer(512)
            if user.GetWindowTextW(handle, title, len(title)):
                windows.append({'hwnd': handle, 'pid': pid, 'title': title.value})
        return True

    user.EnumWindows.argtypes = [enum_callback, wintypes.LPARAM]
    user.EnumWindows(add_window, 0)
    return windows


class WindowCapture:
    # Measure grace from the selected window's last frame, regardless of desktop order.
    stale_after = .75
    name = 'WGC · 창 캡처'
    fallback_reason = ''

    def __init__(self, region):
        if sys.platform != 'win32':
            raise WindowCaptureError('창 캡처는 Windows에서 사용할 수 있습니다.')
        try:
            from windows_capture import WindowsCapture
        except ImportError as exc:
            raise WindowCaptureError('창 캡처 모듈이 없습니다. install.ps1로 의존성을 설치하세요.') from exc

        self.window = region['window']
        self.user = _window_api()
        self._validate_window()
        self.expected_size = tuple(region.get('window_size', ()))
        self.crop = None
        if self.expected_size:
            left, top = region['left'], region['top']
            right, bottom = left + region['width'], top + region['height']
            width, height = self.expected_size
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise WindowCaptureError('영상 영역이 창 밖에 있습니다. 영상 영역을 다시 선택하세요.')
            self.crop = (slice(top, bottom), slice(left, right))

        self.frame = None
        self.frame_received_at = 0.
        self.copy_interval = 0.
        self.error = None
        self.updated = threading.Event()
        self.lock = threading.Lock()
        try:
            self.capture = WindowsCapture(window_hwnd=self.window['hwnd'], cursor_capture=False)
            self.capture.event(self.on_frame_arrived)
            self.capture.event(self.on_closed)
            self.control = self.capture.start_free_threaded()
        except Exception as exc:
            raise WindowCaptureError(f'선택한 창의 캡처를 시작할 수 없습니다. {exc}') from exc

    def _validate_window(self, *, allow_minimized=False):
        handle = self.window['hwnd']
        if _process_id(self.user, handle) != self.window['pid'] or not self.user.IsWindowVisible(handle):
            raise WindowCaptureError('선택한 창을 찾을 수 없습니다. 영상 영역을 다시 선택하세요.')
        minimized = bool(self.user.IsIconic(handle))
        if minimized and not allow_minimized:
            raise WindowCaptureError('선택한 창이 최소화되어 있습니다. 창을 복원하고 다시 시도하세요.')
        return not minimized

    def limit_copy_rate(self, analysis_fps):
        with self.lock:
            # Keep a newer frame available between analysis ticks without copying every source update.
            self.copy_interval = 1 / (2 * analysis_fps)

    def on_frame_arrived(self, frame, _):
        pixels = frame.frame_buffer
        height, width = pixels.shape[:2]
        now = time.monotonic()
        with self.lock:
            if self.expected_size and (width, height) != self.expected_size:
                self.error = '선택한 창의 크기가 바뀌었습니다. 영상 영역을 다시 선택하세요.'
            elif self.error is None and now - self.frame_received_at >= self.copy_interval:
                if self.crop:
                    pixels = pixels[self.crop]
                # The native frame buffer belongs to the capture callback.
                self.frame = pixels[:, :, :3].copy()
                self.frame_received_at = now
            self.updated.set()

    def on_closed(self):
        with self.lock:
            self.error = '선택한 창의 캡처가 끝났습니다. 영상 영역을 다시 선택하세요.'
            self.updated.set()

    def grab(self):
        self._validate_window()
        if not self.updated.wait(timeout=1.5):
            raise WindowCaptureError('선택한 창의 프레임을 받지 못했습니다. 창을 열고 영상을 재생한 뒤 다시 시도하세요.')
        self._validate_window()
        with self.lock:
            self._check_capture()
            return self.frame

    def grab_live(self):
        visible = self._validate_window(allow_minimized=True)
        with self.lock:
            self._check_capture()
            if not visible:
                self.frame_received_at = 0.
                return None
            if self.frame_received_at and time.monotonic() - self.frame_received_at <= self.stale_after:
                return self.frame
            return None

    def _check_capture(self):
        if self.error or self.control.is_finished():
            raise WindowCaptureError(self.error or '선택한 창의 캡처가 끝났습니다.')

    def close(self):
        control, self.control = self.control, None
        if control is None:
            return
        try:
            if not control.is_finished():
                control.stop()
        finally:
            self.capture = None
