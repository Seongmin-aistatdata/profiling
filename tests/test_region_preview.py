"""Real Qt dialog lifecycle and coordinate mapping with an observed screen source."""
import time
from types import SimpleNamespace

import mss
import numpy as np
import pytest
from PySide6.QtCore import QRect, QRectF, QTimer
from PySide6.QtWidgets import QApplication, QWidget, QDialog, QDialogButtonBox

from interview_app import app as ui
from interview_app import capture
from interview_app import window_capture


def wait_for(qt, condition):
    deadline = time.monotonic() + 3
    while not condition() and time.monotonic() < deadline:
        qt.processEvents()
        time.sleep(.002)
    assert condition(), 'Preview operation did not finish'


@pytest.fixture
def preview(monkeypatch):
    qt = QApplication.instance() or QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    monitors = [dict(left=0, top=0, width=640, height=480),
                dict(left=-800, top=-50, width=800, height=600)]
    class Displays:
        def __enter__(self):
            self.monitors = [monitors[0], *monitors]
            return self
        def __exit__(self, *args):
            pass
    monkeypatch.setattr(mss, 'mss', Displays)
    monkeypatch.setattr(window_capture, 'list_capture_windows', lambda: [])
    state = dict(grabs=0, closes=0, fail=False, captures=[])
    class Source:
        def __init__(self, region):
            self.region = dict(region)
        def grab(self):
            visible = [w for w in qt.topLevelWidgets() if w.isVisible() and not w.isMinimized()]
            desktop = QRect()
            for screen in qt.screens(): desktop = desktop.united(screen.geometry())
            assert visible and all(not w.frameGeometry().intersects(desktop) for w in visible)
            state['grabs'] += 1
            state['captures'].append(self.region)
            if state['fail']:
                raise OSError('Synthetic screen capture failure')
            return np.full((self.region['height'], self.region['width'], 3), state['grabs']*20, np.uint8)
        def close(self):
            state['closes'] += 1
    monkeypatch.setattr(capture, 'ScreenCapture', Source)
    main = QWidget(); main.resize(500, 300); main.setWindowOpacity(.73); main.show()
    old_opacity = main.windowOpacity()
    main_position = main.pos()
    hidden = QWidget(); hidden.setWindowOpacity(.41)
    dialog = ui.RegionDialog(main)
    assert dialog.monitors.currentIndex() == -1
    dialog.monitors.setCurrentIndex(0)
    dialog._capture_timer.setInterval(1)
    dialog.show()
    try:
        wait_for(qt, lambda: dialog.canvas.pix is not None and not dialog._refreshing)
        yield SimpleNamespace(qt=qt, main=main, hidden=hidden, dialog=dialog,
                              state=state, monitors=monitors, opacity=old_opacity,
                              main_position=main_position, dialog_position=dialog.pos())
    finally:
        dialog.reject(); main.close(); hidden.close(); qt.processEvents()


def select_middle(canvas):
    r = canvas.image_rect()
    canvas.selection = QRectF(r.left()+r.width()*.25, r.top()+r.height()*.25,
                              r.width()*.5, r.height()*.5)


def test_initial_preview_omits_app_windows_and_restores_state(preview):
    p = preview
    assert p.state['grabs'] == p.state['closes'] == 1
    assert p.dialog.canvas.pix is not None
    assert p.main.isVisible() and p.dialog.isVisible()
    assert p.main.windowOpacity() == pytest.approx(p.opacity)
    assert p.dialog.windowOpacity() == 1
    assert p.main.pos() == p.main_position
    assert not p.hidden.isVisible()
    assert p.hidden.windowOpacity() == pytest.approx(.41, abs=.01)


def test_repeated_refresh_updates_pixels_and_keeps_physical_selection(preview):
    p = preview; select_middle(p.dialog.canvas)
    selected = p.dialog.canvas.physical_rect(p.monitors[0])
    for _ in range(3):
        previous = p.dialog.canvas.pix.toImage().pixelColor(0, 0).red()
        p.dialog.refresh()
        p.dialog.refresh()  # A duplicate request must not create a second capture.
        assert not p.dialog.refresh_button.isEnabled()
        assert not p.dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
        wait_for(p.qt, lambda: not p.dialog._refreshing)
        assert p.dialog.canvas.pix.toImage().pixelColor(0, 0).red() != previous
        assert p.dialog.canvas.physical_rect(p.monitors[0]) == selected
        assert p.main.windowOpacity() == pytest.approx(p.opacity)
    assert p.state['grabs'] == p.state['closes'] == 4


def test_monitor_switch_clears_old_selection_and_uses_negative_origin(preview):
    p = preview; select_middle(p.dialog.canvas)
    p.dialog.monitors.setCurrentIndex(1)
    wait_for(p.qt, lambda: not p.dialog._refreshing)
    assert p.dialog.canvas.selection.isEmpty()
    assert p.state['captures'][-1] == p.monitors[1]
    select_middle(p.dialog.canvas)
    assert p.dialog.canvas.physical_rect(p.monitors[1]) == dict(left=-600, top=100, width=400, height=300)


def test_capture_error_restores_windows_and_allows_retry(preview):
    p = preview; select_middle(p.dialog.canvas)
    selected = QRectF(p.dialog.canvas.selection)
    image = p.dialog.canvas.pix.cacheKey()
    p.state['fail'] = True
    p.dialog.refresh(); wait_for(p.qt, lambda: not p.dialog._refreshing)
    assert p.dialog.canvas.pix.cacheKey() == image
    assert p.dialog.canvas.selection == selected
    assert 'Synthetic screen capture failure' in p.dialog.refresh_status.text()
    assert p.main.windowOpacity() == pytest.approx(p.opacity)
    assert p.dialog.windowOpacity() == 1 and p.dialog.refresh_button.isEnabled()
    assert p.main.pos() == p.main_position
    assert p.dialog.pos() == p.dialog_position
    assert p.state['closes'] == p.state['grabs']
    p.state['fail'] = False
    p.dialog.refresh(); wait_for(p.qt, lambda: not p.dialog._refreshing)
    assert '최신 원본 화면' in p.dialog.refresh_status.text()


def test_failed_monitor_change_cannot_confirm_old_frame_on_new_monitor(preview):
    p = preview; select_middle(p.dialog.canvas)
    p.state['fail'] = True
    p.dialog.monitors.setCurrentIndex(1)
    wait_for(p.qt, lambda: not p.dialog._refreshing)
    assert not p.dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
    p.dialog.accept_region()
    assert p.dialog.region is None and p.dialog.isVisible()


def test_cancel_pending_refresh_restores_windows_and_stops_timer(preview):
    p = preview; previous = p.state['grabs']
    p.dialog._capture_timer.setInterval(1000)
    p.dialog.refresh()
    assert p.main.pos() != p.main_position
    p.dialog.reject(); p.qt.processEvents()
    assert not p.dialog._capture_timer.isActive() and not p.dialog._refreshing
    assert p.main.windowOpacity() == pytest.approx(p.opacity)
    assert p.main.pos() == p.main_position
    assert p.state['grabs'] == previous


def test_modal_exec_survives_refresh_and_returns_only_after_confirmation(preview):
    p = preview
    QTimer.singleShot(0, p.dialog.refresh)
    def confirm():
        if p.dialog._refreshing:
            QTimer.singleShot(5, confirm)
        else:
            select_middle(p.dialog.canvas)
            p.dialog.accept_region()
    QTimer.singleShot(5, confirm)
    QTimer.singleShot(2000, p.dialog.reject)  # Bound a broken modal loop.
    assert p.dialog.exec() == QDialog.DialogCode.Accepted
    assert p.dialog.region == dict(left=160, top=120, width=320, height=240)
    assert p.state['grabs'] == 2
    assert p.main.windowOpacity() == pytest.approx(p.opacity)


def test_canvas_resize_keeps_same_source_pixels(preview):
    p = preview; select_middle(p.dialog.canvas)
    selected = p.dialog.canvas.physical_rect(p.monitors[0])
    p.dialog.resize(1200, 800); p.qt.processEvents()
    assert p.dialog.canvas.physical_rect(p.monitors[0]) == selected


def test_partial_window_exclusion_failure_rolls_back_without_capturing(preview, monkeypatch):
    p = preview
    previous = p.state['grabs']
    move = p.dialog.move
    fail_next = [True]
    def fail_once(*args):
        if fail_next[0]:
            fail_next[0] = False
            raise RuntimeError('Synthetic window move failure')
        return move(*args)
    monkeypatch.setattr(p.dialog, 'move', fail_once)
    p.dialog.refresh()
    assert not p.dialog._refreshing
    assert p.state['grabs'] == previous
    assert p.main.pos() == p.main_position
    assert p.dialog.pos() == p.dialog_position
    assert '원본 화면 준비 실패' in p.dialog.refresh_status.text()
    assert p.dialog.refresh_button.isEnabled()


def test_maximized_parent_returns_to_maximized_state(preview):
    p = preview
    p.main.showMaximized(); p.qt.processEvents()
    normal_geometry = p.main.normalGeometry()
    p.dialog.refresh(); wait_for(p.qt, lambda: not p.dialog._refreshing)
    p.qt.processEvents()
    assert p.main.isMaximized()
    assert p.main.normalGeometry() == normal_geometry


def test_face_preview_uses_same_desktop_exclusion_and_normalized_coordinates(preview):
    from interview_app.face_region import FaceRegionDialog

    p = preview
    region = dict(left=-600, top=100, width=400, height=300)
    face = FaceRegionDialog(region, p.main)
    face._capture_timer.setInterval(1)
    face.show()
    try:
        wait_for(p.qt, lambda: face.canvas.pix is not None and not face._refreshing)
        assert p.state['captures'][-1] == region
        select_middle(face.canvas)
        face.refresh()
        wait_for(p.qt, lambda: not face._refreshing)
        face.accept_region()
        assert face.face_roi == dict(x=.25, y=.25, width=.5, height=.5)
        assert p.main.pos() == p.main_position
    finally:
        face.reject()


def test_window_selection_and_face_preview_use_same_source(preview, monkeypatch):
    from interview_app import window_capture
    from interview_app.face_region import FaceRegionDialog

    p = preview
    window = dict(hwnd=123, pid=45, title='Browser')
    monkeypatch.setattr(window_capture, 'list_capture_windows', lambda: [window])
    captured = []

    class WindowSource:
        def __init__(self, region):
            captured.append(region)
            self.shape = (region.get('height', 480), region.get('width', 640), 3)

        def grab(self):
            assert p.main.pos() == p.main_position
            return np.zeros(self.shape, dtype=np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(window_capture, 'WindowCapture', WindowSource)
    selection = ui.RegionDialog(p.main)
    selection._capture_timer.setInterval(1)
    selection.monitors.setCurrentIndex(len(p.monitors))
    selection.show()
    try:
        wait_for(p.qt, lambda: selection.canvas.pix is not None and not selection._refreshing)
        select_middle(selection.canvas)
        selection.accept_region()
        region = selection.region
        assert region == dict(left=160, top=120, width=320, height=240, window=window, window_size=[640, 480])
        face = FaceRegionDialog(region, p.main)
        face._capture_timer.setInterval(1)
        face.show()
        try:
            wait_for(p.qt, lambda: face.canvas.pix is not None and not face._refreshing)
            select_middle(face.canvas)
            face.accept_region()
            assert face.face_roi == dict(x=.25, y=.25, width=.5, height=.5)
        finally:
            face.reject()
        source = capture.open_capture(region, analysis=True)
        assert source.grab().shape == (240, 320, 3)
        source.close()
        assert captured == [{'window': window}, region, region]
    finally:
        selection.reject()


def test_window_capture_crops_owned_pixels_and_rejects_resized_source(monkeypatch):
    import sys
    from interview_app import window_capture

    user = SimpleNamespace(IsWindowVisible=lambda _: True, IsIconic=lambda _: False)
    monkeypatch.setattr(window_capture, 'sys', SimpleNamespace(platform='win32'))
    monkeypatch.setattr(window_capture, '_window_api', lambda: user)
    monkeypatch.setattr(window_capture, '_process_id', lambda *_: 45)
    control = SimpleNamespace(is_finished=lambda: False, stop=lambda: None)
    now = 100.
    monkeypatch.setattr(window_capture, 'time', SimpleNamespace(monotonic=lambda: now))

    class Native:
        def __init__(self, *, window_hwnd, cursor_capture):
            assert window_hwnd == 123 and not cursor_capture

        def event(self, handler):
            setattr(self, handler.__name__, handler)

        def start_free_threaded(self):
            return control

    monkeypatch.setitem(sys.modules, 'windows_capture', SimpleNamespace(WindowsCapture=Native))
    region = dict(left=3, top=4, width=6, height=7, window=dict(hwnd=123, pid=45), window_size=[15, 16])
    source = capture.open_capture(region, analysis=True)
    try:
        pixels = np.arange(16*15*4, dtype=np.uint8).reshape(16, 15, 4)
        expected = pixels[4:11, 3:9, :3].copy()
        source.capture.on_frame_arrived(SimpleNamespace(frame_buffer=pixels), None)
        pixels[:] = 0
        np.testing.assert_array_equal(source.grab(), expected)
        np.testing.assert_array_equal(source.grab_live(), expected)
        now += 2
        assert source.grab_live() is None
        user.IsIconic = lambda _: True
        assert source.grab_live() is None
        with pytest.raises(window_capture.WindowCaptureError, match='최소화'):
            source.grab()
        user.IsIconic = lambda _: False
        source.capture.on_frame_arrived(SimpleNamespace(frame_buffer=pixels), None)
        np.testing.assert_array_equal(source.grab_live(), pixels[4:11, 3:9, :3])
        source.capture.on_frame_arrived(SimpleNamespace(frame_buffer=pixels[:14]), None)
        with pytest.raises(window_capture.WindowCaptureError, match='크기가 바뀌었습니다'):
            source.grab()
    finally:
        source.close()
