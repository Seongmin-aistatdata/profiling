"""Real Qt plot data, visible isolated points, missing intervals and restored ranges."""
import numpy as np
import time
from pathlib import Path
from types import SimpleNamespace
from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QListWidget, QMessageBox
from interview_app import app as ui
from interview_app import workers
from interview_app.demo import create_demo
from interview_app.report_files import remember_report_path
from interview_app.storage import Session


def make_window(monkeypatch,tmp_path):
    qt=QApplication.instance() or QApplication([]);qt.setQuitOnLastWindowClosed(False)
    monkeypatch.setattr(ui,'ROOT',tmp_path);monkeypatch.setattr(ui,'devices',lambda:[])
    return qt,ui.MainWindow()


def test_speaker_count_visible_and_used_for_manual_run(monkeypatch, tmp_path):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QPushButton

    qt, window = make_window(monkeypatch, tmp_path)
    window.setStyleSheet(ui.STYLE)
    window.show()
    qt.processEvents()
    folder = tmp_path / 'speakers'
    audio = [['chunk.wav', 0., 5.]]
    session = Session(folder)
    session.set_meta('audio_chunks', audio)
    session.set_meta('speaker_count_requested', 3)
    session.utterance(0., 5., 'saved speech')
    session.close()
    window.open_session(folder)
    entry = window.speaker_count_input
    plus, minus = window.speaker_count_control.findChildren(QPushButton)
    calls = []
    signal = SimpleNamespace(connect=lambda _: None)

    def create_worker(session, count, *, denoise, parameters):
        return SimpleNamespace(status=signal, progress=signal, finished=signal,
                               start=lambda: calls.append((count, denoise, parameters)))

    monkeypatch.setattr(ui, 'SpeakerWorker', create_worker)

    try:
        assert entry.isVisible() and entry.isEnabled()
        assert entry.contentsRect().width() >= 40 and entry.text() == '3'
        QTest.mouseClick(plus, Qt.MouseButton.LeftButton)
        assert entry.text() == '4'
        QTest.mouseClick(minus, Qt.MouseButton.LeftButton)
        assert entry.text() == '3'
        QTest.mouseClick(entry, Qt.MouseButton.LeftButton)
        QTest.keyClick(entry, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClicks(entry, '12x')
        assert entry.text() == '12'
        QTest.mouseClick(window.speaker_button, Qt.MouseButton.LeftButton)
        assert calls == [(12, True, {})] and not entry.isEnabled()
        window.speaker_worker = None
        window.tick()
        QTest.mouseClick(minus, Qt.MouseButton.LeftButton)
        assert entry.text() == '11'
        window.audio_manifest = audio
        window.ending = True
        window.finish_session()
        assert calls == [(12, True, {})] and window.speaker_worker is None
        assert window.speaker_button.isEnabled()
        window.speaker_denoise_input.setChecked(False)
        window.speaker_parameters = {'min_duration_on': .35}
        QTest.mouseClick(window.speaker_button, Qt.MouseButton.LeftButton)
        assert calls == [(12, True, {}), (11, False, {'min_duration_on': .35})]
        window.speaker_worker = None
        window.session.set_meta('speaker_model', 'test')
        window.refresh_transcript()
        window.tick()
        assert window.speaker_button.text() == '화자 분리 재실행'
        entry.setText('1')
        QTest.mouseClick(minus, Qt.MouseButton.LeftButton)
        assert entry.text() == '' and entry.placeholderText()
    finally:
        window.speaker_worker = None
        window.ending = False
        window.close()
        qt.processEvents()


def test_speaker_ai_correction_waits_for_separate_button_and_consent(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QCheckBox, QDialog
    from interview_app.diarization import align_transcript

    qt, window = make_window(monkeypatch, tmp_path)
    folder = tmp_path / 'manual_ai'
    session = Session(folder)
    session.set_meta('audio_chunks', [['chunk.wav', 0., 5.]])
    session.utterance(0., 5., 'saved speech')
    session.close()
    local_calls, ai_calls, prompts = [], [], []
    signal = SimpleNamespace(connect=lambda _: None)

    def create_local(session, count, *, denoise, parameters):
        return SimpleNamespace(status=signal, progress=signal, finished=signal, error='', reviews=0,
                               start=lambda: local_calls.append(session.folder), deleteLater=lambda: None)

    def create_ai(session, model):
        ai_calls.append((session.folder, model))
        return SimpleNamespace(status=signal, progress=signal, finished=signal, start=lambda: None)

    def confirm(parent, title, text, buttons, default):
        prompts.append(text)
        return QMessageBox.StandardButton.No if len(prompts) == 1 else QMessageBox.StandardButton.Yes

    def inspect_settings(dialog):
        assert not dialog.findChildren(QCheckBox)
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ui, 'SpeakerWorker', create_local)
    monkeypatch.setattr(ui, 'SpeakerCorrectionWorker', create_ai)
    monkeypatch.setattr(QMessageBox, 'question', confirm)
    monkeypatch.setattr(QDialog, 'exec', inspect_settings)
    try:
        window.open_session(folder)
        window.ai_model_id = 'test-model'
        assert not window.speaker_correction_button.isEnabled()
        window.speaker_options_button.click()
        window.speaker_button.click()
        assert local_calls == [folder] and not ai_calls and not prompts
        rows = window.session.rows('transcript')
        window.session.save_speaker_assignments('sherpa-onnx', align_transcript(rows, [(0., 5., 0, .9)]))
        window.speaker_diarization_finished()
        assert window.speaker_correction_button.isEnabled() and not ai_calls and not prompts
        window.speaker_correction_button.click()
        assert not ai_calls and 'sherpa-onnx 모델로 화자 분리 후' in prompts[0]
        window.speaker_correction_button.click()
        assert ai_calls == [(folder, 'test-model')]
        assert not window.speaker_correction_button.isEnabled()
    finally:
        window.speaker_worker = None
        window.speaker_correcting = False
        window.close()
        qt.processEvents()


def test_record_controls_locked_and_empty_ai_prompt(monkeypatch, tmp_path):
    from PySide6.QtTest import QTest

    qt, window = make_window(monkeypatch, tmp_path)
    messages = []
    monkeypatch.setattr(QMessageBox, 'information', lambda _, title, message: messages.append(message))
    try:
        window.tick()
        QTest.mouseClick(window.gpt_button, Qt.MouseButton.LeftButton)
        assert '분석을 진행' in messages[-1]
        window.session = Session(create_demo(tmp_path / 'session'))
        window.clock = SimpleNamespace(elapsed=lambda: 0.)
        window.running = True
        window.tick()
        assert not any(button.isEnabled() for button in window.record_navigation)
        assert window.fps.currentText() == '8 FPS'
    finally:
        window.running = False
        window.close()
        qt.processEvents()


def test_live_baseline_raw_values_and_missing_gap(monkeypatch,tmp_path):
    qt,window=make_window(monkeypatch,tmp_path)
    data={'score':None,'quality':1.,'features':{'head_yaw':.1},'reason':'기준선 수집 1/30초','contributions':{}}
    window.measurement(1,data)
    assert window.graph_empty.isVisible() and '기준선 수집' in window.graph_empty.toPlainText()
    window.measurement(1.125,data)
    starts, ends = window.graph_gaps
    assert starts.tolist() == [0.] and ends[0] > 1.125
    window.clear_analysis_view()
    window.measurement(1,data)
    window.graph_metric.setCurrentIndex(window.graph_metric.findData('head_yaw'))
    x,y=window.curve.getOriginalDataset()
    assert x.tolist()==[1.] and y.tolist()==[.1]
    assert not window.graph_empty.isVisible() and not window.limit_line.isVisible()
    assert window.graph_points.scatter.points().size==1
    window.measurement(1.125,{**data,'quality':0,'features':{},'reason':'얼굴 미검출'})
    window.measurement(1.25,{**data,'features':{'head_yaw':.3}})
    assert np.isnan(window.curve.getOriginalDataset()[1][1])
    assert not window.curve.opts['connect'].any()
    assert any(left < 1.125 < right for left, right in zip(*window.graph_gaps))
    gap_x, gap_y = window.missing_line.getOriginalDataset()
    np.testing.assert_allclose(gap_x[-2:], [1., 1.25])
    np.testing.assert_allclose(gap_y[-2:], [.1, .3])
    window.plot.setYRange(4, 8, padding=0)
    np.testing.assert_allclose(window.missing_line.getOriginalDataset()[1][-2:], [.1, .3])
    assert window.missing_line.opts['connect'] == 'pairs'
    window.graph_metric.setCurrentIndex(0)
    window.measurement(31,{**data,'score':1.2,'reason':'개인 기준선 대비 변화'})
    assert window.limit_line.isVisible() and not window.graph_empty.isVisible()
    assert 'measurements' not in window.stats
    window.close();qt.processEvents()


def test_zoom_graph_colors_coexist_with_missing_lines_and_reload(monkeypatch, tmp_path):
    from interview_app.scoring import ZOOM_LINE_COLOR

    qt, window = make_window(monkeypatch, tmp_path)
    folder = tmp_path / 'zoom_graph'
    saved = Session(folder, True, {'duration': 1.5, 'fps': 4})
    samples = [(0., 1., 'tracked'), (.25, None, 'zoom'), (.5, None, 'missing'),
               (.75, 4., 'tracked'), (1., None, 'zoom'), (1.25, 5., 'tracked')]

    def data(tracking):
        return {'tracking': tracking, 'features': {}, 'reason': 'test'}

    for t, score, tracking in samples:
        saved.sample(t, score, float(tracking == 'tracked'), data(tracking))
    saved.close()
    try:
        window.duration = 1.5
        for t, score, tracking in samples:
            window.measurement(t, {**data(tracking), 'score': score, 'quality': float(tracking == 'tracked')})
        x, y = window.zoom_line.getOriginalDataset()
        np.testing.assert_allclose(x, [0., .375, .75, 1.25])
        np.testing.assert_allclose(y, [1., 2.5, 4., 5.])
        np.testing.assert_allclose(window.missing_line.getOriginalDataset()[0], [.375, .75])
        assert window.zoom_line.opts['pen'].color().name().lower() == ZOOM_LINE_COLOR.lower()
        window.open_session(folder)
        np.testing.assert_allclose(window.zoom_line.getOriginalDataset()[0], x)
        np.testing.assert_allclose(window.missing_line.getOriginalDataset()[0], [.375, .75])
        window.clear_analysis_view()
        assert window.zoom_times == [] and window.zoom_line.getOriginalDataset()[0] is None
    finally:
        window.close()
        qt.processEvents()


def test_manual_speaker_role_accepts_reuses_and_saves_typed_label(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QAbstractItemView, QComboBox, QDialog, QDialogButtonBox
    from interview_app.workspace_v2 import SPEAKER_ROW_COLORS

    qt, window = make_window(monkeypatch, tmp_path)
    folder = tmp_path / 'manual_speaker'
    session = Session(folder)
    for index in range(80):
        session.utterance(index * 2., index * 2. + 2., f'Line {index + 1}')
    session.close()
    errors = []

    def save_role(label, *, existing=False):
        dialog = qt.activeModalWidget()
        try:
            assert isinstance(dialog, QDialog)
            role = dialog.findChild(QComboBox)
            assert role.isEditable()
            if existing:
                index = role.findText(label)
                assert index >= 0
                role.setCurrentIndex(index)
            else:
                role.lineEdit().insert(f'  {label}  ')
            dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save).click()
        except Exception as exc:
            errors.append(exc)
        finally:
            if dialog is not None and dialog.isVisible():
                dialog.reject()

    try:
        window.open_session(folder)
        window.show()
        qt.processEvents()
        table = window.transcript_table
        scrollbar = table.verticalScrollBar()
        label = '담당 수사관 A'
        for row, existing in ((23, False), (24, True)):
            table.selectRow(row)
            table.scrollToItem(table.item(row, 0), QAbstractItemView.ScrollHint.PositionAtCenter)
            scroll = scrollbar.value()
            assert 0 < scroll < scrollbar.maximum()
            QTimer.singleShot(0, lambda: save_role(label, existing=existing))
            window.speaker_manual_button.click()
            qt.processEvents()
            assert not errors, errors
            assert table.item(row, 1).text().startswith(label + '\n')
            assert table.currentRow() == row
            assert scrollbar.value() == scroll
            for column in range(table.columnCount()):
                assert table.item(row, column).background().color() == SPEAKER_ROW_COLORS[(True, False)]
        window.session.utterance(160., 162., 'New line')
        window.refresh_transcript()
        qt.processEvents()
        assert table.rowCount() == 81
        assert table.currentRow() == 24 and scrollbar.value() == scroll
        window.open_session(folder)
        assert [window.transcript_rows[row]['speaker'] for row in (23, 24)] == [label, label]
    finally:
        window.close()
        qt.processEvents()


def test_reference_audio_accepts_clock_times_over_model_overlap(monkeypatch, tmp_path):
    import json
    import wave

    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox
    from interview_app.diarization import align_transcript
    from interview_app.workspace_v2 import SPEAKER_ROW_COLORS

    qt, window = make_window(monkeypatch, tmp_path)
    folder = tmp_path / 'reference_clock'
    session = Session(folder, True, {'audio_chunks': [('reference.wav', 435., 10.)]})
    with wave.open(str(folder / 'audio' / 'reference.wav'), 'wb') as output:
        output.setparams((1, 2, 16000, 0, 'NONE', ''))
        output.writeframes(bytes(10 * 16000 * 2))
    row_id = session.utterance(435.797, 443.797, 'Reference passage')
    session.save_speaker_assignments('sherpa-onnx', align_transcript(session.rows('transcript'), [
        (435.797, 443.797, 0, .9), (438., 439., 1, .9),
    ]))
    invalid = dict(session.speaker_reviews()[row_id], reference=[435.797, 443.797])
    invalid.pop('reason')
    session.write('UPDATE speaker_review SET data=? WHERE row_id=?', (json.dumps(invalid), row_id))
    session.close()
    failures = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda _, title, text: failures.append(text))

    def confirm():
        dialog = qt.activeModalWidget()
        try:
            assert isinstance(dialog, QDialog)
            role = dialog.findChild(QComboBox)
            role.setEditText('참고인')
            dialog.findChild(QCheckBox).setChecked(True)
            start, end = dialog.findChildren(QDoubleSpinBox)
            assert (start.text(), end.text()) == ('07:15.797', '07:23.797')
            end.stepDown()
            assert end.text() == '07:23.697'
            for field, stamp in ((start, '07:16.125'), (end, '07:22.010')):
                field.setFocus()
                field.lineEdit().selectAll()
                QTest.keyClicks(field.lineEdit(), stamp)
                assert field.lineEdit().text() == stamp
            dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save).click()
        except Exception as exc:
            failures.append(exc)
        finally:
            if dialog is not None and dialog.isVisible():
                dialog.reject()

    try:
        window.open_session(folder)
        assert window.transcript_table.item(0, 0).background().color() == SPEAKER_ROW_COLORS[(False, True)]
        assert window.speaker_review_table.rowCount() == 1
        assert not window.session.speaker_references()
        QTimer.singleShot(0, confirm)
        window.speaker_manual_button.click()
        assert not failures, failures
        assert window.session.speaker_references() == [
            {'id': row_id, 'role': '참고인', 'start': 436.125, 'end': 442.01},
        ]
        assert window.session.speaker_reviews()[row_id]['overlaps'] == [[438., 439.]]
        assert window.transcript_table.item(0, 1).background().color() == SPEAKER_ROW_COLORS[(True, True)]
        assert window.speaker_review_table.rowCount() == 0
    finally:
        window.close()
        qt.processEvents()


def test_role_review_tab_removes_manually_assigned_and_ai_corrected_rows(monkeypatch, tmp_path):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox
    from interview_app.diarization import align_transcript
    from interview_app.speaker_reference import OVERLAP

    qt, window = make_window(monkeypatch, tmp_path)
    folder = tmp_path / 'role_review'
    session = Session(folder)
    for index in range(5):
        session.utterance(index * 2, (index + 1) * 2, f'Line {index + 1}')
    rows = session.rows('transcript')
    session.save_speaker_assignments('sherpa-onnx', align_transcript(rows, [
        (0, 2, '진행자', .9), (2, 4, None, .7), (4, 6, OVERLAP, 0.), (6, 8, None, .6), (8, 10, None, .6),
    ], reference_guided=True), diagnostics={'selected': {'fixed_roles': ['진행자', '참고인']}})
    session.close()
    failures = []

    def confirm():
        dialog = qt.activeModalWidget()
        try:
            assert isinstance(dialog, QDialog)
            assert dialog.windowTitle().endswith('#2')
            assert all('기존 그룹' not in button.text() for button in dialog.findChild(QDialogButtonBox).buttons())
            dialog.findChild(QComboBox).setEditText('참고인')
            dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save).click()
        except Exception as exc:
            failures.append(exc)
        finally:
            if dialog is not None and dialog.isVisible():
                dialog.reject()

    try:
        window.open_session(folder)
        window.show()
        qt.processEvents()
        queue = window.speaker_review_table
        window.tabs.setCurrentWidget(queue)
        assert queue.rowCount() == 3
        assert queue.item(0, 0).text().startswith('대화 #2')
        assert queue.item(1, 0).text().startswith('대화 #4')
        assert queue.item(2, 0).text().startswith('대화 #5')
        point = queue.visualItemRect(queue.item(0, 0)).center()
        QTest.mouseClick(queue.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTimer.singleShot(0, confirm)
        QTest.mouseDClick(queue.viewport(), Qt.MouseButton.LeftButton, pos=point)
        assert not failures, failures
        assert window.tabs.currentWidget() is queue
        assert queue.rowCount() == 2 and queue.item(0, 0).text().startswith('대화 #4')
        assert window.transcript_table.item(1, 1).text().startswith('참고인\n')
        assert window.transcript_table.currentRow() == 1
        assert window.session.rows('transcript')[1]['speaker'] == '참고인'
        assert window.session.speaker_reviews()[2]['manual']

        original = {row['id']: row for row in window.session.rows('transcript')}
        changed = window.session.apply_speaker_corrections(
            window.session.meta()['speaker_run_id'], original,
            [{'id': 4, 'speaker': '진행자', 'reason': '앞선 발화의 질문이 이어집니다.', 'evidence_ids': [1]}],
            'test-model', ['test-model'])
        assert changed == 1
        window.speaker_worker = SimpleNamespace(error='', skipped=False, changed=changed, rejected=0,
                                                deleteLater=lambda: None)
        window.speaker_correction_finished()
        assert window.tabs.currentWidget() is queue
        assert queue.rowCount() == 1 and queue.item(0, 0).text().startswith('대화 #5')
        text = window.transcript_table.item(3, 1).text()
        assert text.startswith('진행자\n') and 'AI 화자 교정' in text and '대화 #1' in text

        window.open_session(folder)
        assert queue.rowCount() == 1 and queue.item(0, 0).text().startswith('대화 #5')
        assert window.transcript_table.item(3, 1).text() == text
    finally:
        window.close()
        qt.processEvents()


def test_new_session_clears_inputs_and_leaves_saved_session_on_disk(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QLabel

    qt, window = make_window(monkeypatch, tmp_path)
    folder = tmp_path / 'existing'
    saved = Session(folder, True, {'name': '저장 세션', 'source': 'https://example.net/video'})
    saved.utterance(0., 2., 'Saved line')
    saved.close()
    settings = []
    monkeypatch.setattr(window.analysis_dialog, 'exec', lambda: settings.append(True))

    try:
        assert not window.source.text()
        assert all(label.text() != '세션명' for label in window.analysis_dialog.findChildren(QLabel))
        window.open_session(folder)
        assert window.capture_source.text() == '저장된 세션 · 저장 세션' and window.source.text()
        window.region = {'left': 0, 'top': 0, 'width': 200, 'height': 100}
        window.source_offset.setText('00:03:00')
        window.new_session_button.click()
        assert settings == [True]
        assert window.session is None and window.region is None
        assert not window.source.text()
        assert window.source_offset.text() == '00:00:00'
        assert window.transcript_table.rowCount() == 0
        reopened = Session(folder)
        try:
            assert reopened.meta()['name'] == '저장 세션'
            assert reopened.rows('transcript')[0]['text'] == 'Saved line'
        finally:
            reopened.close()
    finally:
        window.close()
        qt.processEvents()


def test_other_session_button_loads_selected_folder(monkeypatch, tmp_path):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QPushButton

    qt, window = make_window(monkeypatch, tmp_path)
    root = tmp_path / 'sessions'
    monkeypatch.setattr(ui, 'SESSION_DIR', root)
    first, second, external = root / '20261115_100000_a', root / '20261115_110000_b', tmp_path / '보관 세션'
    for index, folder in enumerate((first, second, external), 1):
        session = Session(folder)
        session.set_meta('name', f'세션 {index}')
        session.sample(float(index), .9, 1., {'features': {}})
        session.utterance(0, index, f'저장된 대사 {index}')
        session.log(0, f'저장 로그 {index}')
        session.close()
    (root / 'no_database').mkdir()
    failures = []

    def open_dialog(activate):
        def choose():
            dialog = qt.activeModalWidget()
            try:
                assert isinstance(dialog, QDialog)
                listing = dialog.findChild(QListWidget)
                assert [listing.item(i).text() for i in range(listing.count())] == [second.name, first.name]
                activate(dialog, listing)
            except Exception as exc:
                failures.append(exc)
            finally:
                if dialog is not None and dialog.isVisible():
                    dialog.reject()

        QTimer.singleShot(0, choose)
        window.choose_session_button.click()
        assert not failures, failures

    try:
        open_dialog(lambda dialog, listing: dialog.findChild(QDialogButtonBox)
                    .button(QDialogButtonBox.StandardButton.Open).click())
        assert window.session.folder == second
        assert '저장된 대사 2' in window.transcript_table.item(0, 1).text()
        assert window.times == [2.]
        window.log_box.append('이전 화면 메시지')

        def double_click(dialog, listing):
            area = listing.visualItemRect(listing.item(1))
            QTest.mouseClick(listing.viewport(), Qt.MouseButton.LeftButton, pos=area.center())
            QTest.mouseDClick(listing.viewport(), Qt.MouseButton.LeftButton, pos=area.center())

        window.tabs.setCurrentWidget(window.log_box)
        open_dialog(double_click)
        assert window.session.folder == first and window.times == [1.]
        assert window.tabs.currentWidget() is window.transcript_table
        assert window.capture_source.text() == '저장된 세션 · 세션 1'
        assert '저장 로그 1' in window.log_box.toPlainText()
        assert '이전 화면 메시지' not in window.log_box.toPlainText()

        monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *args: str(external))
        open_dialog(lambda dialog, listing: next(
            button for button in dialog.findChildren(QPushButton)
            if button.text().startswith('다른 위치')).click())
        assert window.session.folder == external
        assert '저장된 대사 3' in window.transcript_table.item(0, 1).text()

        open_dialog(lambda dialog, listing: dialog.reject())
        assert window.session.folder == external
    finally:
        window.close()
        qt.processEvents()


def test_reopened_plot_resets_zoom_and_pdf_button_opens_selected_older_file(monkeypatch,tmp_path):
    qt,window=make_window(monkeypatch,tmp_path)
    window.plot.setXRange(900,1000,padding=0);window.plot.setYRange(100,200,padding=0)
    folder=create_demo(tmp_path/'session');window.open_session(folder)
    x,y=window.curve.getOriginalDataset();valid=np.isfinite(y)
    assert valid.sum()>100
    view=window.plot.viewRange()
    assert view[0][0]<=x[valid].min() and view[0][1]>=x[valid].max()
    assert view[1][0]<=y[valid].min() and view[1][1]>=y[valid].max()
    older = folder / 'report.pdf'
    older.write_bytes(b'older')
    alternative = folder / 'report_recovered.pdf'
    alternative.write_bytes(b'newer')
    remember_report_path(window.session, alternative)
    other_session = tmp_path / 'some-other-session'
    other_session.mkdir()
    (other_session / 'other.pdf').touch()
    monkeypatch.setattr(ui, 'SESSION_DIR', tmp_path)
    opened = []
    monkeypatch.setattr(ui.QDesktopServices, 'openUrl', lambda url: opened.append(url.toLocalFile()) or True)
    def choose_older():
        dialog = qt.activeModalWidget()
        listing = dialog.findChild(QListWidget)
        if listing.count() == 2:
            listing.setCurrentRow(0)
            dialog.accept()
        else:
            dialog.reject()
    QTimer.singleShot(0, choose_older)
    window.tick();assert window.open_pdf_button.isEnabled();window.open_pdf_button.click()
    assert [Path(path) for path in opened] == [older.resolve()]
    window.graph_full_range=False;window.plot.setXRange(500,600,padding=0);window.fit_graph()
    assert window.plot.viewRange()[0][1]>=x.max()
    window.close();qt.processEvents()


def test_ctrl_wheel_status_and_reference_navigation(monkeypatch, tmp_path):
    qt, window = make_window(monkeypatch, tmp_path)
    try:
        window.show()
        window.open_session(create_demo(tmp_path / 'session'))
        qt.processEvents()
        plot = window.plot
        viewport = plot.viewport()
        point = QPointF(plot.mapFromScene(plot.getViewBox().sceneBoundingRect().center()))
        start = plot.viewRange()[0]

        def scroll(delta, modifier):
            event = QWheelEvent(point, QPointF(viewport.mapToGlobal(point.toPoint())), QPoint(), QPoint(0, delta),
                                Qt.MouseButton.NoButton, modifier, Qt.ScrollPhase.NoScrollPhase, False)
            qt.sendEvent(viewport, event)

        scroll(120, Qt.KeyboardModifier.NoModifier)
        assert plot.viewRange()[0] == start
        scroll(120, Qt.KeyboardModifier.ControlModifier)
        zoomed = plot.viewRange()[0]
        assert zoomed[1] - zoomed[0] < start[1] - start[0] and not window.graph_full_range
        scroll(-120, Qt.KeyboardModifier.ControlModifier)
        np.testing.assert_allclose(plot.viewRange()[0], start)
        window.session.event(9., 10., 3., {}, '')
        window.refresh_events()
        assert window.events_table.item(0, 0).text().startswith('행동 #1')
        assert window.event_rows[0]['id'] > window.event_rows[1]['id']
        plot.setXRange(0, 10, padding=0)
        window.reference_input.setText('행동 #2')
        window.reference_input.returnPressed.emit()
        assert window.tabs.currentWidget() is window.events_table and window.graph_cursor == 84
        assert plot.viewRange()[0][0] <= 84 <= plot.viewRange()[0][1]
        window.graph_live.setChecked(True)
        before = plot.viewRange()[0]
        window.duration += 25
        window.update_graph()
        after = plot.viewRange()[0]
        np.testing.assert_allclose(np.diff(after), np.diff(before))
        assert after[1] > before[1]
        window.graph_pan_started()
        assert not window.graph_live.isChecked() and not window.graph_full_range
        window.reference_input.setText('대화 #2')
        window.jump_to_reference()
        assert window.tabs.currentWidget() is window.transcript_table and window.graph_cursor == 89
        assert window.work_mode.text() == '세션 검토 중'
        window.speaker_worker = SimpleNamespace()
        window.update_work_progress('음성 특징 비교', 35, 100)
        assert window.work_mode.text() == '화자 분리 중'
        assert window.work_progress.value() == 35 and window.work_progress.isVisible()
    finally:
        window.speaker_worker = None
        window.close()
        qt.processEvents()


def test_behavior_description_row_grows_when_description_column_narrows(monkeypatch, tmp_path):
    qt, window = make_window(monkeypatch, tmp_path)
    try:
        window.session = Session(tmp_path / 'behavior')
        details = {'고개 좌우 방향 (부분 검출)': 13.60, '고개 상하 방향 (부분 검출)': 7.71,
                   '어깨 기울기': 2.06, '상체 중심 위치': .10}
        note = '급등 후보 · 급등 시각 60.106초, 점수 1.17 → 7.20 → 3.95. 측정 항목 또는 기준선 버전 전환이 겹쳤습니다.'
        window.session.event(60.06, 60.34, 7.20, details, '', note)
        window.refresh_events()
        table = window.events_table
        window.tabs.setCurrentWidget(table)
        window.show()
        description = table.item(0, 2).text()
        assert description.endswith('고개 방향은 부분 검출 기준점으로 추정했습니다.')
        assert table.textElideMode() == Qt.TextElideMode.ElideNone

        table.setFixedWidth(810)
        qt.processEvents()
        qt.processEvents()
        wide_width, wide_height = table.columnWidth(2), table.rowHeight(0)
        table.setFixedWidth(490)
        qt.processEvents()
        qt.processEvents()
        assert table.columnWidth(2) < wide_width
        assert table.rowHeight(0) > wide_height
    finally:
        window.close()
        qt.processEvents()


def test_voice_row_click_moves_zoomed_graph_and_shows_saved_frame(monkeypatch, tmp_path):
    from PySide6.QtGui import QColor, QPixmap
    from PySide6.QtTest import QTest

    qt, window = make_window(monkeypatch, tmp_path)
    session = Session(tmp_path / 'voice')
    session.set_meta('duration', 60.)
    session.write('INSERT INTO voice(start,end,rms,pitch,pitch_variation) VALUES (?,?,?,?,?)',
                  (40., 44., .015, 110., 2.5))
    for t, color in ((0., 'blue'), (40., 'red')):
        pixmap = QPixmap(32, 24)
        pixmap.fill(QColor(color))
        assert pixmap.save(str(session.folder / 'frames' / f'frame_{t:010.3f}.jpg'))
    session.close()
    try:
        window.show()
        window.open_session(session.folder)
        table = window.voice_table
        window.tabs.setCurrentWidget(table)
        qt.processEvents()
        assert table.item(0, 0).text() == '00:00:40 - 00:00:44'
        window.plot.setXRange(0., 10., padding=0.)
        QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton,
                         pos=table.visualItemRect(table.item(0, 1)).center())
        assert window.graph_cursor == window.cursor.value() == 40.
        left, right = window.plot.viewRange()[0]
        assert left <= 40. <= 44. <= right and np.isclose(right - left, 10.)
        assert '00:00:40 — 00:00:44' in window.detail.text()
        assert window.latest_pixmap.toImage().pixelColor(0, 0).red() > 200
    finally:
        window.close()
        qt.processEvents()


def test_whisper_starts_after_the_final_wav_and_video_shutdown(monkeypatch, tmp_path):
    (tmp_path / 'settings.local.json').write_text('{"whisper":"base"}', encoding='utf-8')
    qt, window = make_window(monkeypatch, tmp_path)
    window.region = dict(left=0, top=0, width=32, height=32)
    window.audio_devices.addItem('Test loopback', 1)
    window.audio_devices.setCurrentIndex(window.audio_devices.count() - 1)
    (tmp_path / 'face_landmarker.task').touch()
    model_path = tmp_path / 'whisper-small'
    model_path.mkdir()
    (model_path / 'model.bin').touch()
    monkeypatch.setattr(ui, 'MODEL_DIR', tmp_path)
    monkeypatch.setattr(ui, 'SESSION_DIR', tmp_path / 'sessions')

    signal = SimpleNamespace(connect=lambda *_: None)
    capture = SimpleNamespace(**dict.fromkeys(
        ('frame', 'measurement', 'event', 'status', 'source_failed', 'rate', 'ready', 'finished',
         'chunk', 'recording_status', 'pause_saved'), signal), start=lambda: None, stop=lambda: None,
        flush_requested=SimpleNamespace(set=lambda: None))
    monkeypatch.setattr(ui, 'CaptureWorker', lambda *args, **kwargs: capture)
    monkeypatch.setattr(ui, 'AudioRecorder', lambda *args: capture)

    calls = []

    class Batch:
        status = finished = signal

        def __init__(self, session, model, language, device):
            self.model_name = model
            calls.append(('model', model, language, device))

        def submit(self, path, start, duration):
            calls.append((Path(path).name, start, duration))

        def finish(self):
            calls.append('finish')

        def start(self):
            calls.append('start')

        def deleteLater(self):
            pass

    monkeypatch.setattr(ui, 'Transcriber', Batch)
    try:
        assert window.model.currentText() == 'small'
        window.start()
        assert window.running and window.audio is capture and window.asr is None
        window.starting = False
        window.clock.resume()
        window.audio_ready = True
        window.audio_chunk('first.wav', 0., 8.)
        window.recording_status(True, 2.)
        window.tick()
        assert window.audio_status_label.parentWidget().objectName() == 'workStatus'
        assert '재생음 감지' in window.audio_status_label.text()
        assert 'WAV 1개 저장됨 · 2.0초 수집 중' in window.audio_status_label.text()
        assert calls == []

        window.pause()
        assert calls == [] and window.pause_pending and not window.pause_button.isEnabled()
        window.audio_chunk('pause.wav', 8., 2.)
        window.audio_pause_saved()
        assert calls == [] and window.asr is None and window.clock.paused and window.resume_button.isEnabled()
        tones = []
        monkeypatch.setattr(window, 'play_countdown_tone', tones.append)
        window.resume_button.click()
        assert window.resuming and window.work_mode.text() == '분석 재개 준비 중'
        for _ in range(5):
            window.advance_countdown()
        assert window.clock.paused and tones == [False] * 5 and not calls
        window.advance_countdown()
        assert tones == [False] * 5 + [True] and not window.clock.paused and not window.resuming
        window.stop()
        window.video_finished()
        assert not calls
        window.audio_chunk('tail.wav', 10., 2.)
        window.audio_finished()
        window.capture_finished()
        assert calls == [('model', 'small', 'en', 'cpu'), ('first.wav', 0., 8.),
                         ('pause.wav', 8., 2.), ('tail.wav', 10., 2.), 'finish', 'start']
        window.tick()
        assert window.work_mode.text() == '종료 후 음성 전사 중'
        assert window.work_progress.maximum() == 3 and window.work_progress.value() == 0
        window.session.save_chunk_transcript('first.wav', [(0., 1., 'First', [])])
        window.session.save_chunk_transcript('pause.wav', [(8., 9., 'Pause', [])])
        window.session.save_chunk_transcript('tail.wav', [(10., 11., 'Tail', [])])
        window.asr_finished()
        assert not window.ending and window.session.meta()['status'] == 'completed'
        assert [row['text'] for row in window.transcript_rows] == ['First', 'Pause', 'Tail']
        assert window.audio_status_label.text().endswith('WAV 3개 저장됨 · 전사 3문장')
        assert window.session.meta().get('speaker_model') is None
        assert not (window.session.folder / 'report.pdf').exists()
    finally:
        window.running = window.ending = False
        window.close()
        qt.processEvents()


def test_transcript_row_keeps_tags_translation_and_overlap_together(monkeypatch, tmp_path):
    from interview_app.diarization import align_transcript
    qt, window = make_window(monkeypatch, tmp_path)
    session = Session(tmp_path / 'transcript')
    session.utterance(0., 4., 'hello both again', translation='전체 번역',
                      words=[(.2, .6, ' hello'), (1.1, 1.3, ' both'), (2., 2.5, ' again')])
    session.save_speaker_assignments('test', align_transcript(session.rows('transcript'),
                                                              [(0., 4., 4, .9), (1., 1.5, 7, .9)]))
    session.set_meta('speaker_roles', {'화자 1': '면담자'})
    folder = session.folder
    session.close()
    try:
        window.open_session(folder)
        table = window.transcript_table
        assert table.item(0, 0).text().startswith('대화 #1')
        text = table.item(0, 1).text()
        for piece in ('면담자', 'hello both again', '[번역] 전체 번역', '00:01.00~00:01.50'):
            assert piece in text
    finally:
        window.close()
        qt.processEvents()


def test_analysis_reprocesses_only_untranscribed_audio(monkeypatch, tmp_path):
    qt, window = make_window(monkeypatch, tmp_path)
    window.session = Session(tmp_path / 'asr')
    window.audio_manifest = [['done.wav', 0., 2.], ['pending.wav', 2., 2.]]
    window.session.save_chunk_transcript('done.wav', [(0., 1., 'first', [])])
    window.ending = True
    window.asr = SimpleNamespace(model_name='base', language='en')
    submitted = []

    class Recovery:
        def __init__(self, session, model, language, device):
            assert device == 'cpu'
            self.status = self.utterance = self.finished = SimpleNamespace(connect=lambda _: None)

        def submit(self, path, start, duration):
            submitted.append((Path(path).name, start, duration))

        def finish(self):
            pass

        def start(self):
            pass

    monkeypatch.setattr(ui, 'Transcriber', Recovery)
    final = []
    monkeypatch.setattr(window, 'finish_session', lambda: final.append(True))
    try:
        window.capture_finished()
        assert submitted == [('pending.wav', 2., 2.)] and not final
        window.session.save_chunk_transcript('pending.wav', [(2., 3., 'second', [])])
        window.asr_finished()
        assert final and window.session.meta()['asr_failed_chunks'] == []
        assert [row['text'] for row in window.session.rows('transcript')] == ['first', 'second']
    finally:
        window.ending = False
        window.close()
        qt.processEvents()


def test_live_missing_line_grows_without_new_frames_and_stops_on_recovery(monkeypatch, tmp_path):
    qt, window = make_window(monkeypatch, tmp_path)
    elapsed = 11.
    window.clock = SimpleNamespace(elapsed=lambda: elapsed)
    window.running = True
    data = {'score':1., 'quality':1., 'features':{}, 'reason':'측정', 'contributions':{}}

    def latest_gap_end():
        return window.missing_line.getOriginalDataset()[0][-1]

    try:
        window.tick()
        assert latest_gap_end() == 11.
        window.measurement(11., {**data, 'score':None, 'quality':0., 'reason':'얼굴 미검출'})
        elapsed = 11.4
        window.tick()
        assert latest_gap_end() == 11.4
        elapsed = 16.
        window.tick()
        assert latest_gap_end() == 16.
        assert window.plot.viewRange()[0][1] >= 16.
        window.tick()  # While paused, the active analysis clock remains fixed.
        assert latest_gap_end() == 16.

        window.measurement(16.1, data)
        elapsed = 16.2
        window.tick()
        closed_gap = latest_gap_end()
        assert closed_gap == 16.1
        elapsed = 16.4
        window.tick()
        assert latest_gap_end() == closed_gap
    finally:
        window.running = False
        window.close()
        qt.processEvents()


def test_kill_capture_keeps_recording_and_allows_transcription_later(monkeypatch, tmp_path):
    qt, window = make_window(monkeypatch, tmp_path)
    window.session = Session(tmp_path / 'interrupted')
    window.clear_analysis_view()
    window.running = True
    window.audio = SimpleNamespace(stop=lambda: None)
    window.video = SimpleNamespace(stop=lambda: None)
    window.clock = SimpleNamespace(elapsed=lambda: 8., paused=False)
    window.video_capture_done = window.audio_capture_done = False
    calls = []
    monkeypatch.setattr(window, 'transcribe_saved_audio', lambda pending, *_: calls.append(list(pending)))
    try:
        window.tick()
        assert window.kill_button.isEnabled()
        window.kill_button.click()
        window.audio_chunk('kept.wav', 0., 8.)
        window.video_finished()
        window.audio_finished()
        assert window.session.meta()['status'] == 'interrupted'
        assert not calls and window.continue_asr_button.isEnabled()
        assert not window.continue_asr_button.isHidden()
        window.continue_asr_button.click()
        assert calls == [[('kept.wav', 0., 8.)]]
    finally:
        window.running = window.ending = False
        window.close()
        qt.processEvents()


def test_analysis_notice_precedes_manual_pdf(monkeypatch, tmp_path):
    qt, window = make_window(monkeypatch, tmp_path)
    window.session = Session(tmp_path/'session')
    window.ending = True
    try:
        window.finish_session()
        assert window.report_worker is None
        notices = window.findChildren(QMessageBox)
        assert len(notices) == 1
        assert notices[0].isVisible() and '분석이 완료되었습니다.' in notices[0].text()
        window.report_saved(str(tmp_path/'report.pdf'))
        assert len(window.findChildren(QMessageBox)) == 1
    finally:
        for notice in window.findChildren(QMessageBox):
            notice.close()
        window.close()
        qt.processEvents()


def test_sixth_tone_starts_capture_and_reset_allows_a_clean_restart(monkeypatch, tmp_path):
    qt, window = make_window(monkeypatch, tmp_path)
    region = dict(left=0, top=0, width=32, height=32)
    window.region = region
    window.with_audio.setChecked(False)
    (tmp_path/'face_landmarker.task').touch()
    monkeypatch.setattr(ui, 'MODEL_DIR', tmp_path)
    monkeypatch.setattr(ui, 'SESSION_DIR', tmp_path/'sessions')

    class Capture:
        name = 'Synthetic capture'
        fallback_reason = ''

        def grab(self):
            return np.zeros((32, 32, 3), dtype=np.uint8)

        def close(self):
            pass

    class Analyzer:
        status_info = {'face_landmarks': True}

        def analyze(self, frame):
            return {}, 1., []

        def close(self):
            pass

    monkeypatch.setattr(workers, 'open_capture', lambda *a, **kw: Capture())
    monkeypatch.setattr(workers, 'VisionAnalyzer', lambda **kw: Analyzer())
    tones, reports = [], []
    monkeypatch.setattr(window, 'play_countdown_tone', tones.append)
    monkeypatch.setattr(window, 'make_report', lambda: reports.append(window.session.folder))

    def wait_for(condition):
        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
            qt.processEvents()
            time.sleep(.005)
        assert condition()

    try:
        window.start_button.click()
        wait_for(window.countdown_timer.isActive)
        canceled_folder = window.session.folder
        window.advance_countdown()
        window.restart_button.click()
        wait_for(lambda: window.session is None)
        assert tones == [False] and not window.countdown_timer.isActive()
        with_session = Session(canceled_folder)
        try:
            assert with_session.meta()['status'] == 'reset'
            assert with_session.rows('samples') == []
        finally:
            with_session.close()

        tones.clear()
        window.start_button.click()
        wait_for(window.countdown_timer.isActive)
        for _ in range(5):
            window.advance_countdown()
        assert window.clock.paused and window.clock.elapsed() == 0 and not window.times
        window.advance_countdown()
        assert tones == [False]*5 + [True]
        assert not window.clock.paused
        wait_for(lambda: bool(window.times))
        window.restart_button.click()
        wait_for(lambda: window.session is None)
        assert not window.times and window.region == region
        assert window.stats['elapsed'].text() == '00:00:00'
        assert window.start_button.isEnabled() and not reports

        window.start_button.click()
        wait_for(window.countdown_timer.isActive)
        window.countdown_timer.setInterval(15)
        wait_for(lambda: not window.starting)
        window.stop_button.click()
        wait_for(lambda: not window.ending)
        assert not reports and window.session.meta()['status'] == 'completed'
    finally:
        if window.running:
            window.reset_analysis()
        wait_for(lambda: not window.ending)
        window.close()
        qt.processEvents()
