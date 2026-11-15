"""Real Windows viewer locks must not lose a newly generated report."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes import wintypes
import errno
import os
from pathlib import Path
import pytest
import pymupdf
from interview_app.demo import create_demo
from interview_app.storage import Session
from interview_app.report import generate_report
from interview_app import report_files


@contextmanager
def viewer_lock(path):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    # Read permission, sharing reads only: a typical PDF viewer's replacement lock.
    handle = kernel.CreateFileW(str(path.resolve()), 0x80000000, 1, None, 3, 0x80, None)
    assert handle != wintypes.HANDLE(-1).value, ctypes.get_last_error()
    try:
        yield
    finally:
        kernel.CloseHandle(handle)


@pytest.mark.skipif(os.name != 'nt', reason='Windows file-sharing lock')
def test_locked_pdf_saves_new_report_and_reopens_the_latest(tmp_path):
    session = Session(create_demo(tmp_path/'session'))
    old = generate_report(session)
    original = old.read_bytes()
    with viewer_lock(old):
        first = generate_report(session)
        second = generate_report(session)
        assert first != second and first != old
        assert old.read_bytes() == original
        for path in (first, second):
            with pymupdf.open(path) as document:
                assert len(document) >= 1
                assert '수사면담 영상 AI 분석 결과서' in document[0].get_text()
        assert report_files.latest_report_path(session) == second
        session.export()
    folder = session.folder
    session.close()
    reopened = Session(folder)
    assert report_files.latest_report_path(reopened) == second
    assert not list(folder.glob('*.pdf.part'))
    reopened.close()


def test_full_disk_preserves_completed_pdf_and_existing_report(monkeypatch,tmp_path):
    output = tmp_path/'report.pdf'
    output.write_bytes(b'old report')
    def full_disk(*args):
        raise OSError(errno.ENOSPC, 'raw OS message')
    monkeypatch.setattr(report_files.os, 'rename' if os.name == 'nt' else 'link', full_disk)
    with pytest.raises(report_files.ReportSaveError) as error:
        report_files.save_report_file(output, b'new complete report')
    assert '저장 공간이 부족' in str(error.value)
    assert '보존' in str(error.value) and 'raw OS message' not in str(error.value)
    assert output.read_bytes() == b'old report'
    pending = list(tmp_path.glob('*.pdf.part'))
    assert len(pending) == 1 and pending[0].read_bytes() == b'new complete report'


def test_concurrent_same_name_saves_keep_the_original_and_all_versions(tmp_path):
    output = tmp_path / report_files.report_filename('면담 결과.PDF')
    output.write_bytes(b'original')
    payloads = [f'version {index}'.encode() for index in range(3)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        paths = list(pool.map(lambda payload: report_files.save_report_file(output, payload), payloads))
    assert {path.name for path in paths} == {f'면담 결과 ({number}).pdf' for number in range(2, 5)}
    assert [path.read_bytes() for path in paths] == payloads
    assert output.read_bytes() == b'original'
    assert not list(tmp_path.glob('*.pdf.part'))


def test_unwritable_folder_has_actionable_error_without_raw_exception(monkeypatch,tmp_path):
    def denied(*args, **kwargs):
        raise PermissionError(errno.EACCES, 'raw denied')
    monkeypatch.setattr(report_files.tempfile, 'mkstemp', denied)
    with pytest.raises(report_files.ReportSaveError) as error:
        report_files.save_report_file(tmp_path/'report.pdf', b'payload')
    assert '쓰기 권한' in str(error.value) and 'raw denied' not in str(error.value)


def test_external_export_does_not_change_session_pdf_selection(tmp_path):
    session = Session(tmp_path/'session')
    saved = report_files.save_report_file(session.folder/'report.pdf', b'local')
    report_files.remember_report_path(session, saved)
    external = report_files.save_report_file(tmp_path/'external'/'export.pdf', b'export')
    report_files.remember_report_path(session, external)
    assert report_files.latest_report_path(session) == saved
    session.close()


@pytest.mark.parametrize('name',['../outside.pdf',r'..\outside.pdf',r'C:\outside.pdf'])
def test_stored_pdf_selection_cannot_escape_the_session(tmp_path,name):
    session = Session(tmp_path/'session')
    (tmp_path/'outside.pdf').write_bytes(b'outside')
    session.set_meta('report_file',name)
    assert report_files.latest_report_path(session) is None
    session.close()
