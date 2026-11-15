"""Save PDF versions without replacing existing files."""
import errno
import os
from pathlib import Path, PureWindowsPath
import re
import tempfile


class ReportSaveError(OSError):
    """A save failure with a message suitable for the desktop UI."""


def _save_error(error, output, completed=None):
    if error.errno == errno.ENOSPC or getattr(error, 'winerror', None) == 112:
        message = '저장 공간이 부족합니다. 디스크 공간을 확보한 뒤 보고서를 다시 저장하세요.'
    elif isinstance(error, PermissionError):
        message = '보고서 폴더에 저장할 수 없습니다. 폴더의 쓰기 권한과 파일 사용 상태를 확인하세요.'
    else:
        message = '보고서를 저장하지 못했습니다. 저장 장치와 폴더 상태를 확인하세요.'
    message += f'\n저장 위치: {output.parent}'
    if completed and completed.is_file():
        message += f'\n완성된 PDF 임시 파일은 보존했습니다: {completed}'
    return ReportSaveError(message)


def report_filename(value):
    name = value.strip()
    if name.lower().endswith('.pdf'):
        name = name[:-4]
    if (not name or len(name) > 140 or name.endswith(('.', ' '))
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            or PureWindowsPath(name).is_reserved()):
        raise ValueError('파일 이름을 1~140자로 입력하세요. Windows에서 사용할 수 없는 이름과 문자는 제외하세요.')
    return name + '.pdf'


def save_report_file(output, payload):
    """Publish a complete PDF under the first available version of the requested name."""
    output = Path(output)
    temporary = None
    complete = False
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix='.report_', suffix='.pdf.part', dir=output.parent)
        temporary = Path(name)
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        complete = True
        candidate, sequence = output, 1
        while True:
            try:
                if os.name == 'nt':
                    os.rename(temporary, candidate)  # Windows rename is exclusive.
                else:
                    os.link(temporary, candidate)
                    temporary.unlink()
                return candidate
            except FileExistsError:
                pass
            except PermissionError:
                if not candidate.exists():
                    raise
            sequence += 1
            candidate = output.with_name(f'{output.stem} ({sequence}){output.suffix}')
    except OSError as error:
        raise _save_error(error, output, temporary if complete else None) from error
    finally:
        if temporary and not complete:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def remember_report_path(session, path):
    path = Path(path)
    if path.parent.resolve() == session.folder.resolve():
        session.set_meta('report_file', path.name)


def saved_reports(folder):
    return sorted((path for path in Path(folder).iterdir() if path.suffix.lower() == '.pdf' and path.is_file()),
                  key=lambda path: path.name.casefold())


def latest_report_path(session):
    """Use the last saved PDF, including after restarting the application."""
    name = session.meta().get('report_file')
    if isinstance(name, str) and '/' not in name and '\\' not in name:
        if name.lower().endswith('.pdf') and (session.folder / name).is_file():
            return session.folder / name
    default = session.folder / 'report.pdf'
    return default if default.is_file() else None
