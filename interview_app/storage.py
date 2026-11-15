import csv
import math
import json
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import uuid

def now_iso():
    # Windows installations may not include tzdata; use a fixed KST fallback.
    try:
        zone = ZoneInfo('Asia/Seoul')
    except Exception:
        from datetime import timezone, timedelta
        zone = timezone(timedelta(hours=9))
    return datetime.now(zone).isoformat(timespec='seconds')

SPEAKER_ROLES = ('면담자', '피면담자', '기타')
_REFERENCE_UNCHANGED = object()

def automatic_speaker(label):
    return bool(re.fullmatch(r'화자 [1-9]\d*', label))


def is_speaker_role(label):
    if not isinstance(label, str):
        return False
    role = label.strip()
    return (bool(role) and role.isprintable() and role not in ('미지정', '구간별 화자 확인 필요', '동시 발언 추정')
            and not automatic_speaker(role))


class Session:
    def __init__(self, folder, create=False, metadata=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        for name in ('frames', 'audio'):
            (self.folder / name).mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.folder / 'session.sqlite3', check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS samples(id INTEGER PRIMARY KEY, t REAL, score REAL, quality REAL, data TEXT);
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, start REAL, end REAL, peak REAL, details TEXT, image TEXT, note TEXT DEFAULT '');
            CREATE TABLE IF NOT EXISTS transcript(id INTEGER PRIMARY KEY, start REAL, end REAL, speaker TEXT, text TEXT, translation TEXT DEFAULT '', original TEXT);
            CREATE TABLE IF NOT EXISTS log(id INTEGER PRIMARY KEY, t REAL, message TEXT);
            CREATE TABLE IF NOT EXISTS edits(id INTEGER PRIMARY KEY, at TEXT, row_id INTEGER, before_data TEXT, after_data TEXT);
            CREATE TABLE IF NOT EXISTS bookmarks(id INTEGER PRIMARY KEY, t REAL, label TEXT, note TEXT);
            CREATE TABLE IF NOT EXISTS voice(id INTEGER PRIMARY KEY, start REAL, end REAL, rms REAL, pitch REAL, pitch_variation REAL);
            CREATE TABLE IF NOT EXISTS speaker_review(row_id INTEGER PRIMARY KEY, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS transcript_words(row_id INTEGER PRIMARY KEY, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS transcribed_audio(name TEXT PRIMARY KEY);
        ''')
        self.db.commit()
        if create:
            for key, value in (metadata or {}).items():
                self.set_meta(key, value)
            self.set_meta('created_at', now_iso())
            self.set_meta('status', 'recording')

    @classmethod
    def new(cls, root, metadata):
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        return cls(Path(root) / f'{stamp}_{uuid.uuid4().hex[:6]}', True, metadata)

    def set_meta(self, key, value):
        with self.lock:
            self.db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', (key, json.dumps(value, ensure_ascii=False)))
            self.db.commit()

    def meta(self):
        with self.lock:
            return {k: json.loads(v) for k, v in self.db.execute('SELECT key,value FROM metadata')}

    def write(self, query, args=()):
        with self.lock:
            c = self.db.execute(query, args)
            self.db.commit()
            return c.lastrowid

    def rows(self, table):
        if table not in ('samples', 'events', 'transcript', 'log', 'bookmarks', 'edits', 'voice'):
            raise ValueError('Invalid table')
        with self.lock:
            c = self.db.execute(f'SELECT * FROM {table} ORDER BY id')
            names = [d[0] for d in c.description]
            result = [dict(zip(names, r)) for r in c]
        if table == 'samples':
            for row in result:
                row['data'] = json.loads(row['data'])
        if table == 'events':
            for row in result:
                row['details'] = json.loads(row['details'])
        return result

    def measurement_counts(self, start, end):
        with self.lock:
            return self.db.execute(
                'SELECT COUNT(*), COALESCE(SUM(quality >= .55), 0) FROM samples WHERE t BETWEEN ? AND ?',
                (start, end)).fetchone()

    def sample(self, t, score, quality, data):
        self.save_samples([(t, score, quality, data)])

    def save_samples(self, samples):
        rows = [(t, score, quality, json.dumps(data, ensure_ascii=False, allow_nan=False))
                for t, score, quality, data in samples]
        with self.lock, self.db:
            self.db.executemany('INSERT INTO samples(t,score,quality,data) VALUES (?,?,?,?)', rows)

    def log(self, t, message):
        self.write('INSERT INTO log(t,message) VALUES (?,?)', (t, message))

    def utterance(self, start, end, text, speaker='미지정', translation='', *, words=()):
        with self.lock, self.db:
            row_id = self.db.execute(
                'INSERT INTO transcript(start,end,speaker,text,translation,original) VALUES (?,?,?,?,?,?)',
                (start, end, speaker, text, translation, text)).lastrowid
            if words:
                self.db.execute('INSERT INTO transcript_words VALUES (?,?)',
                                (row_id, json.dumps(words, ensure_ascii=False)))
        return row_id

    def save_chunk_transcript(self, name, lines):
        with self.lock, self.db:
            self.db.execute('INSERT INTO transcribed_audio VALUES (?)', (name,))
            for start, end, text, words in lines:
                row_id = self.db.execute(
                    'INSERT INTO transcript(start,end,speaker,text,translation,original) VALUES (?,?,?,?,?,?)',
                    (start, end, '미지정', text, '', text)).lastrowid
                if words:
                    self.db.execute('INSERT INTO transcript_words VALUES (?,?)',
                                    (row_id, json.dumps(words, ensure_ascii=False)))
            self.db.execute('INSERT INTO log(t,message) VALUES (?,?)',
                            (lines[0][0] if lines else 0, f'전사 완료: {name}'))

    def transcribed_chunks(self):
        with self.lock:
            return {name for name, in self.db.execute('SELECT name FROM transcribed_audio')}

    def word_timings(self):
        with self.lock:
            return {row_id: json.loads(data) for row_id, data in self.db.execute(
                'SELECT row_id,data FROM transcript_words')}

    def speaker_groups(self):
        with self.lock:
            groups = {row['speaker'] for row in self.rows('transcript')}
            for entry in self.speaker_reviews().values():
                if not entry.get('manual'):
                    groups.update(label for _, _, label in entry.get('turns', ()))
            return sorted((label for label in groups if automatic_speaker(label)),
                          key=lambda label: int(label.split()[-1]))

    def report_blocker(self):
        meta = self.meta()
        if meta.get('audio_chunks') and not meta.get('speaker_model'):
            manual = self.speaker_reviews()
            if any(not manual.get(row['id'], {}).get('manual') for row in self.rows('transcript')):
                return '화자 분리를 실행하거나 전사의 화자를 수동으로 지정하세요.'
        return ''

    def set_manual_speaker(self, row_id, speaker, reference=None):
        from .speaker_reference import MIN_REFERENCE_SECONDS

        speaker = speaker.strip() if isinstance(speaker, str) else ''
        with self.lock:
            row = self.db.execute('SELECT start,end,text,translation FROM transcript WHERE id=?', (row_id,)).fetchone()
            if row is None:
                raise ValueError('전사 행을 선택하세요.')
            if speaker != '미지정' and not is_speaker_role(speaker):
                raise ValueError('화자 역할을 입력하세요. 화자 1과 같은 자동 그룹 번호는 역할로 사용할 수 없습니다.')
            start, end, text, translation = row
            if reference is not None:
                left, right = reference
                if (speaker == '미지정' or not math.isfinite(left) or not math.isfinite(right)
                        or not start - 1e-6 <= left < right <= end + 1e-6
                        or right - left + 1e-6 < MIN_REFERENCE_SECONDS):
                    raise ValueError(f'기준 음성은 이 대화 안에서 {MIN_REFERENCE_SECONDS:g}초 이상 지정하세요.')
                if any(other['id'] != row_id and other['role'] != speaker
                       and other['start'] < right and left < other['end'] for other in self.speaker_references()):
                    raise ValueError('다른 역할로 지정한 기준 음성과 시간이 겹칩니다.')
                manifest = self.meta().get('audio_chunks', [])
                intervals = sorted((a, a + duration) for name, a, duration in manifest
                                   if a < right and left < a + duration and (self.folder / 'audio' / name).is_file())
                covered = left
                for a, b in intervals:
                    if a > covered + .005:
                        break
                    covered = max(covered, b)
                if covered + .005 < right:
                    raise ValueError('선택한 기준 음성에 녹음이 저장되지 않은 구간이 있습니다.')
            self.edit_utterance(row_id, speaker, text, translation, confirm_speaker=True, reference=reference)

    def speaker_references(self):
        labels = {row['id']: row['speaker'] for row in self.rows('transcript')}
        return [{'id': row_id, 'role': labels[row_id], 'start': entry['reference'][0], 'end': entry['reference'][1]}
                for row_id, entry in self.speaker_reviews().items()
                if entry.get('manual') and entry.get('reference') and is_speaker_role(labels.get(row_id))]

    def edit_utterance(self, row_id, speaker, text, translation, *, confirm_speaker=False,
                       reference=_REFERENCE_UNCHANGED):
        with self.lock, self.db:
            before = self.db.execute('SELECT speaker,text,translation FROM transcript WHERE id=?', (row_id,)).fetchone()
            self.db.execute('UPDATE transcript SET speaker=?,text=?,translation=? WHERE id=?', (speaker, text, translation, row_id))
            self.db.execute('INSERT INTO edits(at,row_id,before_data,after_data) VALUES (?,?,?,?)',
                            (now_iso(), row_id, json.dumps(before, ensure_ascii=False), json.dumps([speaker, text, translation], ensure_ascii=False)))
            if confirm_speaker:
                review = self.speaker_reviews().get(row_id, {})
                review.update(manual=speaker != '미지정', assigned=speaker, reason='')
                review.pop('ai_correction', None)
                if reference is not _REFERENCE_UNCHANGED or before[0] != speaker:
                    review.pop('reference', None)
                if reference is not _REFERENCE_UNCHANGED and reference is not None:
                    review['reference'] = reference
                if speaker == '미지정':
                    review.update(candidate='', turns=[], reason='수동 지정 해제 · 재분리 필요')
                self.db.execute('INSERT OR REPLACE INTO speaker_review VALUES (?,?)',
                                (row_id, json.dumps(review, ensure_ascii=False)))

    def speaker_reviews(self):
        with self.lock:
            return {row_id: json.loads(data) for row_id, data in self.db.execute(
                'SELECT row_id,data FROM speaker_review')}

    def save_speaker_assignments(self, engine, results, *, speaker_count=0, detected_count=None, denoise=True, parameters=None, diagnostics=None):
        reviews = 0
        with self.lock, self.db:
            existing = self.speaker_reviews()
            for row in self.rows('transcript'):
                row_id = row['id']
                previous = existing.get(row_id, {})
                if previous.get('manual') or (row['speaker'] != '미지정' and row['speaker'] != previous.get('assigned')):
                    continue
                entry = results[str(row_id)]
                label = '미지정' if entry['reason'] else entry['candidate']
                reviews += bool(entry['reason'] or entry.get('overlaps'))
                self.db.execute('UPDATE transcript SET speaker=? WHERE id=?', (label, row_id))
                self.db.execute('INSERT OR REPLACE INTO speaker_review VALUES (?,?)',
                                (row_id, json.dumps(dict(entry, assigned=label), ensure_ascii=False)))
            self.db.executemany('INSERT OR REPLACE INTO metadata VALUES (?,?)', (
                ('speaker_model', json.dumps(engine)), ('speaker_count_requested', json.dumps(speaker_count)),
                ('speaker_count_detected', json.dumps(detected_count)), ('speaker_denoise', json.dumps(denoise)),
                ('speaker_parameters', json.dumps(parameters)), ('speaker_run_id', json.dumps(uuid.uuid4().hex)),
                ('speaker_diagnostics', json.dumps(diagnostics, ensure_ascii=False))))
            # A rerun can give the same group number to a different voice.
            self.db.execute("DELETE FROM metadata WHERE key IN ('speaker_roles','speaker_ai_correction')")
        return reviews

    def apply_speaker_corrections(self, run_id, original, corrections, requested_model, models):
        from .speaker_correction import eligible

        with self.lock, self.db:
            self.db.execute('BEGIN IMMEDIATE')
            meta = self.meta()
            if meta.get('speaker_run_id') != run_id:
                raise ValueError('화자 분리 결과가 변경되어 AI 교정을 적용할 수 없습니다.')
            current = {row['id']: row for row in self.rows('transcript')}
            reviews = self.speaker_reviews()
            timings = self.word_timings()
            selected = (meta.get('speaker_diagnostics') or {}).get('selected', {})
            roles = selected.get('known_roles') or selected.get('reference_roles', ())
            groups = set(selected['fixed_roles']) if selected.get('fixed_roles') else set(roles) | set(self.speaker_groups())
            changed = []
            for correction in corrections:
                row_id = correction['id']
                row = current.get(row_id)
                entry = reviews.get(row_id)
                speaker = correction['speaker']
                if (row is None or original[row_id] != row or speaker not in groups
                        or not eligible(row, entry, timings.get(row_id, ()))):
                    continue
                audit = {**correction, 'previous_speaker': row['speaker'], 'sherpa_reason': entry.get('reason', '')}
                entry.update(assigned=speaker, reason='', ai_correction=audit)
                self.db.execute('UPDATE transcript SET speaker=? WHERE id=?', (speaker, row_id))
                self.db.execute('UPDATE speaker_review SET data=? WHERE row_id=?',
                                (json.dumps(entry, ensure_ascii=False), row_id))
                changed.append(row_id)
            record = {'requested_model': requested_model, 'models': models,
                      'changed': len(changed), 'ids': changed, 'created_at': now_iso()}
            self.db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',
                            ('speaker_ai_correction', json.dumps(record, ensure_ascii=False)))
            return len(changed)

    def event(self, start, end, peak, details, image, note=''):
        return self.write('INSERT INTO events(start,end,peak,details,image,note) VALUES (?,?,?,?,?,?)',
                          (start, end, peak, json.dumps(details, ensure_ascii=False), str(image), note))

    def chronological_events(self):
        rows = sorted(self.rows('events'), key=lambda row: (row['start'], row['id']))
        return [dict(row, number=number) for number, row in enumerate(rows, 1)]

    def index_sharp_changes(self, samples=None):
        from .scoring import SPIKE_NOTE, find_sharp_changes

        samples = self.rows('samples') if samples is None else samples
        with self.lock, self.db:
            existing = {row[0] for row in self.db.execute("SELECT start FROM events WHERE note LIKE ?", (SPIKE_NOTE + '%',))}
            rows = [(start, end, peak, json.dumps(details, ensure_ascii=False), note)
                    for start, end, peak, details, note in find_sharp_changes(samples, self.meta().get('threshold', 2.5))
                    if start not in existing]
            self.db.executemany("INSERT INTO events(start,end,peak,details,image,note) VALUES (?,?,?,?,'',?)", rows)

    def export(self, checkpoint=None):
        for table in ('samples', 'events', 'transcript', 'log', 'bookmarks', 'voice'):
            if checkpoint:
                checkpoint()
            rows = self.rows(table)
            if not rows:
                continue
            with (self.folder / f'{table}.csv').open('w', encoding='utf-8-sig', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                for row in rows:
                    w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
        (self.folder / 'metadata.json').write_text(json.dumps(self.meta(), ensure_ascii=False, indent=2), encoding='utf-8')
        with self.lock:
            self.db.execute('PRAGMA wal_checkpoint(PASSIVE)')

    def close(self):
        with self.lock:
            self.db.close()
