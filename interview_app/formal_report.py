"""Generate a form-based report with source-linked review priorities."""
from collections import Counter
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import __version__
from .config import load_template, minute_timestamp, timestamp
from .report_files import remember_report_path, save_report_file
from .scoring import SPIKE_NOTE, describe_event, saved_tracking, unmeasured_intervals
from .storage import now_iso


TITLE = '수사면담 영상 AI 분석 결과서'


def time_range(start, end):
    return f'{timestamp(start)} - {timestamp(end)}'


def method_rows(meta, samples, transcript, transcribed, ai_record, speaker_reviews):
    missing = '미기록'
    models = meta.get('vision_models') or []
    methods = list(dict.fromkeys(row['data']['vision']['method'] for row in samples
                                 if row['data'].get('vision', {}).get('method')))
    vision = ' / '.join(models) if models else (
        f'검출 방식 {" / ".join(methods)} · 세부 모델 미기록' if methods else missing)
    capture = [meta.get('capture_backend') or missing]
    region = meta.get('region') or {}
    if region.get('width') and region.get('height'):
        capture.append(f'분석 영역 {region["width"]} × {region["height"]} px')
    for key, label, unit in (
        ('fps', '목표 분석 FPS', ''),
        ('baseline_seconds', '기준선 수집 설정', '초'),
        ('threshold', '변화 임계값', ''),
        ('app_version', '분석 앱 버전', ''),
    ):
        if meta.get(key) is not None:
            capture.append(f'{label} {meta[key]}{unit}')

    chunks = len(meta.get('audio_chunks') or [])
    audio_enabled = meta.get('audio_enabled', True if chunks else None)
    recording = {True: '사용', False: '사용 안 함', None: missing}[audio_enabled]
    if audio_enabled:
        recording += f' · WAV {chunks}개'
        source = {'process': '선택 앱 프로세스', 'endpoint': '재생 장치 전체'}.get(meta.get('audio_source'))
        if source:
            recording += f' · {source}'
        if meta.get('audio_endpoint'):
            recording += f' · {meta["audio_endpoint"]}'

    device_names = {'cpu': 'CPU', 'cuda': 'NVIDIA GPU', 'auto': '자동(GPU 우선)'}
    actual_device = meta.get('asr_actual_device')
    whisper = meta.get('whisper')
    failures = len(meta.get('asr_failed_chunks') or [])
    asr = []
    if transcribed or actual_device:
        model = meta.get('asr_model') or (f'Whisper {whisper}' if whisper else None)
        asr.append(f'{"사용" if transcribed or transcript else "모델 로드 기록"} · {model or missing}')
    elif transcript:
        asr.append(f'전사 있음 · 모델 {missing}')
    else:
        asr.append('완료된 전사 없음' if failures else '사용 기록 없음')
    if audio_enabled is not False:
        if whisper and not (transcribed or actual_device):
            asr.append(f'설정 모델 Whisper {whisper}')
        if 'language' in meta:
            language = meta['language']
            label = {'ko': '한국어', 'en': '영어', '': '자동 감지', None: '자동 감지'}.get(language, language)
            asr.append(f'전사 언어 {label}')
        device = meta.get('device')
        if device:
            asr.append(f'요청 장치 {device_names.get(device, device)}')
        if actual_device:
            asr.append(f'기록된 실행 장치 {device_names.get(actual_device, actual_device)}')
    if failures:
        asr.append(f'전사 실패 WAV {failures}개')

    speaker = []
    denoise = '사용 기록 없음'
    if engine := meta.get('speaker_model'):
        preprocessor, separator, model = engine.partition(' → ')
        speaker = ['사용 · ' + (model if separator else engine)]
        requested, detected = meta.get('speaker_count_requested'), meta.get('speaker_count_detected')
        if requested is not None:
            speaker.append(f'화자 수 {requested}명 지정' if requested else '화자 수 자동 추정')
        if detected is not None:
            speaker.append(f'검출 그룹 {detected}개')
        if params := meta.get('speaker_parameters'):
            if not requested:
                speaker.append(f'자동 분리 임계값 {params["threshold"]:g}')
            speaker.append(f'최소 발화 {params["min_duration_on"]:g}초 / 무음 연결 {params["min_duration_off"]:g}초')
        if meta.get('speaker_denoise') is False:
            denoise = '사용 안 함'
        elif separator:
            denoise = f'사용 · {preprocessor}'
        elif meta.get('speaker_denoise'):
            denoise = '사용 · 모델 미기록'
        else:
            denoise = missing

    manual_roles = Counter(row['speaker'] for row in transcript
                           if speaker_reviews.get(row['id'], {}).get('manual'))
    if manual_roles:
        speaker.append('수동 지정 · ' + ', '.join(f'{role} {count}행' for role, count in manual_roles.items()))

    diagnostics = meta.get('speaker_diagnostics') or {}
    if diagnostics.get('raw') and diagnostics.get('denoise_requested'):
        chosen = '잡음 제거 음성' if meta.get('speaker_denoise') else '원음'
        denoise += f' · 원음 비교 후 {chosen} 적용'
    if selected := diagnostics.get('selected'):
        if fixed_roles := selected.get('fixed_roles'):
            speaker.append('지정 역할 · ' + ', '.join(fixed_roles))
        counts = selected.get('aligned_rows', {})
        if counts:
            speaker.append('안정 배정 · ' + ', '.join(f'{label} {count}행' for label, count in counts.items()))
        if references := selected.get('references'):
            speaker.append('기준 음성 · ' + ', '.join(
                f'{item["role"]} 대화 #{item["id"]} ({minute_timestamp(item["start"])}~{minute_timestamp(item["end"])})'
                for item in references))

    def ai_model(run):
        actual, requested = run.get('model'), run.get('requested_model')
        if actual and requested and actual != requested:
            return f'{actual} (요청 {requested})'
        return actual or (f'요청 {requested} · 실행 모델 미기록' if requested else missing)

    translations = list(dict.fromkeys(ai_model(run) for run in meta.get('translation_runs') or []))
    translation = ('BAZE Gateway · ' + ' / '.join(translations) if translations else
                   f'번역 있음 · 모델 {missing}' if any(row['translation'] for row in transcript) else '사용 기록 없음')
    review = (f'{ai_record.get("provider") or "AI"} · {ai_model(ai_record)}'
              if ai_record else '사용 기록 없음')
    correction = '사용 기록 없음'
    if run := meta.get('speaker_ai_correction'):
        models = ', '.join(run.get('models') or [run['requested_model']])
        labels = meta.get('speaker_roles', {})
        applied = [f'대화 #{row["id"]} → {labels.get(row["speaker"], row["speaker"])}'
                   for row in transcript if (entry := speaker_reviews.get(row['id'], {})).get('ai_correction')
                   and not entry.get('manual')]
        correction = f'BAZE Gateway · {models} · 실행 시 교정 {run["changed"]}행'
        if applied:
            correction += '\n현재 반영 · ' + ', '.join(applied) + ' · 원음 확인 필요'
    return [
        ('영상 분석 모델', vision), ('캡처·측정 옵션', ' · '.join(capture)), ('원음 녹음', recording),
        ('음성 전사', ' · '.join(asr)), ('화자 분리', '\n'.join(speaker) or '사용 기록 없음'), ('화자 분리 전 잡음 제거', denoise),
        ('AI 화자 분리 교정', correction), ('한국어 번역', translation), ('AI 검토의견', review),
    ]


def review_priorities(events, transcript, roles, speaker_reviews):
    from .diarization import simultaneous_spans

    def reference(row, context):
        entry = speaker_reviews.get(row['id'], {})
        label = row['speaker']
        speaker = roles.get(label, label)
        if not entry.get('manual'):
            if entry.get('ai_correction'):
                speaker += ' · AI 교정, 원음 확인'
            elif entry.get('reason') or simultaneous_spans(entry, ()):
                speaker = '화자 확인 필요'
        quote = ' '.join(row['text'].split())
        if len(quote) > 170:
            quote = quote[:167].rsplit(' ', 1)[0] + '…' if ' ' in quote[:167] else quote[:167] + '…'
        return f'{context} · 대화 #{row["id"]} · {timestamp(row["start"])} · {speaker} · “{quote}”'

    sustained = sorted((row for row in events if not row['note'].startswith(SPIKE_NOTE)),
                       key=lambda row: row['peak'], reverse=True)[:3]
    sharp = sorted((row for row in events if row['note'].startswith(SPIKE_NOTE)),
                   key=lambda row: row['peak'], reverse=True)[:5]
    points = []
    for event in sorted(sustained + sharp, key=lambda row: row['number']):
        start, end = event['start'], event['end']
        duration = end - start
        bounds = f'{minute_timestamp(start)}~{minute_timestamp(end)}'
        title = f'행동 #{event["number"]} · {bounds}'
        scores = event['details']
        feature = max(scores, key=scores.get) if scores else '영상의 관측 특징'
        note = event['note'] if event['note'].startswith(SPIKE_NOTE) else ''
        observation = describe_event(scores, duration=duration, note=note)
        overlap = [(min(end, row['end']) - max(start, row['start']), row) for row in transcript
                   if row['start'] < end and start < row['end']]
        overlap.sort(key=lambda item: item[0], reverse=True)
        if overlap:
            excerpts = [reference(row, '같은 시간대 발화')
                        for row in sorted((row for _, row in overlap[:2]), key=lambda row: row['start'])]
        else:
            nearest = min(transcript, key=lambda row: max(row['start'] - end, start - row['end']), default=None)
            close = nearest and max(nearest['start'] - end, start - nearest['end']) <= 2
            excerpts = [reference(nearest, '인접 발화')] if close else []
        if note and '전환' in note:
            action = f'원본을 앞뒤로 재생해 {feature} 변화가 이어지는지 확인하고, 얼굴 가림이나 추적 전환과 겹치는지 대조하세요.'
        elif note:
            action = f'급등 전후 원본 프레임에서 {feature} 변화가 실제로 관찰되는지 확인하세요.'
        else:
            action = f'구간 전후의 원본 영상에서 {feature}가 어떻게 움직였는지 확인하세요.'
        labels = {row['speaker'] for _, row in overlap[:2]} - {'미지정', ''}
        if len(labels) > 1:
            action += ' 배정된 화자가 바뀌는 전후이므로 어느 발화와 영상 변화의 시점이 겹치는지 원음과 대조하세요.'
        elif overlap:
            action += ' 같은 시간대 발화의 어느 단어와 시점이 겹치는지 영상과 원음을 맞춰 확인하세요.'
        elif excerpts:
            action += ' 인접 발화와는 시점 차이가 있으므로 앞뒤 문장을 포함해 대조하세요.'
        points.append((title, observation, excerpts, action))
    if not points and transcript:
        selected = sorted(sorted(transcript, key=lambda row: (-len(row['text']), row['start']))[:3],
                          key=lambda row: row['start'])
        for row in selected:
            points.append((f'대화 #{row["id"]} · {timestamp(row["start"])}', '',
                           [reference(row, '전사 발췌')],
                           '원음과 앞뒤 문장을 대조해 이 진술의 주체와 대상을 확인하세요.'))
    return points


def generate_report(session, output=None, *, progress=None):
    from .gpt_report import draft_is_stale, draft_text
    from .report import Timeline, register_fonts

    register_fonts()
    template, meta = load_template(), session.meta()
    fields = meta.get('report_fields', {})
    samples = sorted(session.rows('samples'), key=lambda row: row['t'])
    events = session.chronological_events()
    event_numbers = {row['id']: row['number'] for row in events}
    transcript = session.rows('transcript')
    duration = max(meta.get('duration') or 0, samples[-1]['t'] if samples else 0,
                   max((row['end'] for row in transcript), default=0),
                   max((row['end'] for row in events), default=0))
    organization = fields.get('organization') or template.get('organization', '수사분석지원시스템')
    record = meta.get('ai_draft') or meta.get('gpt_draft')
    tracked = list(saved_tracking(samples))
    valid = sum(ok and row['score'] is not None for row, ok in zip(samples, tracked))
    speaker_reviews = session.speaker_reviews()
    methods = method_rows(meta, samples, transcript, session.transcribed_chunks(), record, speaker_reviews)
    priorities = review_priorities(events, transcript, meta.get('speaker_roles', {}), speaker_reviews)

    ink = colors.HexColor('#15263A')
    muted = colors.HexColor('#46576A')
    fill = colors.HexColor('#EDF2F7')
    border = colors.HexColor('#A8B3BE')
    styles = {
        'body': ParagraphStyle('body', fontName='Korean', fontSize=10, leading=15, wordWrap='CJK'),
        'label': ParagraphStyle('label', fontName='KoreanBold', fontSize=10, leading=15, textColor=ink),
        'heading': ParagraphStyle('heading', fontName='KoreanBold', fontSize=13, leading=20, textColor=ink,
                                  spaceBefore=9, spaceAfter=4, keepWithNext=True),
        'small': ParagraphStyle('small', fontName='Korean', fontSize=8.5, leading=13, textColor=muted, wordWrap='CJK'),
        'title': ParagraphStyle('title', fontName='KoreanBold', fontSize=22, leading=30, textColor=ink, alignment=TA_CENTER),
        'signature': ParagraphStyle('signature', fontName='Korean', fontSize=9, leading=15, alignment=TA_RIGHT, wordWrap='CJK'),
    }

    def p(value, style='body'):
        return Paragraph(escape(str(value or '')).replace('\n', '<br/>'), styles[style])

    rows = [[p(TITLE, 'title'), '', '', '']]
    spans = [('SPAN', (0, 0), (-1, 0)), ('BACKGROUND', (0, 0), (-1, 0), fill)]

    def field(label, value, *, style='body'):
        index = len(rows)
        rows.append([p(label, 'label'), value if isinstance(value, list) else p(value, style), '', ''])
        spans.append(('SPAN', (1, index), (-1, index)))

    case = fields.get('case_name') or '미입력'
    classification = fields.get('classification') or '내부검토'
    analyzed = (meta.get('created_at') or '미기록')[:19].replace('T', ' ')
    rows.extend([
        [p('사건명(죄명)', 'label'), p(case), p('담당관서', 'label'), p(fields.get('agency'))],
        [p('사건번호', 'label'), p(fields.get('case_number') or '미입력'), p('보안', 'label'), p(classification)],
        [p('분석일시', 'label'), p(analyzed), p('의뢰일시', 'label'), p(fields.get('requested_at'))],
    ])
    spans.append(('BACKGROUND', (2, 1), (2, 3), fill))
    field('분석종류', '면담 · 영상 관찰 및 음성 전사 검토')
    field('분석자료', f'{meta.get("source") or "출처 미기록"}\n캡처 {timestamp(duration)} · 영상 표본 {len(samples):,}개 · 전사 {len(transcript):,}문장')
    field('사건개요', fields.get('case_overview') or '미입력')
    field('의뢰사항', fields.get('request_details') or '자료수집')
    items = []
    stale = False

    def evidence_text(section, evidence):
        refs = [f'대화 #{number}' for number in evidence.get('transcript_ids', [])]
        refs += [f'행동 #{event_numbers.get(event_id, event_id)}' for event_id in evidence.get('event_ids', [])]
        items.extend([p(section, 'label'), p(evidence['text']), p(' · '.join(refs), 'small'), Spacer(1, 5)])

    if record:
        draft = record['draft']
        opinion = draft.get('profiler_opinion', {})
        span = record['input']['range']
        stale = draft_is_stale(session, record)
        provider = record.get('provider', 'GPT')
        intro = f'{provider} 면담 검토 초안 · 캡처 경과 {time_range(span["start"], span["end"])}'
        if stale:
            intro += ' · 원문 또는 관찰 기록 변경 · 갱신 필요'
            items.extend([p(intro, 'small'), Spacer(1, 5)])
        else:
            items.extend([p(intro, 'small'), Spacer(1, 5)])
            summary = opinion.get('summary') or next(iter(draft.get('observations', [])), {})
            if summary:
                evidence_text('종합 의견', summary)
            if significance := opinion.get('investigative_significance'):
                evidence_text('대조할 사항', significance)
            for recommendation in opinion.get('recommendations', [])[:3]:
                evidence_text('검토 권고', recommendation)
            if draft.get('limitations'):
                items.append(p('검토 한계 · ' + ' / '.join(draft['limitations']), 'small'))

    if priorities:
        items.extend([p('원본 우선 확인 지점', 'label'), Spacer(1, 4)])
    for title, observation, excerpts, action in priorities:
        point = [p(title, 'label')]
        if observation:
            point.append(p(observation, 'small'))
        point.extend(p(excerpt) for excerpt in excerpts)
        point.extend([p(action), Spacer(1, 7)])
        items.append(KeepTogether(point))
    if not priorities:
        items.append(p('확인할 발화나 행동 기록이 없습니다. 저장된 영상과 원음을 확인하세요.'))
    page_width = A4[0] - 84
    if valid:
        plot = [row if ok else dict(row, score=None) for row, ok in zip(samples, tracked)]
        starts, ends = unmeasured_intervals(np.array([row['t'] for row in plot]),
                                            np.array([row['score'] is None for row in plot], dtype=bool),
                                            1 / max(1, meta.get('fps', 8)), duration)
        gaps = [(start, min(end, duration)) for start, end in zip(starts, ends) if start < min(end, duration)]
        items.append(KeepTogether([p('변동 그래프', 'heading'),
                                   Timeline(plot, meta.get('threshold', 2.5), page_width - 112, height=143,
                                            duration=duration, gaps=gaps),
                                   p('파란색은 실제 점수, 붉은색은 미측정 구간, 주황 점선은 임계값입니다.', 'small')]))

    baseline = meta.get('baseline') or {}
    if baseline.get('end') is not None:
        baseline_note = f'기준선 기록 {time_range(baseline["start"], baseline["end"])} · {baseline.get("samples", 0)}표본'
    elif baseline.get('start') is not None:
        baseline_note = f'기준선 기록 {timestamp(baseline["start"])}부터 / 수집 미완료'
    else:
        baseline_note = '기준선 시각 미기록'
    note_items = [p('사용 모델 및 분석 옵션', 'label'), p(baseline_note, 'small'), Spacer(1, 5)]
    for label, value in methods:
        note_items.extend([p(label, 'label'), p(value), Spacer(1, 4)])
    signature = f'{now_iso()[:10]}\n{organization}\n검토 담당자 ____________________'
    label_width = 92
    widths = [label_width, page_width / 2 - label_width] * 2
    table_style = [
        ('GRID', (0, 0), (-1, -1), .55, border),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 7),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
    ]
    form = Table(rows, colWidths=widths, hAlign='LEFT', splitInRow=1)
    form.setStyle(TableStyle(table_style + [('BACKGROUND', (0, 1), (0, -1), fill)] + spans))
    notes = Table([[p('참고사항', 'label'), note_items]],
                  colWidths=[label_width, page_width - label_width], splitInRow=1, hAlign='LEFT')
    notes.setStyle(TableStyle(table_style + [('BACKGROUND', (0, 0), (0, 0), fill)]))

    story = [p('경찰청 「범죄분석 결과서」 별지 제8호서식 참고 · AI 분석 보조자료', 'small')]
    if meta.get('demo'):
        story.append(p('합성 데모 · 실제 면담 자료 없음', 'small'))
    story.extend([Spacer(1, 8), form, p('분석결과 (요약)', 'heading'), *items, Spacer(1, 9),
                  notes, Spacer(1, 8), p(signature, 'signature')])
    if record:
        story.append(p('AI 검토의견 전체', 'heading'))
        if stale:
            story.append(p('저장 당시의 의견 · 원문 또는 관찰 기록 변경 · 갱신 필요', 'small'))
        for line in draft_text(record, event_numbers=event_numbers).splitlines():
            if not line:
                story.append(Spacer(1, 5))
            elif line.startswith('  근거:'):
                story.append(p(line.strip(), 'small'))
            else:
                story.append(p(line))


    if progress:
        progress('PDF 페이지 배치', 1)
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36,
                            bottomMargin=36, title=TITLE, author=organization)

    def footer(canvas, document):
        canvas.setStrokeColor(border)
        canvas.line(42, 28, A4[0] - 42, 28)
        canvas.setFont('Korean', 7.5)
        canvas.setFillColor(muted)
        canvas.drawString(42, 16, f'{classification[:24]}  |  AI 분석 보조자료  |  v{__version__}')
        canvas.drawRightString(A4[0] - 42, 16, str(document.page))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    if progress:
        progress('PDF 파일 저장', 2)
    saved = save_report_file(Path(output or session.folder / 'report.pdf'), buffer.getvalue())
    remember_report_path(session, saved)
    return saved
