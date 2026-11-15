from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape
import os
import numpy as np
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, Flowable
from .config import load_template, timestamp, ROOT
from .scoring import TRACKING_GAP_SECONDS, gap_lines
from .storage import now_iso

class Timeline(Flowable):
    def __init__(self, samples, threshold, width=510, height=175, *, duration=0, gaps=()):
        super().__init__(); self.samples, self.threshold = samples, threshold
        self.width, self.height = width, height
        self.duration, self.gaps = duration, gaps
    def draw(self):
        c = self.canv
        left, bottom, w, h = 35, 27, self.width-48, self.height-43
        valid = [s for s in self.samples if s['score'] is not None]
        xmax = max([self.duration] + [s['t'] for s in self.samples]) or 1
        ymax = max([s['score'] for s in valid] + [self.threshold, 3]) * 1.12
        c.setFont('Korean', 8)
        for tick in range(5):
            y = bottom+h*tick/4
            c.setStrokeColor(colors.HexColor('#E4E9F0')); c.line(left, y, left+w, y)
            c.setFillColor(colors.HexColor('#596579')); c.drawRightString(left-6, y-3, f'{ymax*tick/4:.1f}')
            x = left+w*tick/4
            c.drawCentredString(x, 10, timestamp(xmax*tick/4))
        c.setStrokeColor(colors.HexColor('#D97706')); c.setDash(4, 3)
        y = bottom+h*self.threshold/ymax; c.line(left, y, left+w, y); c.setDash()
        c.setStrokeColor(colors.HexColor('#C43448'))
        c.setLineWidth(1.6)
        for a, ya, b, yb, _ in gap_lines(
                [s['t'] for s in valid], [s['score'] for s in valid], self.gaps, ymax / 2):
            c.line(left + w*a/xmax, bottom + h*ya/ymax, left + w*b/xmax, bottom + h*yb/ymax)
        c.setStrokeColor(colors.HexColor('#2563EB')); c.setLineWidth(1.4)
        c.setFillColor(colors.HexColor('#2563EB'))
        previous = None
        # Missing values break the graph; do not draw a fabricated low score.
        for sample in self.samples:
            if sample['score'] is None:
                previous = None; continue
            point = (left+w*sample['t']/xmax, bottom+h*sample['score']/ymax)
            if previous and 0 < sample['t']-previous[2] <= TRACKING_GAP_SECONDS:
                c.line(previous[0], previous[1], *point)
            else:
                c.circle(*point, .9, stroke=0, fill=1)
            previous = (*point, sample['t'])

def register_fonts():
    if 'Korean' in pdfmetrics.getRegisteredFontNames():
        return
    candidates = [Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts' / 'malgun.ttf',
                  ROOT / 'assets' / 'NotoSansKR-Regular.ttf']
    path = next((p for p in candidates if p.exists()), None)
    if not path:
        raise FileNotFoundError('PDF 한글 글꼴을 찾을 수 없습니다. Windows 맑은 고딕 또는 assets/NotoSansKR-Regular.ttf가 필요합니다.')
    pdfmetrics.registerFont(TTFont('Korean', str(path)))
    bold = path.with_name('malgunbd.ttf')
    pdfmetrics.registerFont(TTFont('KoreanBold', str(bold if bold.exists() else path)))
    pdfmetrics.registerFontFamily('Korean', normal='Korean', bold='KoreanBold', italic='Korean', boldItalic='KoreanBold')

def generate_legacy_report(session, output=None):
    register_fonts()
    template, meta = load_template(), session.meta()
    primary = colors.HexColor(template['primary_color'])
    width = A4[0]-84
    styles = {
        'title': ParagraphStyle('title', fontName='KoreanBold', fontSize=23, leading=32, textColor=primary, spaceAfter=12),
        'heading': ParagraphStyle('heading', fontName='KoreanBold', fontSize=14, leading=22, textColor=primary, spaceAfter=10, spaceBefore=12),
        'body': ParagraphStyle('body', fontName='Korean', fontSize=9, leading=15, wordWrap='CJK', spaceAfter=5),
        'small': ParagraphStyle('small', fontName='Korean', fontSize=8, leading=12, wordWrap='CJK'),
        'header': ParagraphStyle('header', fontName='KoreanBold', fontSize=8, leading=12, wordWrap='CJK', textColor=colors.white),
    }
    def p(value, style='body'):
        return Paragraph(escape(str(value or '')).replace('\n', '<br/>'), styles[style])
    def table(headers, rows, widths):
        data = [[p(v, 'header') for v in headers]] + [[p(v, 'small') for v in r] for r in rows]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign='LEFT', splitInRow=1)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), primary), ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F4F6FA')]),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8), ('LEFTPADDING', (0, 0), (-1, -1), 9),
            ('LINEBELOW', (0, 0), (-1, 0), .5, primary), ('LINEBELOW', (0, 1), (-1, -1), .3, colors.HexColor('#DEE4ED')),
        ]))
        return t

    samples, events, transcript = session.rows('samples'), session.rows('events'), session.rows('transcript')
    bookmarks, logs = session.rows('bookmarks'), session.rows('log')
    scored = [s['score'] for s in samples if s['score'] is not None]
    valid = sum(s['quality'] >= .55 for s in samples)
    duration = meta.get('duration', max([s['t'] for s in samples] or [0]))
    status_map = {'completed': '완료', 'recording': '수집 중', 'interrupted': '중단 / 저장된 결과', 'demo': '합성 데모 데이터'}
    baseline = meta.get('baseline', {})
    source_offset = meta.get('source_offset')
    story = [p(template['organization'], 'small'), Spacer(1, 18), p(template['title'], 'title'), p(template['subtitle']), Spacer(1, 12)]
    if meta.get('demo'):
        story.append(p('검증용 합성 데모입니다. 실제 면담 영상의 분석 결과가 아닙니다.'))
    summary = [
        ['세션', meta.get('name', session.folder.name)], ['분석 상태', status_map.get(meta.get('status'), meta.get('status'))],
        ['영상 출처', meta.get('source', '')], ['분석 시작', meta.get('created_at', '')],
        ['분석 길이 / 주요 구간', f'{timestamp(duration)} / {len(events)}개'],
        ['유효 영상 측정', f'{valid}/{len(samples)}개 ({100*valid/max(len(samples),1):.1f}%)'],
        ['변화 점수 평균 / 최대', f'{np.mean(scored):.2f} / {max(scored):.2f}' if scored else '기준선 또는 유효 측정 부족'],
        ['전사 문장 / 수정 기록', f'{len(transcript)}개 / {len(session.rows("edits"))}건'],
        ['기준선 구간', f'{timestamp(baseline.get("start"))} - {timestamp(baseline.get("end"))} / {baseline.get("samples", 0)}표본'],
        ['시간 기준', '캡처 활성 경과시간. 원본 재생시간은 수동 입력한 매핑에 따릅니다.' if source_offset is not None else '캡처 활성 경과시간. 원본 재생시간 매핑 없음.'],
    ]
    story += [table(['항목', '내용'], summary, [120, width-120]), Spacer(1, 15), p(template['summary_note'])]
    story.append(p('주요 변화 요약', 'heading'))
    if events:
        for event in sorted(events, key=lambda e: e['peak'], reverse=True)[:3]:
            traits = ', '.join(event['details'].keys()) or '유효 특징 조합'
            story.append(p(f'{timestamp(event["start"])} - {timestamp(event["end"])}: {traits}의 기준선 대비 변화. 최고 점수 {event["peak"]:.2f}.'))
    else:
        story.append(p('설정된 임계값과 지속시간을 충족하는 변화 구간이 없습니다. 기준선·측정 품질·수집 길이를 함께 확인하세요.'))
    note = meta.get('review_note', '')
    if note: story += [p('검토 메모', 'heading'), p(note)]

    story += [PageBreak(), p('전체 시간축과 주요 구간', 'heading'), Timeline(samples, meta.get('threshold', 2.5), width), Spacer(1, 12)]
    story.append(p('실선: 3초 평균 변화 점수 / 점선: 설정 임계값 / 그래프 공백: 기준선 수집 또는 측정 불가'))
    if events:
        story.append(table(['캡처 시간', '최고 점수', '주요 측정 특징', '메모'], [
            [f'{timestamp(e["start"])} - {timestamp(e["end"])}', f'{e["peak"]:.2f}', '\n'.join(e['details']), e['note']]
            for e in events], [105, 55, 190, width-350]))
    if bookmarks:
        story += [p('질문·검토 북마크', 'heading'), table(['시간', '유형', '내용'],
                  [[timestamp(b['t']), b['label'], b['note']] for b in bookmarks], [70, 100, width-170])]

    for i, event in enumerate(events[:template.get('max_event_details', 30)], 1):
        story += [PageBreak(), p(f'주요 구간 {i:02} · {timestamp(event["start"])} - {timestamp(event["end"])}', 'heading')]
        image = session.folder / event['image']
        if image.exists():
            from PIL import Image as PILImage
            with PILImage.open(image) as im:
                iw, ih = im.size
            scale = min(width/iw, 250/ih)
            story += [Image(str(image), width=iw*scale, height=ih*scale, hAlign='LEFT'), Spacer(1, 10)]
            story.append(p('구간 종료 부근 캡처 화면', 'small'))
        story.append(p(f'최고 변화 점수 {event["peak"]:.2f} / 임계값 {meta.get("threshold", 2.5):.2f}'))
        story.append(table(['특징', '기준선 대비 표준화 변화량'], [[k, f'{v:.2f}'] for k, v in event['details'].items()], [280, width-280]))
        related = [r for r in transcript if r['end'] >= event['start']-5 and r['start'] <= event['end']+5]
        story.append(p('관련 대화 · 전후 5초 포함', 'heading'))
        for row in related:
            story.append(p(f'[{timestamp(row["start"])}] {row["speaker"]}: {row["text"]}'))
            if row['translation']: story.append(p('번역: '+row['translation'], 'small'))
        if not related: story.append(p('연결할 전사 기록이 없습니다. 저장된 원음을 확인하세요.'))
        if event['note']: story += [p('검토 메모', 'heading'), p(event['note'])]

    if template.get('include_transcript', True):
        story += [PageBreak(), p('화자별 대화 기록', 'heading'), p('자동 전사와 사용자 수정 내용을 포함합니다. 원문 음성과 대조할 수 있도록 시간과 화자를 함께 기록했습니다.')]
        if transcript:
            story.append(table(['캡처 시간', '화자', '원문 / 번역'], [
                [f'{timestamp(r["start"])} - {timestamp(r["end"])}', r['speaker'], r['text']+('\n[번역] '+r['translation'] if r['translation'] else '')]
                for r in transcript], [100, 70, width-170]))
        else: story.append(p('전사 기록 없음'))

    voice = session.rows('voice')
    if voice:
        story += [PageBreak(), p('발화별 음성 특징', 'heading'), p('PC 재생음에서 발화 구간별 음량과 음높이를 추정했습니다. 음높이 변동은 해당 구간 추정값의 표준편차이며, 화자 변경과 잡음의 영향도 포함할 수 있습니다.')]
        story.append(table(['캡처 시간', '음량 RMS', '음높이 Hz', '음높이 변동 Hz'],
                     [[timestamp(r['start']),f'{r["rms"]:.4f}', f'{r["pitch"]:.1f}' if r['pitch'] is not None else '측정 불가',f'{r["pitch_variation"]:.1f}' if r['pitch_variation'] is not None else '측정 불가'] for r in voice], [width/4]*4))

    record=meta.get('ai_draft') or meta.get('gpt_draft')
    if record and template.get('include_gpt_draft',True):
        from .gpt_report import source_labels,build_input,fingerprint
        story += [PageBreak(),p(record.get('provider','GPT')+' 면담 검토 초안','heading'),p('자동 생성된 검토 전 초안입니다. 제시된 원문 근거와 대조하여 검토하세요.')]
        data=record['input'];draft=record['draft'];span=data['range']
        try:stale=fingerprint(build_input(session,span['start'],span['end']))!=record['fingerprint']
        except ValueError:stale=True
        if stale:story.append(p('초안 작성 이후 원문 또는 관찰 기록이 변경되었습니다. 이전 입력에 근거한 초안이며 갱신이 필요합니다.'))
        story.append(p(f'모델: {record["model"]} / 구간: {timestamp(span["start"])} - {timestamp(span["end"])} / 생성: {record.get("created_at","")}','small'))
        for title,key in [('관찰 기록 요약','observations'),('추가 확인 질문','followup_questions')]:
            story.append(p(title,'heading'))
            for item in draft[key]:
                story.append(p(item.get('text',item.get('question',''))))
                story.extend(p('원문 근거: '+label,'small') for label in source_labels(item,data))
        story.append(p('한계','heading'));story.extend(p(value) for value in draft['limitations'])
        usage=record.get('usage',{})
        story.append(p(f'입력 지문 SHA256: {record["fingerprint"]} / 입력 토큰 {usage.get("input_tokens","미기록")} / 출력 토큰 {usage.get("output_tokens","미기록")}', 'small'))

    story += [PageBreak(), p('분석 조건과 측정 기록', 'heading')]
    conditions = [['분석 방식', baseline.get('method', '개인 기준선 수집 미완료')],
                  ['영상 분석', 'MediaPipe 얼굴·자세·손 특징 / 머리 방향은 기하학적 상대 지표'],
                  ['음성 모델', f'faster-whisper {meta.get("whisper", "base")} / {meta.get("language", "en")} / {meta.get("device", "cpu")} 요청'],
                  ['실제 전사 장치', meta.get('asr_actual_device', '미기록')],
                  ['목표 분석 빈도', f'{meta.get("fps", 8)}회/초'], ['캡처 영역', str(meta.get('region', ''))],
                  ['앱 버전', meta.get('app_version', '1.0.0')], ['생성 시각', now_iso()]]
    story.append(table(['항목', '설정'], conditions, [125, width-125]))
    mapping = meta.get('time_mapping', [])
    if mapping:
        story += [p('원본 재생시간 매핑', 'heading'), table(['캡처 기준 시점', '원본 영상 시점'],
                  [[timestamp(m['session']), timestamp(m['source'])] for m in mapping], [width/2, width/2])]
    if logs:
        story += [p('처리 기록 · 마지막 40건', 'heading'), table(['캡처 시간', '기록'],
                  [[timestamp(r['t']), r['message'][:1500]] for r in logs[-40:]], [75, width-75])]
    story.append(p('관찰값은 해당 영상과 기준 구간에 의존합니다. 화면 가림, 해상도, 발화, 자세 변화 및 편집 구간을 함께 검토하세요.'))

    output = Path(output or session.folder / 'report.pdf')
    output.parent.mkdir(parents=True, exist_ok=True)
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=42, leftMargin=42, topMargin=44, bottomMargin=49,
                            title=template['title'], author=template['organization'])
    def footer(canvas, document):
        canvas.setStrokeColor(colors.HexColor('#DDE3EC')); canvas.line(42, 37, A4[0]-42, 37)
        canvas.setFont('Korean', 8); canvas.setFillColor(colors.HexColor('#64748B'))
        canvas.drawString(42, 23, template['footer'])
        canvas.drawRightString(A4[0]-42, 23, f'{document.page}')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    temp = output.with_suffix('.pdf.part')
    temp.write_bytes(buffer.getvalue()); os.replace(temp, output)
    return output

from .formal_report import generate_report
