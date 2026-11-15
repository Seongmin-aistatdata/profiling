"""Local speaker diarization and alignment to the saved transcript."""
from collections import defaultdict
from pathlib import Path
import tarfile
import tempfile
import urllib.request

from .config import MODEL_DIR, minute_timestamp
from .speaker_reference import OVERLAP as REFERENCE_OVERLAP
from .speaker_reference import label_turns, reference_models
from .storage import automatic_speaker, is_speaker_role

ATTENUATION_LIMIT_DB = 12.
ENGINE = f'DPDFNet Baseline ({ATTENUATION_LIMIT_DB:g} dB) → sherpa-onnx 2.0.1 / pyannote segmentation-3.0 + 3D-Speaker ERes2Net Base'
MIN_COVERAGE = .8
MIN_CONFIDENCE = .25
MIN_OVERLAP = .2
MAX_SPEAKERS = 99
OVERLAP_NOTICE = '동시 발언 추정 · 원음을 사람이 직접 확인해야 합니다.'
RELEASE = 'https://github.com/k2-fsa/sherpa-onnx/releases/download'
SEGMENTATION = 'sherpa-onnx-pyannote-segmentation-3-0'
EMBEDDING = '3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx'
DENOISER = 'dpdfnet_baseline.onnx'
MODEL_FOLDER = MODEL_DIR / 'diarization'


def prepare_models(folder=MODEL_FOLDER):
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        staging = Path(staging)
        if not (folder / 'segmentation.onnx').is_file():
            bundle = staging / 'segmentation.tar.bz2'
            urllib.request.urlretrieve(f'{RELEASE}/speaker-segmentation-models/{SEGMENTATION}.tar.bz2', bundle)
            with tarfile.open(bundle) as archive:
                for member, name in [('model.onnx', 'segmentation.onnx'), ('LICENSE', 'segmentation-LICENSE.txt')]:
                    with archive.extractfile(f'{SEGMENTATION}/{member}') as source:
                        (staging / name).write_bytes(source.read())
                (staging / 'segmentation-LICENSE.txt').replace(folder / 'segmentation-LICENSE.txt')
                (staging / 'segmentation.onnx').replace(folder / 'segmentation.onnx')
        if not (folder / EMBEDDING).is_file():
            partial = staging / EMBEDDING
            urllib.request.urlretrieve(f'{RELEASE}/speaker-recongition-models/{EMBEDDING}', partial)
            partial.replace(folder / EMBEDDING)
        if not (folder / DENOISER).is_file():
            partial = staging / DENOISER
            urllib.request.urlretrieve(f'{RELEASE}/speech-enhancement-models/{DENOISER}', partial)
            partial.replace(folder / DENOISER)


def append_span(spans, left, right, *label):
    if spans and spans[-1][1] == left and spans[-1][2:] == list(label):
        spans[-1][1] = right
    else:
        spans.append([left, right, *label])


def classify_line(start, end, segments):
    spans = [(max(start, a), min(end, b), speaker, confidence)
             for a, b, speaker, confidence in segments if max(start, a) < min(end, b)]
    boundaries = sorted({start, end, *(point for a, b, _, _ in spans for point in (a, b))})
    seconds, confidence_seconds, confidence_sum = defaultdict(float), defaultdict(float), defaultdict(float)
    overlaps, unclassified, turns, uncertain = [], [], [], []
    for left, right in zip(boundaries, boundaries[1:]):
        active = defaultdict(list)
        for a, b, speaker, confidence in spans:
            if a <= left and b >= right:
                active[speaker].append(confidence)
        length = right - left
        if REFERENCE_OVERLAP in active or len(active) > 1:
            append_span(overlaps, left, right)
        elif not active:
            append_span(unclassified, left, right)
        elif None in active:
            append_span(uncertain, left, right)
        else:
            speaker, scores = next(iter(active.items()))
            seconds[speaker] += length
            valid = [score for score in scores if -1 <= score <= 1]
            if valid:
                confidence_seconds[speaker] += length
                average = sum(valid) / len(valid)
                confidence_sum[speaker] += length * average
                if average >= MIN_CONFIDENCE:
                    append_span(turns, left, right, speaker)

    overlaps = [span for span in overlaps if span[1] - span[0] + 1e-9 >= MIN_OVERLAP]
    unclassified = [span for span in unclassified if span[1] - span[0] + 1e-9 >= MIN_OVERLAP]
    entry = dict(overlaps=overlaps, unclassified=unclassified, turns=turns)
    if uncertain:
        entry['reference_uncertain'] = uncertain
    if not seconds:
        reason = ('겹쳐 말함' if overlaps else '지정 역할 판별 불확실' if uncertain else '일치하는 발화 구간 없음')
        return dict(entry, candidate='', reason=reason)
    speaker = max(seconds, key=seconds.get)
    duration = end - start - sum(b - a for a, b in overlaps)
    coverage = seconds[speaker] / duration if duration > 0 else 0.
    measured = confidence_seconds[speaker]
    confidence = confidence_sum[speaker] / measured if measured else None
    if coverage < MIN_COVERAGE:
        reason = '화자 전환' if len(seconds) > 1 else '지정 역할 판별 불확실' if uncertain else '발화 시간 일치 부족'
    elif measured < MIN_COVERAGE * seconds[speaker]:
        reason = '신뢰도 산출 부족'
    elif confidence < MIN_CONFIDENCE:
        reason = '낮은 신뢰도'
    else:
        reason = ''
    return dict(entry, candidate=speaker, reason=reason, confidence=confidence, coverage=coverage)


def align_transcript(rows, segments, *, reference_guided=False):
    segments = sorted(segments, key=lambda span: span[0])
    names = {}
    turns = []
    for start, end, cluster, confidence in segments:
        name = cluster if reference_guided else names.setdefault(cluster, f'화자 {len(names) + 1}')
        turns.append((start, end, name, confidence))
    results, active, index = {}, [], 0
    for row in sorted(rows, key=lambda item: item['start']):
        start, end = row['start'], row['end']
        active = [turn for turn in active if turn[1] > start]
        while index < len(turns) and turns[index][0] < end:
            if turns[index][1] > start:
                active.append(turns[index])
            index += 1
        entry = classify_line(start, end, active)
        if reference_guided:
            entry['reference_guided'] = True
        results[str(row['id'])] = entry
    return results


def roles_from_manual_timing(rows, turns, reference_roles):
    if not rows:
        return {}
    aligned = align_transcript(rows, turns, reference_guided=True)
    group_roles, role_groups = defaultdict(set), defaultdict(set)
    for row in rows:
        entry = aligned[str(row['id'])]
        if entry['reason'] or entry['overlaps']:
            continue
        role, group = row['speaker'], entry['candidate']
        group_roles[group].add(role)
        role_groups[role].add(group)
    return {group: role for role, groups in role_groups.items() if role not in reference_roles
            and len(groups) == 1 for group in groups if len(group_roles[group]) == 1}


def review_label(entry, words=()):
    if not entry:
        return ''
    reason = entry.get('reason')
    notes = [f'화자 확인 필요 · {reason}'] if reason and reason != '겹쳐 말함' else []
    if entry.get('manual'):
        if span := entry.get('reference'):
            notes.append(f'수동 지정 · 기준 음성 {minute_timestamp(span[0])}~{minute_timestamp(span[1])}')
        else:
            notes.append('수동 지정')
    elif entry.get('reference'):
        notes.append('기준 음성 확인 필요 · 수동 역할 지정 누락')
    elif (entry.get('reference_guided') and entry.get('candidate') and not automatic_speaker(entry['candidate'])
          and not entry.get('reason') and not entry.get('ai_correction')):
        notes.append('지정 역할 배정')
    correction = entry.get('ai_correction')
    if correction and not entry.get('manual'):
        refs = ', '.join(f'대화 #{number}' for number in correction['evidence_ids'])
        previous = correction['previous_speaker']
        notes.append(f'AI 화자 교정 · Sherpa {previous} · 확인 필요 · {correction["reason"]} ({refs})')
    if entry.get('reference_uncertain') and not entry.get('manual') and not correction:
        times = ', '.join(f'{minute_timestamp(a)}~{minute_timestamp(b)}'
                          for a, b in entry['reference_uncertain'] if b - a >= MIN_OVERLAP)
        if times:
            notes.append(f'역할 확인 구간 ({times})')
    spans = simultaneous_spans(entry, words or ())
    if spans:
        times = ', '.join(f'{minute_timestamp(start)}~{minute_timestamp(end)}' for start, end in spans)
        notes.append(f'{OVERLAP_NOTICE} ({times})')
    return '\n'.join(notes)


def simultaneous_spans(entry, words):
    spans = [tuple(span) for span in entry.get('overlaps', ())]
    spans.extend(tuple(span) for span in entry.get('unclassified', ())
                 if any(max(a, span[0]) < min(b, span[1]) for a, b, _ in words))
    return sorted(spans)


def transcript_parts(row, entry, words):
    entry = entry or {}
    start, end, speaker = row['start'], row['end'], row['speaker']
    words = words or ()
    review_spans = simultaneous_spans(entry, words)
    turns = entry.get('turns', ())
    timed = bool(words and ''.join(word for _, _, word in words).strip() == row['text'])
    if not review_spans and (entry.get('manual') or not timed or 'turns' not in entry):
        parts = [(start, end, speaker, row['text'])]
    else:
        if entry.get('manual') or ('turns' not in entry and speaker != '미지정'):
            turns = [(start, end, speaker)]
        # Explicit review intervals divide the timeline, including an overlap inside a word.
        known = []
        for a, b, label in turns:
            cursor = a
            for left, right in review_spans:
                if right <= cursor or left >= b:
                    continue
                if cursor < left:
                    known.append((cursor, left, label))
                cursor = min(b, right)
            if cursor < b:
                known.append((cursor, b, label))
        slots = sorted(known + [(a, b, '') for a, b in review_spans])
        contents = defaultdict(list)
        unmatched = []
        if timed:
            for a, b, word in words:
                matches = [(min(b, right) - max(a, left), i)
                           for i, (left, right, _) in enumerate(slots)
                           if max(a, left) < min(b, right)]
                best = max(matches, key=lambda match: (match[0], not slots[match[1]][2]), default=None)
                if best is not None and (not slots[best[1]][2] or best[0] > (b - a) / 2):
                    contents[best[1]].append(word)
                else:
                    unmatched.append(word)
        parts = []
        for i, (a, b, label) in enumerate(slots):
            phrase = ''.join(contents[i]).strip()
            if label:
                parts.append((a, b, label, phrase or '화자 구간'))
            else:
                note = OVERLAP_NOTICE + ('\n' + phrase if phrase else '')
                parts.append((a, b, '동시 발언 추정', note))
        if not timed:
            parts.append((start, end, '', '[전체 줄 원문] ' + row['text']))
        elif unmatched:
            parts.append((start, end, '', '[화자를 확정하지 못한 원문] ' + ''.join(unmatched).strip()))
    if entry.get('reason') and entry['reason'] != '겹쳐 말함':
        parts.append((start, end, '', f'화자 확인 필요 · {entry["reason"]}'))
    if row['translation']:
        if len(parts) == 1 and parts[0][:2] == (start, end):
            a, b, label, text = parts[0]
            parts[0] = (a, b, label, text + '\n[번역] ' + row['translation'])
        else:
            parts.append((start, end, '', '[전체 줄 번역] ' + row['translation']))
    return parts


def denoise_for_diarization(sherpa_onnx, audio, rate, path):
    import numpy as np

    config = sherpa_onnx.OfflineSpeechDenoiserConfig(
        model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
            dpdfnet=sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig(
                model=str(path), attenuation_limit_db=ATTENUATION_LIMIT_DB),
            num_threads=1, provider='cpu'),
    )
    if not config.validate():
        raise RuntimeError('DPDFNet 잡음 제거 모델 파일을 확인하세요.')
    cleaned = sherpa_onnx.OfflineSpeechDenoiser(config)(audio, rate)
    samples = np.asarray(cleaned.samples, dtype=np.float32)
    if cleaned.sample_rate != rate or samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise RuntimeError('DPDFNet 잡음 제거 결과를 사용할 수 없습니다.')
    # Sherpa compensates for DPDFNet's delay. Match the session duration at the tail.
    if len(samples) < len(audio):
        return np.pad(samples, (0, len(audio) - len(samples)))
    return samples[:len(audio)]


SPEAKER_DEFAULTS = {'threshold': .5, 'min_duration_on': .2, 'min_duration_off': .1}


def diarization_quality(turns, results):
    seconds = defaultdict(float)
    for start, end, speaker, _ in turns:
        seconds[speaker] += end - start
    aligned = defaultdict(int)
    for entry in results.values():
        if entry['candidate'] and not entry['reason']:
            aligned[entry['candidate']] += 1
    return {'cluster_seconds': sorted((round(value, 2) for value in seconds.values()), reverse=True),
            'aligned_rows': dict(aligned)}


def quality_rank(quality):
    counts = list(quality['aligned_rows'].values())
    return len(counts), min(counts, default=0), sum(counts)


def diarize(session, *, speaker_count=0, denoise=True, parameters=None, status=None, progress=None):
    parameters = {**SPEAKER_DEFAULTS, **(parameters or {})}
    for key, maximum in [('threshold', 1.5), ('min_duration_on', 5.), ('min_duration_off', 5.)]:
        if not 0. <= parameters[key] <= maximum:
            raise ValueError('화자 분리 파라미터를 허용 범위 안에서 설정하세요.')
    if type(speaker_count) is not int or not 0 <= speaker_count <= MAX_SPEAKERS:
        raise ValueError(f'화자 수는 자동 또는 1~{MAX_SPEAKERS}명으로 지정하세요.')
    try:
        import sherpa_onnx
    except ImportError as exc:
        raise RuntimeError('sherpa-onnx를 설치하세요. 프로젝트 폴더에서 install.ps1을 실행할 수 있습니다.') from exc
    import soundfile

    from .audio import assemble_audio

    segmentation = MODEL_FOLDER / 'segmentation.onnx'
    embedding = MODEL_FOLDER / EMBEDDING
    denoiser = MODEL_FOLDER / DENOISER
    if denoise and not denoiser.is_file():
        raise FileNotFoundError('DPDFNet 모델을 찾지 못했습니다. 프로젝트 폴더에서 install.ps1을 실행하세요.')
    if not segmentation.is_file() or not embedding.is_file():
        raise FileNotFoundError('화자 분리 모델을 찾지 못했습니다. 프로젝트 폴더에서 install.ps1을 실행하세요.')
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(segmentation)),
            num_threads=2, provider='cpu'),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(embedding), num_threads=2, provider='cpu'),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=speaker_count or -1, threshold=parameters['threshold'], compute_confidence=True),
        min_duration_on=parameters['min_duration_on'], min_duration_off=parameters['min_duration_off'],
    )
    if not config.validate():
        raise RuntimeError('화자 분리 모델 파일을 확인하세요.')
    model = sherpa_onnx.OfflineSpeakerDiarization(config)
    if progress:
        progress('저장 음성 조립', 0, 0)
    audio, rate = soundfile.read(assemble_audio(session), dtype='float32')
    if rate != model.sample_rate:
        raise ValueError('화자 분리 모델과 저장 음성의 샘플링 주파수가 다릅니다.')
    samples = audio
    if denoise:
        if status:
            status('화자 분리용 음성의 잡음을 DPDFNet으로 줄이는 중입니다.')
        if progress:
            progress('DPDFNet 잡음 제거', 0, 0)
        samples = denoise_for_diarization(sherpa_onnx, audio, rate, denoiser)
    label = f'{speaker_count}명 지정' if speaker_count else '인원 자동 추정'
    rows = session.rows('transcript')
    references = session.speaker_references()
    extractor = None
    manual_ids = {str(row_id) for row_id, entry in session.speaker_reviews().items() if entry.get('manual')}
    manual_rows = [row for row in rows if str(row['id']) in manual_ids and is_speaker_role(row['speaker'])]
    manual_roles = {row['speaker'] for row in manual_rows}
    fixed_roles = sorted(manual_roles) if speaker_count and len(manual_roles) == speaker_count else []
    if references:
        extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config.embedding)
    audio_end = len(audio) / rate

    def measure(source, name):
        progress_step = 0
        if status:
            status(f'화자 분리 중 · {label} · {name}')
        if progress:
            progress('발화 구간 탐지', 0, 0)

        def on_model_progress(done, total):
            nonlocal progress_step
            step = min(100, (100 * done // total) // 10 * 10) if total else 0
            if progress and done == 0 and total:
                progress('음성 특징 비교', 0, total)
            if step > progress_step:
                progress_step = step
                if status:
                    status(f'화자 분리 중 · {label} · {name} · {step}%')
                if progress:
                    progress('음성 특징 비교', done, total)
            return 0

        options = {'callback': on_model_progress} if status or progress else {}
        segments = model.process(source, **options).sort_by_start_time()
        turns = [(max(0., item.start), min(audio_end, item.end), item.speaker, item.confidence)
                 for item in segments if max(0., item.start) < min(audio_end, item.end)]
        profiles, used = ({}, []) if extractor is None else reference_models(extractor, source, rate, references)
        group_roles = roles_from_manual_timing(manual_rows, turns, profiles)
        if profiles or group_roles or fixed_roles:
            guided = label_turns(extractor, source, rate, turns, profiles, rows, progress,
                                 group_roles=group_roles, allow_numbered=not fixed_roles)
            result = align_transcript(rows, guided, reference_guided=True)
        else:
            result = align_transcript(rows, turns)
        quality = diarization_quality(turns, {row_id: entry for row_id, entry in result.items() if row_id not in manual_ids})
        quality['reference_roles'] = sorted(profiles)
        quality['known_roles'] = sorted(set(profiles) | set(group_roles.values()))
        quality['fixed_roles'] = fixed_roles
        if used:
            quality['references'] = used
        return result, quality

    effective = denoise
    primary, quality = measure(samples, '잡음 제거 음성' if denoise else '원음')
    del samples
    diagnostics = {'denoise_requested': denoise, 'selected': quality}
    roles_registered = {item['role'] for item in references}
    expected = max(len(roles_registered), speaker_count)
    references_unavailable = len(quality['reference_roles']) < len(roles_registered)
    insufficient_groups = len(rows) - len(manual_ids) >= expected > 1 and len(quality['aligned_rows']) < expected
    if denoise and (references_unavailable or insufficient_groups):
        if status:
            status('기준 음성을 추출하지 못해 원음으로 다시 비교합니다.' if references_unavailable
                   else '전사에 연결된 화자 그룹이 부족해 원음으로 다시 비교합니다.')
        diagnostics['preprocessed'] = quality
        try:
            alternative, raw_quality = measure(audio, '원음 재검사')
        except (RuntimeError, ValueError) as exc:
            diagnostics['raw_check_failed'] = True
            session.log(0, f'화자 분리 원음 비교 실패 · {exc}')
        else:
            diagnostics['raw'] = raw_quality
            prior_rank = (len(quality['reference_roles']), *quality_rank(quality))
            raw_rank = (len(raw_quality['reference_roles']), *quality_rank(raw_quality))
            if raw_rank > prior_rank:
                primary, quality = alternative, raw_quality
                effective = False
            diagnostics['selected'] = quality
    if progress:
        progress('전사 시간 매칭 및 저장', 0, 0)
    engine = ENGINE if effective else ENGINE.split(' → ', 1)[1]
    if quality['reference_roles']:
        engine += ' · 수동 기준 음성 비교'
    if expected > 1 and len(quality['aligned_rows']) < expected:
        message = (f'{expected}개 역할 또는 그룹 기준 · 음향 그룹 {len(quality["cluster_seconds"])}개 · '
                   f'전사에 안정적으로 연결된 그룹 {len(quality["aligned_rows"])}개')
        session.log(0, '화자 분리 확인 필요 · ' + message)
        if status:
            status('화자 분리 확인 필요 · ' + message)
    return session.save_speaker_assignments(engine, primary, speaker_count=speaker_count,
                                            detected_count=len(quality['cluster_seconds']),
                                            denoise=effective, parameters=parameters, diagnostics=diagnostics)


def run_speaker_process(folder, speaker_count, denoise, parameters, connection):
    from .storage import Session

    with connection:
        session = None
        try:
            session = Session(folder)
            count = diarize(session, speaker_count=speaker_count, denoise=denoise, parameters=parameters,
                            status=lambda message: connection.send(('status', message)),
                            progress=lambda stage, done, total: connection.send(('progress', (stage, done, total))))
            connection.send(('done', count))
        except Exception as exc:
            connection.send(('error', str(exc) or type(exc).__name__))
        finally:
            if session is not None:
                session.close()
