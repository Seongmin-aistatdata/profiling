import sys
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from interview_app import audio, diarization
from interview_app.diarization import align_transcript, review_label
from interview_app.storage import Session


def test_model_turns_are_aligned_with_review_reasons():
    rows = [
        {'id': 1, 'start': 0, 'end': 4},
        {'id': 2, 'start': 4, 'end': 8},
        {'id': 3, 'start': 8, 'end': 12},
        {'id': 4, 'start': 12, 'end': 16},
        {'id': 5, 'start': 16, 'end': 20},
    ]
    result = align_transcript(rows, [
        (0, 3, 9, .6), (2, 4, 9, .6),  # Same speaker coverage is counted once.
        (4, 6, 9, .6), (6, 8, 3, .6),
        (8, 12, 9, .6), (9, 10, 3, .7),
        (12, 16, 9, .1),
        (16, 20, 3, -2.),
    ])
    assert result['1']['candidate'] == '화자 1' and result['1']['coverage'] == 1
    assert result['2']['reason'] == '화자 전환'
    assert result['3']['reason'] == '' and result['3']['candidate'] == '화자 1'
    assert f'{diarization.OVERLAP_NOTICE} (00:09.00~00:10.00)' in review_label(result['3'])
    row = {**rows[2], 'speaker': '화자 1', 'text': 'one two three', 'translation': ''}
    words = [(8.1, 8.5, ' one'), (9.1, 9.5, ' two'), (10.1, 11.5, ' three')]
    assert diarization.transcript_parts(row, result['3'], words) == [
        (8, 9, '화자 1', 'one'), (9, 10, '동시 발언 추정', diarization.OVERLAP_NOTICE + '\ntwo'),
        (10, 12, '화자 1', 'three')]
    words[0] = (8.1, 9.1, ' one')
    clipped = diarization.transcript_parts(row, result['3'], words)
    assert [part[:2] for part in clipped] == [(8, 9), (9, 10), (10, 12)]
    legacy = diarization.transcript_parts(row, result['3'], ())
    assert legacy[-1] == (8, 12, '', '[전체 줄 원문] ' + row['text'])
    assert [part[:3] for part in legacy[:3]] == [(8, 9, '화자 1'), (9, 10, '동시 발언 추정'), (10, 12, '화자 1')]
    assert result['4']['reason'] == '낮은 신뢰도'
    assert result['5']['reason'] == '신뢰도 산출 부족'


def test_reference_roles_distinguish_uncertainty_from_overlapping_speech(tmp_path):
    from interview_app.speaker_reference import OVERLAP, acoustic_ranges, vote

    profiles = {'면담자': np.array([[1., 0.]]), '피면담자': np.array([[0., 1.]])}
    role, score = vote(np.array([1., 0.]), profiles)
    assert role == '면담자'
    uncertain, weak_score = vote(np.full(2, 2 ** -.5), profiles)
    assert uncertain is None
    assert acoustic_ranges([(0, 5, 0, .9), (4, 6, 1, .9)]) == [
        (0, 4, 0), (4, 5, OVERLAP), (5, 6, 1)]

    session = Session(tmp_path / 'guided', True, {'audio_chunks': [('raw.wav', 0., 6.)]})
    try:
        (session.folder / 'audio' / 'raw.wav').touch()
        first = session.utterance(0, 2, 'manually checked')
        second = session.utterance(2, 4, 'ambiguous match')
        third = session.utterance(4, 6, 'two voices')
        session.set_manual_speaker(first, '  조사 대상자  ', (.25, 1.75))
        results = align_transcript(session.rows('transcript'), [
            (0, 2, role, score), (2, 4, uncertain, weak_score), (4, 6, OVERLAP, 0.),
        ], reference_guided=True)
        session.save_speaker_assignments('sherpa-onnx', results)
        assert session.speaker_references() == [
            {'id': first, 'role': '조사 대상자', 'start': .25, 'end': 1.75}]
        assert [row['speaker'] for row in session.rows('transcript')] == ['조사 대상자', '미지정', '미지정']
        assert results[str(second)]['reference_uncertain'] == [[2, 4]]
        assert not results[str(second)]['overlaps']
        assert results[str(third)]['overlaps'] == [[4, 6]]
    finally:
        session.close()


def test_partial_roles_keep_numbered_groups_and_complete_roster_requires_review(monkeypatch):
    from interview_app import speaker_reference as reference

    turns = [(0., 2., 0, .91), (2., 4., 1, .92), (4., 6., 2, .93), (6., 8., 3, .94),
             (7., 8., 4, .96)]
    rows = [{'id': index + 1, 'start': start, 'end': end}
            for index, (start, end, *_rest) in enumerate(turns[:4])]
    manual = [{**rows[0], 'speaker': '수사관'}, {**rows[1], 'speaker': '참고인'}]
    profiles = {'수사관': np.array([[1., 0.]])}
    group_roles = diarization.roles_from_manual_timing(manual, turns, profiles)
    assert group_roles == {1: '참고인'}

    samples = np.repeat([1., 0., 0., 0.], 2)
    monkeypatch.setattr(reference, 'embedding_for', lambda _, clip, rate: np.array([clip[0], 1. - clip[0]]))
    for allow_numbered in (True, False):
        labelled = reference.label_turns(None, samples, 1, turns, profiles, rows,
                                         group_roles=group_roles, allow_numbered=allow_numbered)
        reviewed = align_transcript(rows, labelled, reference_guided=True)
        assert reviewed['1']['candidate'] == '수사관'
        assert reviewed['2']['candidate'] == '참고인'
        assert reviewed['4']['overlaps'] == [[7., 8.]]
        if allow_numbered:
            assert reviewed['3']['candidate'] == '화자 1' and reviewed['3']['confidence'] == .93
        else:
            assert not reviewed['3']['candidate'] and reviewed['3']['reason'] == '지정 역할 판별 불확실'

    contradictory = [*manual, {**rows[0], 'id': 5, 'speaker': '참고인'}]
    assert diarization.roles_from_manual_timing(contradictory, turns, {}) == {}


def test_raw_chunks_keep_their_capture_time_during_assembly(tmp_path):
    session = Session(tmp_path / 'audio_timeline', True, {'audio_chunks': [
        ('a.wav', 1.25, .5), ('b.wav', 2.5, .5)]})
    try:
        for filename, level in [('a.wav', 7000), ('b.wav', 12000)]:
            with wave.open(str(session.folder / 'audio' / filename), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', ''))
                wav.writeframes(np.full(8000, level, dtype='<i2').tobytes())
        path = audio.assemble_audio(session)
        with wave.open(str(path), 'rb') as wav:
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2')
        assert len(samples) == audio.audio_frame(3.)
        assert not samples[:audio.audio_frame(1.25)].any()
        assert not samples[audio.audio_frame(1.75):audio.audio_frame(2.5)].any()
        assert samples[audio.audio_frame(1.25)] == 7000 and samples[audio.audio_frame(2.5)] == 12000
    finally:
        session.close()


def test_confirmed_speaker_and_transcript_survive_reruns(tmp_path):
    session = Session(tmp_path / 'session')
    try:
        first = session.utterance(0, 4, '원문', translation='번역')
        second = session.utterance(4, 8, '다른 원문')
        rows = session.rows('transcript')
        results = align_transcript(rows, [(0, 4, 4, .9), (4, 8, 8, .1)])
        assert session.save_speaker_assignments('test', results) == 1
        assert session.rows('transcript')[0]['speaker'] == '화자 1'
        session.edit_utterance(second, '피면담자', '교정 원문', '', confirm_speaker=True)
        assert session.save_speaker_assignments('test', results) == 0
        rows = session.rows('transcript')
        assert (rows[0]['id'], rows[0]['text'], rows[0]['translation']) == (first, '원문', '번역')
        assert (rows[1]['speaker'], rows[1]['text'], rows[1]['original']) == ('피면담자', '교정 원문', '다른 원문')
        assert review_label(session.speaker_reviews()[second]) == '수동 지정'
    finally:
        session.close()


@pytest.mark.parametrize('output_rate,speaker_count', [(16000, 0), (16000, 2), (8000, 0)])
def test_diarization_uses_enhanced_audio_only(monkeypatch, tmp_path, output_rate, speaker_count):
    for name in ('segmentation.onnx', diarization.EMBEDDING, diarization.DENOISER):
        (tmp_path / name).touch()
    monkeypatch.setattr(diarization, 'MODEL_FOLDER', tmp_path)
    original = np.ones(4, dtype=np.float32)
    read_path = tmp_path / 'session_16k.wav'
    monkeypatch.setattr(audio, 'assemble_audio', lambda session: read_path)
    monkeypatch.setitem(sys.modules, 'soundfile', SimpleNamespace(
        read=lambda path, dtype: (original.copy(), 16000)))

    calls = []

    def denoiser(config):
        assert config.model.provider == 'cpu'
        assert config.model.dpdfnet.attenuation_limit_db == 12

        def process(samples, rate):
            np.testing.assert_array_equal(samples, original)
            calls.append('denoise')
            return SimpleNamespace(samples=[.5, .5, .5], sample_rate=output_rate)

        return process

    def diarizer(config):
        assert config.clustering.num_clusters == (speaker_count or -1)

        def process(samples):
            np.testing.assert_array_equal(samples, [.5, .5, .5, 0.])
            calls.append('diarize')
            return SimpleNamespace(sort_by_start_time=lambda: [
                SimpleNamespace(start=0, end=1, speaker=0, confidence=.9)])

        return SimpleNamespace(sample_rate=16000, process=process)

    def make_config(**kwargs):
        return SimpleNamespace(validate=lambda: True, **kwargs)

    monkeypatch.setitem(sys.modules, 'sherpa_onnx', SimpleNamespace(
        OfflineSpeechDenoiserConfig=make_config,
        OfflineSpeechDenoiserModelConfig=SimpleNamespace,
        OfflineSpeechDenoiserDpdfNetModelConfig=SimpleNamespace,
        OfflineSpeechDenoiser=denoiser,
        OfflineSpeakerDiarizationConfig=make_config,
        OfflineSpeakerSegmentationModelConfig=SimpleNamespace,
        OfflineSpeakerSegmentationPyannoteModelConfig=SimpleNamespace,
        SpeakerEmbeddingExtractorConfig=SimpleNamespace,
        FastClusteringConfig=SimpleNamespace,
        OfflineSpeakerDiarization=diarizer,
    ))

    session = Session(tmp_path / 'session')
    try:
        session.utterance(0, 4 / 16000, 'Whisper 원문', translation='기존 번역')
        before = session.rows('transcript')[0]
        if output_rate != 16000:
            with pytest.raises(RuntimeError, match='DPDFNet'):
                diarization.diarize(session)
            assert calls == ['denoise']
            assert session.rows('transcript')[0] == before
            assert session.speaker_reviews() == {}
        else:
            assert diarization.diarize(session, speaker_count=speaker_count) == 0
            assert session.meta()['speaker_count_requested'] == speaker_count
            assert session.meta()['speaker_count_detected'] == 1
            assert calls == ['denoise', 'diarize']
            assert session.rows('transcript')[0] == dict(before, speaker='화자 1')
            assert session.meta()['speaker_model'].startswith('DPDFNet Baseline (12 dB)')
    finally:
        session.close()
