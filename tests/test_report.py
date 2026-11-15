import pymupdf
from interview_app.demo import create_demo
from interview_app.storage import Session
from interview_app.report import generate_report

def test_report_contains_form_graph_and_explicit_demo_label_without_transcript(tmp_path):
    folder=create_demo(tmp_path/'demo');session=Session(folder)
    session.set_meta('report_fields', {'case_number': '2026-분석-001', 'classification': '대외비'})
    pdf=generate_report(session);session.close()
    document=pymupdf.open(pdf);text='\n'.join(page.get_text() for page in document)
    first=document[0].get_text()
    assert '수사면담 영상 AI 분석 결과서' in first
    labels=['사건명(죄명)','담당관서','사건번호','보안','분석일시','의뢰일시','분석종류','분석자료','사건개요','의뢰사항','분석결과','참고사항']
    assert [text.index(label) for label in labels] == sorted(text.index(label) for label in labels)
    header = document[0]
    case_name = header.search_for('사건명(죄명)')[0]
    assert any(abs(value.y0 - case_name.y0) < 1 for value in header.search_for('미입력'))
    assert '검증용 합성 데모' not in first
    case_number, = header.search_for('2026-분석-001')
    security = min(header.search_for('대외비'), key=lambda item: item.y0)
    assert case_number.x0 < security.x0
    assert abs(case_number.y0 - security.y0) < 1
    assert header.search_for('사건명(죄명)')[0].y0 < case_number.y0 < header.search_for('분석일시')[0].y0
    assert '합성 데모' in text
    assert '같은 시간대 발화' in text and '대화 #1' in text
    assert '화자가 바뀌는 전후' in text.replace('\n', '')
    assert '변동 그래프' in text and '부록. 시간대별 전사' not in text
    drawings = [drawing for page in document for drawing in page.get_drawings()]
    grid = [d['rect'].y0 for d in drawings if d['type'] == 's' and d['rect'].height == 0
            and 310 < d['rect'].width < 370 and d['color'][0] > .8 and d['color'][1] > .8]
    gaps = [d['rect'] for d in drawings if d['type'] == 's' and d['color'][0] > .7
            and d['color'][1] < .25 and d['rect'].width > 1]
    assert len(grid) == 5
    assert any(rect.height > 0 for rect in gaps)  # The inner gap joins two measured values.
    assert any(rect.width > 50 for rect in gaps)  # Includes the 30-second baseline.
    for removed in ('미산출 구간의 연결점', '주요 변화 구간', '수집 상태', '저장 화면'):
        assert removed not in text
    assert '행동 #1' in text
    assert all(page.rect.width<page.rect.height for page in document)


def test_pdf_records_applied_models_and_preserves_output_variants(tmp_path):
    session = Session(tmp_path / 'models', True, {
        'vision_models': ['OpenCV YuNet 2023mar', 'MediaPipe Face Landmarker'],
        'capture_backend': 'WGC', 'fps': 12, 'baseline_seconds': 45, 'threshold': 3.1, 'app_version': '2.0.23',
        'audio_enabled': True, 'audio_endpoint': 'Test speakers', 'audio_chunks': [['clip.wav', 0, 3]],
        'whisper': 'small', 'asr_model': 'Whisper small (faster-whisper, INT8)',
        'language': 'ko', 'device': 'cuda', 'asr_actual_device': 'cpu',
        'speaker_model': 'sherpa-onnx / pyannote segmentation + 3D-Speaker', 'speaker_denoise': False,
        'speaker_count_requested': 2, 'speaker_count_detected': 1,
        'translation_runs': [{'model': 'translation-a'}, {'model': 'translation-b'}],
        'speaker_parameters': {'threshold': .5, 'min_duration_on': .35, 'min_duration_off': .1},
    })
    session.save_chunk_transcript('clip.wav', [(0., 2., 'Recorded text', [])])
    output = session.folder / '옵션 비교.pdf'
    quiet = generate_report(session, output)
    original = quiet.read_bytes()
    session.set_meta('speaker_model', 'DPDFNet Baseline (18 dB) → sherpa-onnx / pyannote segmentation + 3D-Speaker')
    session.set_meta('speaker_denoise', True)
    full = generate_report(session, output)
    assert quiet.read_bytes() == original and full.name == '옵션 비교 (2).pdf'
    assert session.meta()['report_file'] == full.name
    session.close()
    with pymupdf.open(quiet) as doc:
        text = ' '.join(' '.join(page.get_text().split()) for page in doc)
        for detail in ('사용 모델 및 분석 옵션', 'MediaPipe Face Landmarker', '목표 분석 FPS 12',
                       '기준선 수집 설정 45초', 'WAV 1개', 'Whisper small', '전사 언어 한국어',
                       '요청 장치 NVIDIA GPU', '기록된 실행 장치 CPU', 'sherpa-onnx',
                       '화자 수 2명 지정', '검출 그룹 1개', '화자 분리 전 잡음 제거 사용 안 함',
                       'translation-a / translation-b', '최소 발화 0.35초', '원본 우선 확인 지점'):
            assert detail in text
        assert 'Recorded text' in text and '부록. 시간대별 전사' not in text
    with pymupdf.open(full) as doc:
        assert any('DPDFNet Baseline (18 dB)' in page.get_text() for page in doc)
        assert any('Recorded text' in page.get_text() for page in doc)


def test_pdf_does_not_duplicate_full_transcript_from_studio(tmp_path):
    from interview_app.diarization import align_transcript
    with_session = Session(tmp_path / 'speakers', True, {'time_mapping': [{'session': 0, 'source': 70.5}]})
    row_id = with_session.utterance(0, 4, 'hello both again', translation='전체 번역', words=[
        (.2, .6, ' hello'), (1.1, 1.3, ' both'), (2., 2.5, ' again')])
    rows = with_session.rows('transcript')
    with_session.save_speaker_assignments('test', align_transcript(rows, [(0., 4., 4, .9), (1., 1.5, 7, .9)]))
    assert not with_session.report_blocker()
    with_session.set_meta('speaker_roles', {'화자 1': '주임 수사관'})
    pdf = generate_report(with_session)
    assert with_session.rows('transcript')[0]['id'] == row_id
    with_session.close()
    with pymupdf.open(pdf) as doc:
        text = ''.join(page.get_text() for page in doc)
        assert 'hello both again' in text and '전체 번역' not in text and '화자 확인 필요' in text
        assert '화자 분리' in text and '부록. 시간대별 전사' not in text


def test_report_paginates_long_details_without_spilling_first_page(tmp_path):
    folder=create_demo(tmp_path/'long_report');session=Session(folder)
    row=session.rows('transcript')[0]
    session.edit_utterance(row['id'],'수사관','긴 대화 내용의 페이지 분할을 확인합니다. '*160,'')
    session.write('UPDATE events SET note=?',('검토 메모가 여러 페이지에 걸쳐 이어집니다. '*160,))
    session.set_meta('report_fields',{'case_name':'긴 사건명 '*55,'case_overview':'사건개요 전체 확인 '*50,
                                      'agency':'검토 관서','requested_at':'2026-11-06 14:00'})
    pdf=generate_report(session)
    assert len(session.rows('transcript')[0]['text'])>3000
    assert '검토 메모가 여러' in session.rows('events')[0]['note']
    session.close()
    document=pymupdf.open(pdf)
    text='\n'.join(page.get_text() for page in document)
    first=document[0].get_text()
    assert '검토 메모가 여러' not in text and '긴 대화 내용의' in text
    assert text.count('긴 대화 내용의') < 10
    assert '검토 메모가 여러' not in first
    assert '검토 관서' in text and '2026-11-06 14:00' in text and '검토 담당자' in text
    assert '사건개요 전체 확인' in text
    assert '변동 그래프' in text and '참고사항' in text
    assert len(document) >= 2


def test_unfinished_baseline_is_not_rendered_as_reversed_time_range(tmp_path):
    session=Session(create_demo(tmp_path/'reset_session'))
    session.set_meta('baseline',{'start':87.,'end':None,'samples':50})
    pdf=generate_report(session);session.close()
    with pymupdf.open(pdf) as document:
        text='\n'.join(page.get_text() for page in document)
    assert '00:01:27부터 / 수집 미완료' in text
    assert '00:01:27 - 00:00:00' not in text


def test_report_keeps_recording_details_out_of_the_appendix(tmp_path):
    session=Session(tmp_path/'audio_gap',True,{'duration':30,'audio_enabled':True})
    (session.folder/'audio'/'000001.wav').touch()
    (session.folder/'audio'/'000003.wav').touch()
    session.set_meta('audio_chunks',[['000001.wav',0,10],['000002.wav',10,10],['000003.wav',20,10]])
    pdf=generate_report(session)
    session.close()
    with pymupdf.open(pdf) as document:
        first=document[0].get_text()
        assert '원음 미기록' not in first
        assert '전사 0문장' in first
        assert '부록. 시간대별 전사' not in ''.join(page.get_text() for page in document)

def test_short_spike_is_indexed_once_with_detection_method_warning(tmp_path):
    session = Session(tmp_path / 'spikes', True, {'threshold': 2.5})
    for t, score, features in [(442.062, 3.81, ['yunet_yaw']), (442.131, 16.1, ['head_yaw']),
                                (442.201, 3.45, ['yunet_yaw'])]:
        session.sample(t, score, .8, {'tracking': 'tracked', 'score_features': features,
                                      'contributions': {'입 벌림 계수': 3.6}})
    session.index_sharp_changes()
    session.index_sharp_changes()
    event, = session.rows('events')
    assert .06 < event['end'] - event['start'] < .08 and event['peak'] == 16.1
    assert '442.131' in event['note'] and '전환' in event['note']
    session.close()
