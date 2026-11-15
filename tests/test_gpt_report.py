import json
import urllib.request
import pytest
import pymupdf
from interview_app.demo import create_demo
from interview_app.storage import Session
from interview_app.gpt_report import build_input,create_draft,validate_draft,fingerprint,source_labels,review_packet
from interview_app.subscription_policy import verification_status,require_verified_subscription
from interview_app.report import generate_report

@pytest.fixture
def session(tmp_path):
    result=Session(create_demo(tmp_path/'demo'))
    yield result
    result.close()

def draft(data):
    return {'observations':[{'text':'해당 화자가 귀가와 통화에 관해 진술했습니다.','transcript_ids':[data['transcript'][-1]['id']],'event_ids':[]}],
            'followup_questions':[{'question':'통화 시각을 추가 확인할 수 있습니까?','transcript_ids':[data['transcript'][-1]['id']]}],
            'limitations':['자동 전사의 정확도를 원음과 대조해야 합니다.']}

def saved_mock_record(data):
    # Labelled layout fixture, not an actual model response.
    return {'draft':draft(data),'model':'MOCK / 합성 검증 전용','usage':{},
            'input':data,'fingerprint':fingerprint(data),'status':'검토 전 초안'}

def test_selected_range_is_complete_and_fingerprint_changes_on_edits(session):
    data=build_input(session,82,100)
    assert len(data['transcript'])==2 and len(data['events'])==1
    before=fingerprint(data)
    row=data['transcript'][0]
    session.edit_utterance(row['id'],'수사관',row['text']+' Edited.','')
    assert fingerprint(build_input(session,82,100))!=before
    with pytest.raises(ValueError):build_input(session,50,40)
    with pytest.raises(ValueError):build_input(session,170,180)

def test_ai_input_includes_matched_acoustics_without_invalidating_legacy_draft(session):
    from interview_app.gpt_report import draft_is_stale
    old = saved_mock_record(build_input(session, 82, 100))
    session.write('INSERT INTO voice(start,end,rms,pitch,pitch_variation) VALUES (82,86,.04,142,12)')
    session.write('INSERT INTO voice(start,end,rms,pitch,pitch_variation) VALUES (100,104,.06,201,22)')
    assert build_input(session, 82, 100)['voice_observations'] == [
        {'transcript_id': 1, 'start': 82, 'end': 86, 'rms': .04, 'pitch_hz': 142., 'pitch_spread_hz': 12.}]
    assert not draft_is_stale(session, old)


def test_large_range_is_rejected_without_silently_cutting_text(session):
    session.utterance(90,92,'가'*61000)
    with pytest.raises(ValueError,match='60,000'):build_input(session,80,100)

def test_checked_evidence_rejects_invented_and_boolean_ids(session):
    data=build_input(session,82,100)
    record=saved_mock_record(data)
    assert validate_draft(record['draft'],data)==record['draft']
    assert 'I arrived home' in source_labels(record['draft']['observations'][0],data)[0]
    invalid=draft(data);invalid['observations'][0]['transcript_ids']=[99999]
    with pytest.raises(ValueError,match='근거'):validate_draft(invalid,data)
    invalid['observations'][0]['transcript_ids']=[True]
    with pytest.raises(ValueError):validate_draft(invalid,data)

@pytest.mark.parametrize('credential',[None,'test-secret',{'access_token':'test-secret','scope':'chatgpt.tokens.use.direct','credits_disabled':True}])
def test_inference_cannot_use_environment_or_assumed_credentials(monkeypatch,session,credential):
    def network_forbidden(*args,**kwargs):
        pytest.fail('보류 상태에서는 네트워크 요청을 할 수 없습니다.')
    monkeypatch.setattr(urllib.request,'urlopen',network_forbidden)
    monkeypatch.setenv('OPENAI_API_KEY','test-secret')
    monkeypatch.setenv('ACCESS_TOKEN','test-secret')
    monkeypatch.setenv('CHATGPT_INCLUDED_ONLY','true')
    with pytest.raises(RuntimeError,match='호출 보류') as exc:
        create_draft(build_input(session,82,100),credential)
    assert 'test-secret' not in str(exc.value)

def test_local_status_cannot_enable_calls_by_editing_a_copy():
    assumed=verification_status()
    assumed.update(account_verified=True,included_only_verified=True,inference_enabled=True)
    assert verification_status()['inference_enabled'] is False
    with pytest.raises(RuntimeError,match='크레딧'):require_verified_subscription()

def test_packet_export_is_local_and_preserves_all_source_material(monkeypatch,session):
    monkeypatch.setattr(urllib.request,'urlopen',lambda *a,**k:pytest.fail('로컬 자료 저장 중 외부 요청'))
    data=build_input(session,82,100);packet=review_packet(data)
    assert packet['inference_performed'] is False
    assert packet['subscription_verification']['account_verified'] is False
    assert packet['input']==data and packet['fingerprint']==fingerprint(data)
    assert 'transcript_ids' in json.dumps(packet['output_schema'])

def test_gpt_report_contains_sources_and_flags_changed_inputs(session):
    data=build_input(session,82,100)
    record=saved_mock_record(data);session.set_meta('gpt_draft',record)
    row=data['transcript'][0];session.edit_utterance(row['id'],'수사관','사용자가 수정한 원문','')
    pdf=generate_report(session)
    with pymupdf.open(pdf) as doc:
        text = '\n'.join(page.get_text() for page in doc)
        assert '부록. 시간대별 전사' not in text
    assert 'GPT 면담 검토 초안' in text
    assert '대화 #' in text and '원본 우선 확인 지점' in text
    assert '원문 또는 관찰 기록 변경' in text
    assert 'AI 검토의견 전체' in text and '추가 확인 질문' in text
    assert text.index('검토 담당자') < text.index('AI 검토의견 전체')
    assert '통화 시각을 추가 확인할 수 있습니까?' in text.replace('\n', '')
