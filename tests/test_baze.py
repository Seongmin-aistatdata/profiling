import json
import logging
import httpx
import pytest
from interview_app.baze import BazeClient,BazeError,api_key,available_models,choose_model,credit_balance,DEFAULT_MODEL,BASE_URL

KEY='test-baze-key-only-not-a-real-key'
DATA={'range':{'start':0,'end':10},'transcript':[{'id':1,'start':1,'end':2,'speaker':'미지정','text':'Test statement.','translation':''}],'events':[]}
MODELS={'data':[{'id':'gemini-3.5-flash','type':'llm'},{'id':'gpt-6.1-sol','type':'llm'},{'id':'claude-sonnet-5','type':'llm'}]}

def credits(purchased=0,allocated=100):
    return {'object':'credit_balance','monthly_allocated':{'remaining':allocated},
            'org_granted':{'remaining':20},'purchased':{'remaining':purchased},'total':{'remaining':allocated+20+purchased}}

def completion(model='gpt-6.1-sol',finish='stop',source=1):
    draft={'observations':[{'text':'해당 화자가 진술했습니다.','transcript_ids':[source],'event_ids':[]}],
           'followup_questions':[],'limitations':['원음을 확인하세요.'],
           'profiler_opinion':{'summary':{'text':'전사 대조가 필요합니다.','transcript_ids':[source],'event_ids':[]},
            'investigative_significance':{'text':'후속 확인 구간입니다.','transcript_ids':[source],'event_ids':[]},'recommendations':[]}}
    return {'id':'mock-response','object':'chat.completion','created':1,'model':model,
            'choices':[{'index':0,'finish_reason':finish,'message':{'role':'assistant','content':json.dumps(draft)}}],
            'usage':{'prompt_tokens':20,'completion_tokens':30,'total_tokens':50}}

def test_key_is_read_only_from_baze_environment_or_env_file(monkeypatch,tmp_path):
    path=tmp_path/'.env';monkeypatch.delenv('BAZE_API_KEY',raising=False)
    monkeypatch.setenv('OPENAI_API_KEY',KEY);monkeypatch.setenv('GEMINI_API_KEY',KEY)
    with pytest.raises(BazeError) as exc:api_key(path)
    assert exc.value.code=='missing_key' and KEY not in str(exc.value)
    path.write_text('BAZE_API_KEY='+KEY,encoding='utf-8');assert api_key(path)==KEY
    monkeypatch.setenv('BAZE_API_KEY',KEY+'-environment');assert api_key(path)==KEY+'-environment'

def test_model_defaults_saved_choice_and_removed_choice():
    models=available_models(MODELS)
    assert choose_model(models)[0]==DEFAULT_MODEL
    assert choose_model(models,'claude-sonnet-5')==('claude-sonnet-5','')
    selected,notice=choose_model(models,'removed-model');assert selected==DEFAULT_MODEL and '변경' in notice
    assert choose_model(models[:1])[0]=='gemini-3.5-flash'
    filtered=available_models({'data':MODELS['data']+[{'id':'SAIT','type':'llm'},{'id':'mindlogic-super-agent','type':'llm'},{'id':'audio-model','type':'audio'}]})
    assert filtered==models
    with pytest.raises(BazeError):available_models({'data':[]})

def test_sdk_uses_pinned_gateway_auth_query_and_selected_model():
    calls=[]
    def handler(request):
        calls.append(request)
        assert str(request.url).startswith(BASE_URL+'/')
        assert request.headers['authorization']=='Bearer '+KEY
        assert request.headers.get('user-agent')
        if request.url.path.endswith('/models/'):
            assert request.url.params['type']=='llm';return httpx.Response(200,json=MODELS)
        if request.url.path.endswith('/credits/'):return httpx.Response(200,json=credits())
        assert request.url.path.endswith('/chat/completions/')
        body=json.loads(request.content)
        assert body['model']=='claude-sonnet-5' and json.loads(body['messages'][1]['content'])==DATA
        assert body['response_format']['json_schema']['strict'] is True
        assert body['max_completion_tokens']==16000 and body['stream'] is False
        return httpx.Response(200,json=completion('claude-sonnet-5'))
    with BazeClient(KEY,httpx.MockTransport(handler)) as client:
        record=client.create_draft(DATA,'claude-sonnet-5',allocated_use_confirmed=True,send_confirmed=True)
    assert len(calls)==3 and record['requested_model']=='claude-sonnet-5'
    assert KEY not in json.dumps(record) and record['usage']['total_tokens']==50

@pytest.mark.parametrize('status,operation,expected',[(401,'models','invalid_key'),(403,'models','gateway_permission'),
    (402,'models','insufficient_credits'),(429,'models','usage_limit'),(503,'models','network_error'),
    (403,'analysis','model_unavailable'),(404,'analysis','model_unavailable')])
def test_errors_are_distinct_redacted_and_never_retried(status,operation,expected):
    errors=0
    def handler(request):
        nonlocal errors
        if operation=='analysis' and request.url.path.endswith('/models/'):return httpx.Response(200,json=MODELS)
        if operation=='analysis' and request.url.path.endswith('/credits/'):return httpx.Response(200,json=credits())
        errors+=1;return httpx.Response(status,json={'error':{'message':'Bad key: '+KEY,'type':'invalid_request_error'}})
    with BazeClient(KEY,httpx.MockTransport(handler)) as client:
        with pytest.raises(BazeError) as exc:
            if operation=='models':client.models()
            else:client.create_draft(DATA,DEFAULT_MODEL,allocated_use_confirmed=True,send_confirmed=True)
    assert exc.value.code==expected and KEY not in str(exc.value) and errors==1

def test_network_error_is_not_authentication_error():
    def handler(request):raise httpx.ConnectError('test connection',request=request)
    with BazeClient(KEY,httpx.MockTransport(handler)) as client:
        with pytest.raises(BazeError) as exc:client.models()
    assert exc.value.code=='network_error'

@pytest.mark.parametrize('balance,selected,expected',[(credits(purchased=3),DEFAULT_MODEL,'purchased_credits_present'),
    (credits(allocated=-20),DEFAULT_MODEL,'credit_status_unknown'),
    ({'object':'credit_balance',**{name:{'remaining':0} for name in ('monthly_allocated','org_granted','purchased','total')}},DEFAULT_MODEL,'insufficient_credits'),
    ({'object':'credit_balance'},DEFAULT_MODEL,'credit_status_unknown'),
    (credits(), 'absent-model','model_unavailable')])
def test_credit_and_model_gates_block_before_inference(balance,selected,expected):
    def handler(request):
        if request.url.path.endswith('/models/'):return httpx.Response(200,json=MODELS)
        if request.url.path.endswith('/credits/'):return httpx.Response(200,json=balance)
        pytest.fail('허용되지 않은 분석 요청')
    with BazeClient(KEY,httpx.MockTransport(handler)) as client:
        with pytest.raises(BazeError) as exc:client.create_draft(DATA,selected,allocated_use_confirmed=True,send_confirmed=True)
    assert exc.value.code==expected

def test_sdk_debug_logging_cannot_expose_credentials(caplog):
    def handler(request):raise httpx.ConnectError('server echoed '+KEY,request=request)
    with caplog.at_level(logging.DEBUG,logger='openai._base_client'):
        with BazeClient(KEY,httpx.MockTransport(handler)) as client:
            with pytest.raises(BazeError):client.models()
    assert KEY not in caplog.text

def test_missing_send_confirmation_does_not_even_fetch_models():
    def handler(request):pytest.fail('동의 전에는 호출할 수 없습니다.')
    with BazeClient(KEY,httpx.MockTransport(handler)) as client:
        with pytest.raises(BazeError,match='외부 전송'):client.create_draft(DATA,DEFAULT_MODEL)

@pytest.mark.parametrize('finish,source', [('length',1),('stop',999)])
def test_incomplete_or_invented_sources_do_not_become_drafts(finish,source):
    def handler(request):
        if request.url.path.endswith('/models/'):return httpx.Response(200,json=MODELS)
        if request.url.path.endswith('/credits/'):return httpx.Response(200,json=credits())
        return httpx.Response(200,json=completion(finish=finish,source=source))
    with BazeClient(KEY,httpx.MockTransport(handler)) as client:
        with pytest.raises(BazeError):client.create_draft(DATA,DEFAULT_MODEL,allocated_use_confirmed=True,send_confirmed=True)


def test_reference_speaker_correction_preserves_manual_and_acoustic_assignments(tmp_path):
    from interview_app.diarization import align_transcript, review_label
    from interview_app.speaker_correction import correction_batches, validate_corrections
    from interview_app.speaker_reference import OVERLAP
    from interview_app.storage import Session

    session = Session(tmp_path / 'reference_correction')
    try:
        for index, text in enumerate(['Where did you go?', 'I went home.', 'It was my home.', 'two voices']):
            session.utterance(index * 2, (index + 1) * 2, text)
        roles = ['주임 수사관', '현장 참고인']
        session.set_manual_speaker(1, roles[0])
        session.save_speaker_assignments('sherpa-onnx', align_transcript(session.rows('transcript'), [
            (0, 2, roles[0], .95), (2, 4, roles[1], .95), (4, 6, None, .7),
            (6, 8, OVERLAP, 0.)
        ], reference_guided=True), diagnostics={'selected': {'reference_roles': roles}})
        rows = session.rows('transcript')
        data, = correction_batches(rows, session.speaker_reviews(), {}, roles)
        assert data['targets'] == [3]
        corrections = validate_corrections({'corrections': [
            {'id': 3, 'speaker': roles[1], 'reason': '대화 #2의 귀가 진술이 이어집니다.', 'evidence_ids': [2]},
        ]}, data)
        assert session.apply_speaker_corrections(session.meta()['speaker_run_id'],
                                                 {row['id']: row for row in rows},
                                                 corrections, DEFAULT_MODEL, [DEFAULT_MODEL]) == 1
        assert [row['speaker'] for row in session.rows('transcript')] == [*roles, roles[1], '미지정']
        assert '대화 #2' in review_label(session.speaker_reviews()[3])
    finally:
        session.close()


@pytest.mark.parametrize('outcome', ['valid', 'invalid', 'mixed'])
def test_speaker_correction_uses_sherpa_hints_and_keeps_manual_and_overlap(monkeypatch, tmp_path, outcome):
    from interview_app import baze
    from interview_app.diarization import align_transcript, review_label
    from interview_app.storage import Session
    from interview_app.workers import SpeakerCorrectionWorker

    session = Session(tmp_path / 'correction')
    for start, text in enumerate(['Where did you go?', 'I went home.', 'My house was nearby.',
                                  'two voices at once', 'confirmed manually']):
        session.utterance(4 * start, 4 * start + 2, text)
    session.save_speaker_assignments('sherpa-onnx', align_transcript(session.rows('transcript'), [
        (0, 2, 0, .95), (4, 6, 1, .95), (8, 10, 0, .8), (12, 14, 0, .9),
        (12, 14, 1, .9), (16, 18, 0, .9),
    ]))
    session.edit_utterance(5, '면담자', 'confirmed manually', '', confirm_speaker=True)
    requests = []

    def handler(request):
        if request.url.path.endswith('/models/'):
            return httpx.Response(200, json=MODELS)
        if request.url.path.endswith('/credits/'):
            return httpx.Response(200, json=credits())
        body = json.loads(request.content)
        requests.append(body)
        data = json.loads(body['messages'][1]['content'])
        assert data['targets'] == [1, 2, 3]
        assert body['model'] == DEFAULT_MODEL
        response = completion()
        proposal = {'id': 3, 'speaker': '화자 2', 'reason': '대화 #2의 거주지 진술이 이어집니다.', 'evidence_ids': [2]}
        corrections = [proposal] if outcome != 'invalid' else []
        if outcome != 'valid':
            corrections.append(dict(proposal, id=4))
        response['choices'][0]['message']['content'] = json.dumps({'corrections': corrections})
        return httpx.Response(200, json=response)

    monkeypatch.setattr(baze, 'BazeClient', lambda: BazeClient(KEY, httpx.MockTransport(handler)))
    try:
        worker = SpeakerCorrectionWorker(session, DEFAULT_MODEL)
        worker.run()
        assert len(requests) == 1
        rows = {row['id']: row for row in session.rows('transcript')}
        assert rows[4]['speaker'] == '미지정' and rows[5]['speaker'] == '면담자'
        if outcome == 'invalid':
            assert worker.error and rows[3]['speaker'] == '화자 1'
            assert 'speaker_ai_correction' not in session.meta()
            assert any('invalid_speaker_items' in row['message'] for row in session.rows('log'))
        else:
            assert worker.changed == 1 and not worker.error and rows[3]['speaker'] == '화자 2', worker.error
            if outcome == 'mixed':
                assert worker.rejected == 1
                assert any('대상 ID 또는 중복' in row['message'] for row in session.rows('log'))
            assert session.meta()['speaker_ai_correction']['models'] == [DEFAULT_MODEL]
            assert 'Sherpa 화자 1' in review_label(session.speaker_reviews()[3])
            assert '대화 #2' in review_label(session.speaker_reviews()[3])
            session.set_meta('speaker_roles', {'화자 1': '면담자', '화자 2': '피면담자'})
            from interview_app.report import generate_report
            import pymupdf
            with pymupdf.open(generate_report(session)) as doc:
                text = ' '.join(' '.join(page.get_text().split()) for page in doc)
                assert '대화 #3 → 피면담자' in text and 'AI 화자 분리 교정' in text
                assert text.count('참고사항') == 1
    finally:
        session.close()
