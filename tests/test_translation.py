"""Gateway translation preserves source records and refuses mismatched IDs."""
import json
import httpx
import pytest
from interview_app.baze import BazeClient,BazeError,DEFAULT_MODEL
from interview_app.storage import Session
from interview_app.workers import BazeTranslationWorker

ROWS=[{'id':4,'text':'When did you start working there?'}]
KEY='mock-translation-key-not-real'

def transport(items,sent,purchased=0):
    def handler(request):
        if request.url.path.endswith('/models/'):
            return httpx.Response(200,json={'data':[{'id':DEFAULT_MODEL,'type':'llm'}]})
        if request.url.path.endswith('/credits/'):
            return httpx.Response(200,json={'object':'credit_balance','monthly_allocated':{'remaining':100},
                'org_granted':{'remaining':0},'purchased':{'remaining':purchased},'total':{'remaining':100+purchased}})
        body=json.loads(request.content);sent.append(body)
        return httpx.Response(200,json={'id':'mock-translation','object':'chat.completion','created':1,'model':DEFAULT_MODEL,
            'choices':[{'index':0,'finish_reason':'stop','message':{'role':'assistant','content':json.dumps({'translations':items})}}]})
    return httpx.MockTransport(handler)

def test_translation_uses_selected_model_and_only_sends_original_segments():
    sent=[]
    with BazeClient(KEY,transport([{'id':4,'text':'그곳에서 언제부터 일하셨나요?'}],sent)) as client:
        result=client.translate_rows(ROWS,DEFAULT_MODEL,allocated_use_confirmed=True,send_confirmed=True)
    assert result['translations']=={4:'그곳에서 언제부터 일하셨나요?'}
    assert sent[0]['model']==DEFAULT_MODEL
    assert json.loads(sent[0]['messages'][1]['content'])=={'target_language':'ko','segments':ROWS}
    assert sent[0]['response_format']['json_schema']['strict'] is True
    assert KEY not in json.dumps(result)

@pytest.mark.parametrize('items', [[],[{'id':999,'text':'번역'}],
    [{'id':4,'text':'번역'},{'id':4,'text':'중복'}],[{'id':4,'text':''}]])
def test_incomplete_or_invented_translation_never_becomes_a_result(items):
    with BazeClient(KEY,transport(items,[])) as client:
        with pytest.raises(BazeError) as error:
            client.translate_rows(ROWS,DEFAULT_MODEL,allocated_use_confirmed=True,send_confirmed=True)
    assert error.value.code=='invalid_translation'

def test_purchased_credit_balance_blocks_translation_before_post():
    sent=[]
    with BazeClient(KEY,transport([],sent,purchased=1)) as client:
        with pytest.raises(BazeError) as error:
            client.translate_rows(ROWS,DEFAULT_MODEL,allocated_use_confirmed=True,send_confirmed=True)
    assert error.value.code=='purchased_credits_present' and not sent

def test_consent_required_before_any_translation_request():
    with BazeClient(KEY,httpx.MockTransport(lambda r:pytest.fail('Consent not given'))) as client:
        with pytest.raises(BazeError,match='외부 전송'):client.translate_rows(ROWS,DEFAULT_MODEL)

def test_worker_retains_original_and_skips_concurrent_manual_correction(monkeypatch,tmp_path):
    from interview_app import baze
    session=Session(tmp_path/'session',True)
    first=session.utterance(0,3,'Original one.',speaker='기존 역할')
    second=session.utterance(3,6,'Original two.')
    rows=session.rows('transcript')
    class FakeClient:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def translate_rows(self,batch,model,**kwargs):
            session.edit_utterance(second,'미지정','Manually corrected two.','직접 교정한 번역')
            return {'translations':{first:'첫 문장 번역',second:'덮어쓰면 안 되는 번역'},'model':model,'usage':{}}
    monkeypatch.setattr(baze,'BazeClient',FakeClient)
    worker=BazeTranslationWorker(session,rows,DEFAULT_MODEL);worker.run()
    saved=session.rows('transcript')
    assert worker.succeeded
    assert saved[0]['text']==saved[0]['original']=='Original one.'
    assert saved[0]['speaker']=='기존 역할' and saved[0]['translation']=='첫 문장 번역'
    assert saved[1]['text']=='Manually corrected two.' and saved[1]['translation']=='직접 교정한 번역'
    assert len(session.rows('edits'))==2
    session.close()
