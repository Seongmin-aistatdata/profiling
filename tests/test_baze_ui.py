"""Selected-model persistence and the real Qt worker -> automatic PDF flow.

The SDK uses a mock transport only. No account key or external call is used.
"""
import json
import time
import httpx
import pymupdf
from PySide6.QtWidgets import QApplication, QDialog
from PySide6.QtCore import QThread,Signal
from interview_app import app as ui
from interview_app import baze
from interview_app.demo import create_demo

KEY='test-baze-ui-not-a-real-key'

def spin(app,done):
    deadline=time.monotonic()+15
    while not done() and time.monotonic()<deadline:
        app.processEvents();time.sleep(.01)
    app.processEvents()
    assert done(),'Qt worker did not complete'

def test_model_change_restart_removed_model_and_manual_pdf(monkeypatch,tmp_path):
    qt=QApplication.instance() or QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    monkeypatch.setattr(ui,'ROOT',tmp_path)
    monkeypatch.setattr(ui,'devices',lambda:[])
    ids=['gemini-3.5-flash','gpt-6.1-sol','claude-sonnet-5'];sent=[]
    def handler(request):
        assert request.headers['authorization']=='Bearer '+KEY
        if request.url.path.endswith('/models/'):
            return httpx.Response(200,json={'data':[{'id':ident,'type':'llm'} for ident in ids]})
        if request.url.path.endswith('/credits/'):
            return httpx.Response(200,json={'object':'credit_balance','monthly_allocated':{'remaining':100},
                'org_granted':{'remaining':0},'purchased':{'remaining':0},'total':{'remaining':100}})
        assert request.url.path.endswith('/chat/completions/')
        body=json.loads(request.content);sent.append(body['model']);data=json.loads(body['messages'][1]['content'])
        draft={'observations':[{'text':'합성 테스트: 해당 화자가 귀가 후 통화했다고 진술했습니다.',
            'transcript_ids':[data['transcript'][1]['id']],'event_ids':[]}],
            'followup_questions':[],'limitations':['실제 분석 응답이 아닌 합성 검증 자료입니다.'],
            'profiler_opinion':{'summary':{'text':'합성 테스트 검토의견입니다.','transcript_ids':[data['transcript'][1]['id']],'event_ids':[]},
                'investigative_significance':{'text':'원문 대조 대상입니다.','transcript_ids':[data['transcript'][1]['id']],'event_ids':[]},'recommendations':[]}}
        return httpx.Response(200,json={'id':'mock-ui','object':'chat.completion','created':1,'model':body['model'],
            'choices':[{'index':0,'finish_reason':'stop','message':{'role':'assistant','content':json.dumps(draft)}}],
            'usage':{'prompt_tokens':20,'completion_tokens':30,'total_tokens':50}})
    real_client=baze.BazeClient
    monkeypatch.setattr(baze,'BazeClient',lambda:real_client(KEY,httpx.MockTransport(handler)))
    folder=create_demo(tmp_path/'demo');window=ui.MainWindow(folder)
    assert window.tabs.tabText(0) == '시간대별 전사'
    assert window.transcript_table.columnCount() == 2
    assert window.session.rows('transcript')[1]['text'] in window.transcript_table.item(1,1).text()
    window.navigate_transcript('first')
    assert window.transcript_table.currentRow() == 0
    assert window.transcript_table.item(1, 0).text().startswith('대화 #2')
    dialog=ui.BazeSettingsDialog(window)
    spin(qt,lambda:dialog.worker is not None and not dialog.worker.isRunning())
    assert window.ai_model_id=='gpt-6.1-sol'
    dialog.models.setCurrentIndex(dialog.models.findData('claude-sonnet-5'))
    assert json.loads((tmp_path/'settings.local.json').read_text())['ai_model_id']=='claude-sonnet-5'
    dialog.reject();window.close()

    window=ui.MainWindow(folder)
    assert window.ai_model_id=='claude-sonnet-5'
    dialog=ui.BazeSettingsDialog(window)
    spin(qt,lambda:dialog.worker is not None and not dialog.worker.isRunning())
    assert dialog.models.currentData()=='claude-sonnet-5'
    def consented_exec(self):
        self.consent.setChecked(True)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(ui.AIReportDialog,'exec',consented_exec)
    dialog.reject();window.tick();window.gpt_button.click()
    assert not window.gpt_button.isEnabled() and window.gpt_button.text()=='AI 의견 작성 중…'
    assert window.tabs.currentWidget() is window.gpt_box
    spin(qt,lambda:not window.ai_writing)
    assert window.report_worker is None
    monkeypatch.setattr(window, 'choose_report_output', lambda: folder/'면담 검토.pdf')
    window.report_button.click()
    spin(qt,lambda:window.report_worker is not None and not window.report_worker.isRunning())
    assert sent==['claude-sonnet-5'] and window.advanced.succeeded
    record=window.session.meta()['ai_draft']
    assert record['requested_model']=='claude-sonnet-5' and record['provider']=='BAZE Gateway'
    assert (folder/record['archive']).exists()
    with pymupdf.open(folder/'면담 검토.pdf') as pdf:text='\n'.join(page.get_text() for page in pdf)
    assert 'BAZE Gateway 면담 검토 초안' in text and '대화 #2' in text and '분석결과 (요약)' in text and '종합 의견' in text
    assert '합성 테스트' in window.gpt_box.toPlainText()
    assert window.gpt_button.isEnabled() and window.gpt_button.text()=='AI 검토의견 작성'
    assert KEY not in json.dumps(record) and KEY not in (tmp_path/'settings.local.json').read_text()
    assert all(KEY not in row['message'] for row in window.session.rows('log'))

    # A successful AI result must survive a subsequent PDF save failure.
    from interview_app import report
    from interview_app.report_files import ReportSaveError
    messages=[]
    monkeypatch.setattr(ui.QMessageBox,'warning',lambda parent,title,text:messages.append(text))
    def denied_report(session, **kwargs):raise ReportSaveError('보고서 폴더에 저장할 수 없습니다.')
    monkeypatch.setattr(report,'generate_report',denied_report)
    previous_worker=window.report_worker;window.gpt_button.click()
    spin(qt,lambda:not window.ai_writing)
    assert window.report_worker is previous_worker
    window.report_button.click()
    spin(qt,lambda:window.report_worker is not previous_worker and not window.report_worker.isRunning())
    assert len(sent)==2 and window.advanced.succeeded
    assert window.session.meta()['ai_draft']['archive']!=record['archive']
    assert 'AI 의견은 저장되어 있습니다' in messages[-1]
    assert window.gpt_button.isEnabled() and not window.ai_writing
    assert '합성 테스트' in window.gpt_box.toPlainText()

    ids[:]=['gemini-3.5-flash']
    dialog=ui.BazeSettingsDialog(window)
    spin(qt,lambda:dialog.worker is not None and not dialog.worker.isRunning())
    assert window.ai_model_id=='gemini-3.5-flash' and '변경했습니다' in dialog.message.text()
    assert json.loads((tmp_path/'settings.local.json').read_text())['ai_model_id']=='gemini-3.5-flash'
    dialog.reject();window.close();qt.processEvents()


def test_ai_dialog_counts_actual_payload_and_checks_limit(monkeypatch, tmp_path):
    import json
    from interview_app.gpt_report import build_input

    qt = QApplication.instance() or QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    monkeypatch.setattr(ui, 'ROOT', tmp_path)
    monkeypatch.setattr(ui, 'devices', lambda: [])
    window = ui.MainWindow(create_demo(tmp_path / 'session'))
    dialog = ui.AIReportDialog(window.duration, 'test-model', window)
    try:
        count = len(json.dumps(build_input(window.session, 0., float(window.duration)), ensure_ascii=False))
        dialog.char_limit.setText('10')
        dialog.consent.setChecked(True)
        dialog.update_char_count()
        assert f'현재 입력 {count:,}자' in dialog.char_count.text()
        assert not dialog.proceed.isEnabled()
        dialog.char_limit.setText(str(count))
        dialog.update_char_count()
        assert dialog.proceed.isEnabled() and dialog.input_limit() == count
    finally:
        dialog.reject()
        window.close()
        qt.processEvents()


def test_ai_button_failure_cancel_and_missing_model_are_visible(monkeypatch,tmp_path):
    qt=QApplication.instance() or QApplication([]);qt.setQuitOnLastWindowClosed(False)
    monkeypatch.setattr(ui,'ROOT',tmp_path);monkeypatch.setattr(ui,'devices',lambda:[])
    messages=[]
    monkeypatch.setattr(ui.QMessageBox,'information',lambda parent,title,text:messages.append(text))
    window=ui.MainWindow(create_demo(tmp_path/'session'));window.show_ai_settings=lambda **kwargs:None
    window.tick();window.gpt_button.click()
    assert '사용 가능한 AI 모델이 확인되지' in messages[-1]
    assert window.advanced is None
    window.ai_models=[{'id':'mock-model'}];window.ai_model_id='mock-model';window.ai_balance={'allowed':True}
    monkeypatch.setattr(ui.AIReportDialog,'exec',lambda self:QDialog.DialogCode.Rejected)
    window.gpt_button.click()
    assert '취소' in window.status_label.text() and window.advanced is None
    def consent(self):self.consent.setChecked(True);return QDialog.DialogCode.Accepted
    monkeypatch.setattr(ui.AIReportDialog,'exec',consent)
    class FailedWorker(QThread):
        status=Signal(str);failed=Signal(str)
        def __init__(self,*args):super().__init__();self.succeeded=False
        def run(self):self.failed.emit('기관 지급 크레딧이 부족합니다.')
    monkeypatch.setattr(ui,'BazeReportWorker',FailedWorker)
    window.gpt_button.click()
    assert not window.gpt_button.isEnabled()
    spin(qt,lambda:not window.ai_writing)
    assert '크레딧이 부족' in messages[-1]
    assert window.gpt_button.isEnabled() and window.report_worker is None
    assert 'AI 의견 작성 중단' in window.status_label.text()
    window.close();qt.processEvents()
