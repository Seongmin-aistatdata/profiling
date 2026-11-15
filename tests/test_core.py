import csv
import time
import numpy as np
import pytest
from interview_app.scoring import BaselineScorer,EventDetector,FaceTrackingGate
from interview_app.storage import Session
from interview_app.capture import SessionClock
from interview_app.config import parse_timestamp
from tools.datasets import evaluate

def test_singular_baseline_missing_quality_and_real_change():
    scorer=BaselineScorer(seconds=2,min_samples=10,smoothing_seconds=.1)
    features={'head_yaw':.0,'head_pitch':.1,'blink':.05,'jaw':.02}
    for t in np.arange(0,2.2,.1):scorer.add(float(t),features,1)
    assert not scorer.collecting
    stable=scorer.add(2.3,features,1)
    assert np.isfinite(stable['score']) and stable['score']<.01
    missing=scorer.add(2.4,features,0)
    assert missing['score'] is None
    changed=scorer.add(2.5,{**features,'head_yaw':.5},1)
    assert changed['score']>2.5
    partial=scorer.add(2.7,{'head_yaw':0},1)
    assert partial['score'] == 0
    before = changed['baseline_revision']
    for t in np.arange(3., 4., .1):
        stable = scorer.add(float(t), {'head_yaw': 0., 'torso_x': .9}, 1.)
        assert 'torso_x' not in stable['score_features']
    combined = scorer.add(4.1, {'head_yaw': 0., 'torso_x': .9}, 1.)
    assert combined['score_features'] == ('head_yaw', 'torso_x')
    assert combined['baseline_revision'] > before and combined['score'] < .001

def test_events_require_duration_and_quality_gap_splits():
    detector=EventDetector(threshold=2.5,duration=2,cooldown=0)
    assert detector.add(0,4,{}) is None
    assert detector.add(.3,None,{}) is None
    for t in [1,2,3]:assert detector.add(t,4,{'head':4}) is None
    event=detector.add(3.5,None,{})
    assert event['start']==1 and event['end']==3


def test_partial_reacquisition_and_sampling_gap_restart_stabilization():
    gate = FaceTrackingGate()
    for t in (0., .25, .5, .75, 1.):
        state = gate.update(t, 1., {'face_landmarks': True})
    assert state == 'tracked'
    assert gate.update(1.125, 0., {'face_landmarks': False}) == 'missing'
    assert gate.update(1.25, .7, {'face_landmarks': False}) == 'missing'
    assert gate.update(1.375, 1., {'face_landmarks': True}) == 'reacquiring'
    assert gate.update(1.625, 1., {'face_landmarks': True}) == 'reacquiring'
    assert gate.update(1.875, 1., {'face_landmarks': True}) == 'reacquiring'
    assert gate.update(2.375, 1., {'face_landmarks': True}) == 'tracked'
    assert gate.update(4., 1., {'face_landmarks': True}) == 'reacquiring'

def test_zoom_tracks_cumulative_scale_changes_and_resumes_on_a_stable_frame():
    from interview_app.framing import LandmarkZoomFilter

    original = np.array([[.31, .27], [.44, .26], [.39, .33], [.38, .43], [.37, .19]])
    center = original.mean(axis=0)
    detector = LandmarkZoomFilter()
    background = np.array([.12, .15])

    def point(scale):
        return (1, center + (background - center) * scale)

    assert not detector.update(0., {'mesh': original}, point(1.))
    scale = 1.
    zoom_out = []
    for index in range(1, 51):
        scale = .62 ** (index / 50)
        points = center + (original - center) * scale
        zoom_out.append(detector.update(index / 10, {'mesh': points}, point(scale)))
    assert any(zoom_out[:16]) and all(zoom_out[-10:])
    assert not detector.update(5.1, {'mesh': points}, point(scale))
    assert not detector.update(5.2, {'mesh': points + [.2, 0.]}, point(scale))
    detector.update(5.3, {'mesh': points}, point(scale))
    zoom_in = []
    for index in range(1, 51):
        scale = .62 ** (1 - index / 50)
        points = center + (original - center) * scale
        zoom_in.append(detector.update(5.3 + index / 10, {'mesh': points}, point(scale)))
    assert any(zoom_in[:16]) and all(zoom_in[-10:])


def test_background_evidence_ignores_head_only_motion_and_tracks_one_point():
    import cv2
    from interview_app.framing import LandmarkZoomFilter

    height, width = 144, 224
    frame = np.full((height, width, 3), 30, dtype=np.uint8)
    cv2.rectangle(frame, (42, 35), (49, 55), (235, 235, 235), -1)
    cv2.rectangle(frame, (44, 49), (52, 57), (235, 235, 235), -1)
    center = np.array([.50, .34])
    face = np.array([[.42, .25], [.58, .25], [.52, .31], [.50, .41], [.50, .16]])
    bounds = (.39, .23, .22, .42)
    scale = 1.35
    enlarged = center + (face - center) * scale
    matrix = cv2.getRotationMatrix2D(tuple(center * width), 0, scale)
    zoomed = cv2.warpAffine(frame, matrix, (width, height))
    detector = LandmarkZoomFilter()

    zoom, overlay = detector.analyze(0., frame, {'mesh': face}, bounds)
    assert not zoom and len(overlay) == 1 and overlay[0][2] == 'background'
    assert not detector.analyze(.125, frame, {'mesh': enlarged}, bounds)[0]
    assert not detector.analyze(.25, frame, {'mesh': face}, bounds)[0]

    zoom, overlay = detector.analyze(.375, zoomed, {'mesh': enlarged}, bounds)
    assert zoom and len(overlay) == 1
    assert not detector.analyze(.5, zoomed, {'mesh': enlarged}, bounds)[0]
    assert detector.analyze(.625, frame, {'mesh': face}, bounds)[0]

    detector.reset()
    assert not detector.update(0., {'mesh': face}, (1, np.array([.25, .22])))
    assert not detector.update(.125, {'mesh': enlarged}, (2, np.array([.16, .17])))


def test_capture_reanchors_after_zoom_and_keeps_measuring_movement(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from interview_app import workers

    original = np.zeros((180, 288, 3), dtype=np.uint8)
    moving = np.full_like(original, 235)
    zoomed = np.full_like(original, 90)
    reframed = np.full_like(original, 100)
    skewed = np.full_like(original, 130)
    face = np.array([[.31, .27], [.44, .26], [.39, .33], [.38, .43], [.37, .19]])
    scale, offset = 1.45, np.array([-.225, -.12])
    estimates = {
        id(original): (face, .3),
        id(moving): (face + [.28, .03], .58),
        id(zoomed): (face * scale + offset, .3 * scale + offset[0]),
        id(reframed): (face * scale + offset + [.3, 0.], .88),
        id(skewed): (face * [.62, 1.] + [.20, 0.], .3),
    }
    frames = [original] * 10 + [moving] * 4 + [
        original, zoomed, zoomed, reframed, original, original, skewed, original,
    ]
    elapsed = 0.
    clock = SimpleNamespace(paused=False, elapsed=lambda: elapsed)
    session = Session(tmp_path / 'capture')
    analyzer = SimpleNamespace(previous_hands=None, status_info={'face_detected': True, 'face_landmarks': True},
                               close=lambda: None)

    def analyze(frame):
        landmarks, torso_x = estimates[id(frame)]
        analyzer.zoom_landmarks = {'mesh': landmarks}
        return {'torso_x': torso_x, 'hand_motion': .7 if frame is reframed else .02,
                'head_yaw': .40 if frame is skewed else .10}, 1., []

    analyzer.analyze = analyze
    worker = workers.CaptureWorker(session, clock, {}, 200, 1, 2.5, analyzer=analyzer)
    worker.scorer = BaselineScorer(seconds=1., min_samples=3, smoothing_seconds=.1)
    background = np.array([.16, .15])
    locations = {id(zoomed): background * scale + offset,
                 id(reframed): background * scale + offset + [.3, 0.]}

    def follow(t, frame, bounds, transform, subject_points):
        return 1, locations.get(id(frame), background)

    worker.zoom_filter.background_tracker.update = follow
    source = SimpleNamespace(name='test', fallback_reason='', close=lambda: None)
    iterator = iter(frames)

    def grab():
        nonlocal elapsed
        elapsed += .25
        frame = next(iterator, None)
        if frame is None:
            worker.stop()
        return frame

    source.grab = grab
    monkeypatch.setattr(workers, 'open_capture', lambda *args, **kwargs: source)
    try:
        worker.run()
        rows = session.rows('samples')
        assert rows[9]['score'] == pytest.approx(0.)
        assert all(row['data']['tracking'] == 'tracked' and row['score'] > 2.5 for row in rows[10:14])
        assert [i for i, row in enumerate(rows) if row['data']['tracking'] == 'zoom'] == [15, 18]
        assert all(rows[i]['score'] is None and rows[i]['quality'] == 0. for i in (15, 18))
        assert all(rows[i]['score'] == pytest.approx(0.) for i in (16, 19, 21))
        assert rows[17]['score'] > 2.5 and rows[20]['score'] > 2.5
        assert rows[16]['data']['features']['torso_x'] == pytest.approx(.3)
        assert rows[17]['data']['features']['torso_x'] == pytest.approx(.97)
        assert all(rows[i]['data']['score_features'] == ['hand_motion', 'head_yaw', 'torso_x']
                   for i in (16, 17, 19, 20, 21))
        events = session.rows('events')
        assert events and all(event['end'] <= rows[13]['t'] for event in events)
        assert len(session.meta()['baseline_history']) == 1
    finally:
        session.close()



def test_session_roundtrip_and_edit_audit(tmp_path):
    s=Session.new(tmp_path,{'name':'시험 면담'})
    s.sample(1,None,0,{'features':{}})
    row=s.utterance(1,2,'Original')
    s.edit_utterance(row,'수사관','Corrected','번역')
    s.export();folder=s.folder;s.close()
    s=Session(folder)
    assert s.rows('samples')[0]['score'] is None
    assert s.rows('transcript')[0]['original']=='Original'
    assert s.rows('transcript')[0]['text']=='Corrected'
    assert len(s.rows('edits'))==1
    assert (folder/'transcript.csv').exists()
    s.close()

def test_audio_packet_clock_ignores_callback_jitter_keeps_real_gaps():
    from interview_app.audio import AudioPacketClock
    clock = AudioPacketClock()
    assert clock.position(1., 0, 10., .02, False) == (1., True)
    assert clock.position(1.6, 0, 10.02, .02, False) == (1.02, False)
    start, split = clock.position(1.8, 0, 10.34, .02, True)
    assert start == pytest.approx(1.34) and split
    assert clock.position(2., 1, 99., .02, False) == (2., True)
    start, split = clock.position(2.8, 1, None, .02, False)
    assert start == pytest.approx(2.02) and not split


def test_audio_chunk_commit_does_not_duplicate_on_retry(tmp_path):
    session = Session(tmp_path / 'audio_session')
    lines = [(1., 2., 'test', [(1.1, 1.8, ' test')])]
    session.save_chunk_transcript('first.wav', lines)
    session.save_chunk_transcript('silence.wav', [])
    import sqlite3
    with pytest.raises(sqlite3.IntegrityError):
        session.save_chunk_transcript('first.wav', lines)
    assert session.transcribed_chunks() == {'first.wav', 'silence.wav'}
    assert len(session.rows('transcript')) == len(session.word_timings()) == 1
    session.close()


def test_clock_pause_does_not_advance_session_time():
    clock=SessionClock();clock.pause();before=clock.elapsed();time.sleep(.02)
    assert clock.elapsed()==before
    clock.resume();time.sleep(.01)
    assert clock.elapsed()>before

@pytest.mark.parametrize('value,expected',[('01:02:03',3723),('20:12',1212),('12.5',12.5)])
def test_time_mapping(value,expected):assert parse_timestamp(value)==expected

@pytest.mark.parametrize('value',['00:99','99:99','nan','-1','1:2:3:4'])
def test_invalid_time(value):
    with pytest.raises(ValueError):parse_timestamp(value)

def test_evaluation_prevents_multiple_predictions_counting_as_one_truth(tmp_path):
    pred=tmp_path/'p.csv';gold=tmp_path/'g.csv'
    pred.write_text('start,end\n1,3\n2,4\n',encoding='utf-8');gold.write_text('start,end\n1,4\n',encoding='utf-8')
    result=evaluate(pred,gold,0)
    assert result['matched']==1 and result['precision']==.5 and result['recall']==1
