"""Synthetic demonstration session."""
from pathlib import Path
import cv2
import numpy as np
from .config import ROOT
from .storage import Session

def create_demo(root=None):
    root=Path(root or ROOT/'output'/'demo_session')
    # Reuse QA data instead of inserting duplicate rows every launch.
    if (root/'session.sqlite3').exists():return root
    s=Session(root,True,{'name':'검증용 합성 데모 · 실제 면담 결과 아님','source':'합성 데모',
        'demo':True,'status':'demo','duration':180,'threshold':2.5,'fps':8,'whisper':'base','language':'en','device':'cpu',
        'baseline':{'start':0,'end':30,'samples':240,'method':'검증용 합성 데이터'},'app_version':'1.0.0'})
    for t in np.arange(0,180,.5):
        score=None if t<30 else float(.8+.12*np.sin(t/8)+3.1*np.exp(-((t-92)/8)**2))
        quality=0 if 140<t<145 else 1
        if not quality:score=None
        s.sample(float(t),score,quality,{'features':{},'contributions':{'고개 좌우 방향':2.7,'어깨 기울기':2.1}})
    for t in range(0,180,5):
        frame=np.full((480,800,3),(44,32,22),np.uint8)
        cv2.rectangle(frame,(235,50),(570,450),(100,90,70),2)
        cv2.circle(frame,(400,160),65,(190,185,170),2)
        cv2.line(frame,(400,225),(400,370),(120,190,100),3)
        cv2.line(frame,(270,270),(530,270),(120,190,100),3)
        cv2.putText(frame,'SYNTHETIC QA DATA - NOT A REAL INTERVIEW',(80,35),cv2.FONT_HERSHEY_SIMPLEX,.55,(230,220,200),1)
        cv2.putText(frame,f'Capture time {t:03}s',(30,455),cv2.FONT_HERSHEY_SIMPLEX,.7,(230,220,200),1)
        cv2.imwrite(str(root/'frames'/f'frame_{t:010.3f}.jpg'),frame)
    s.event(84,102,3.9,{'고개 좌우 방향':2.7,'어깨 기울기':2.1},'frames/frame_000100.000.jpg')
    s.utterance(82,86,'Could you describe what happened that evening?','수사관','그날 저녁에 있었던 일을 설명해 주시겠습니까?')
    s.utterance(89,98,'I arrived home and then made a phone call.','피면담자','집에 도착한 다음 전화를 걸었습니다.')
    s.utterance(105,110,'Please clarify the time of that call.','수사관','그 전화의 시간을 확인해 주세요.')
    s.write('INSERT INTO bookmarks(t,label,note) VALUES (?,?,?)',(82,'질문','검증용 질문 북마크'))
    s.log(140,'검증용 측정 누락 구간: 140 - 145초');s.set_meta('status','demo');s.export();s.close()
    return root
