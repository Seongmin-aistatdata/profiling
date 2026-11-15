"""Video feature import and time-interval evaluation. Never assumes deception == behavior change."""
import argparse
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def extract(video,output,fps=8):
    import cv2
    from interview_app.vision import VisionAnalyzer
    analyzer=VisionAnalyzer();cap=cv2.VideoCapture(str(video));source_fps=cap.get(cv2.CAP_PROP_FPS) or 25
    step=max(1,round(source_fps/fps));index=0
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    try:
        with output.open('w',encoding='utf-8') as file:
            while True:
                ok,frame=cap.read()
                if not ok:break
                if index%step==0:
                    features,quality,_=analyzer.analyze(frame)
                    file.write(json.dumps({'time':index/source_fps,'quality':quality,'features':features},ensure_ascii=False)+'\n')
                index+=1
    finally:cap.release();analyzer.close()

def evaluate(predicted,truth,tolerance=1):
    with open(predicted,encoding='utf-8-sig',newline='') as f:pred=list(csv.DictReader(f))
    with open(truth,encoding='utf-8-sig',newline='') as f:gold=list(csv.DictReader(f))
    matched=set();tp=0
    for p in pred:
        for i,g in enumerate(gold):
            if i not in matched and float(p['end'])+tolerance>=float(g['start']) and float(p['start'])-tolerance<=float(g['end']):
                matched.add(i);tp+=1;break
    precision=tp/len(pred) if pred else 0;recall=tp/len(gold) if gold else 0
    return {'predicted_intervals':len(pred),'reference_intervals':len(gold),'matched':tp,'precision':precision,'recall':recall,
            'f1':2*precision*recall/(precision+recall) if precision+recall else 0,'tolerance_seconds':tolerance,
            'definition':'one-to-one temporal overlap; not a deception classification metric'}

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    e=sub.add_parser('extract');e.add_argument('video');e.add_argument('output');e.add_argument('--fps',type=int,default=8)
    v=sub.add_parser('evaluate');v.add_argument('predicted');v.add_argument('reference');v.add_argument('--tolerance',type=float,default=1)
    c=sub.add_parser('catalog')
    args=p.parse_args()
    if args.command=='extract':extract(args.video,args.output,args.fps)
    elif args.command=='evaluate':print(json.dumps(evaluate(args.predicted,args.reference,args.tolerance),indent=2))
    else:print((Path(__file__).resolve().parents[1]/'datasets'/'catalog.json').read_text(encoding='utf-8'))
if __name__=='__main__':main()
