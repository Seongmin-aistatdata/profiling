from pathlib import Path
import cv2
import numpy as np
from .config import MODEL_DIR, MODEL_URLS

class VisionAnalyzer:
    def __init__(self, model_dir=MODEL_DIR):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        self.mp = mp
        self.nodes = []
        self.status_info = {}
        self.face_bounds = None
        model_dir = Path(model_dir)
        missing = [n for n in MODEL_URLS if not (model_dir / n).exists()]
        if missing:
            raise FileNotFoundError('영상 모델을 준비하세요: ' + ', '.join(missing))
        base = lambda name: python.BaseOptions(model_asset_path=str(model_dir / name))
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=base('face_landmarker.task'), num_faces=1, output_face_blendshapes=True,
            min_face_detection_confidence=.35, min_face_presence_confidence=.35))
        self.nodes.append(self.face)
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=base('pose_landmarker_lite.task'), num_poses=1,
            min_pose_detection_confidence=.6, min_pose_presence_confidence=.6))
        self.nodes.append(self.pose)
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=base('hand_landmarker.task'), num_hands=2,
            min_hand_detection_confidence=.6, min_hand_presence_confidence=.6))
        self.nodes.append(self.hands)
        self.previous_hands = None
        detector_path=model_dir/'face_detection_yunet_2023mar.onnx'
        self.face_detector=cv2.FaceDetectorYN.create(str(detector_path),'',(320,320),.8) if detector_path.exists() else None
        self.model_names = ('MediaPipe Face Landmarker', 'MediaPipe Pose Landmarker Lite', 'MediaPipe Hand Landmarker')
        if self.face_detector is not None:
            self.model_names = ('OpenCV YuNet 2023mar', *self.model_names)

    def detect_face(self, rgb, bgr):
        h, w = rgb.shape[:2]
        detected=None;geometry=None
        self.face_bounds = None
        self.zoom_landmarks = {}
        if self.face_detector and min(h,w)>=32:
            self.face_detector.setInputSize((w,h));_,boxes=self.face_detector.detect(bgr)
            if boxes is not None:
                detected=max(boxes,key=lambda row:row[2]*row[3]);geometry=detected[4:14].reshape(5,2).astype(float)
                bx, by, bw, bh = detected[:4]
                self.face_bounds = (bx / w, by / h, bw / w, bh / h)
        if detected is not None:
            bx,by,bw,bh=detected[:4];pad=.25
            left=max(0,int(bx-pad*bw));top=max(0,int(by-pad*bh));right=min(w,int(bx+bw+pad*bw));bottom=min(h,int(by+bh+pad*bh))
            patch=np.ascontiguousarray(rgb[top:bottom,left:right]);ox,oy=left,top
        else:patch=rgb;ox,oy=0,0
        candidates=[(patch,None)]
        if geometry is not None:
            eyes=sorted(geometry[:2],key=lambda p:p[0]);angle=float(np.degrees(np.arctan2(eyes[1][1]-eyes[0][1],eyes[1][0]-eyes[0][0])))
            if abs(angle)>8:
                matrix=cv2.getRotationMatrix2D((patch.shape[1]/2,patch.shape[0]/2),angle,1)
                rotated=cv2.warpAffine(patch,matrix,patch.shape[1::-1],borderMode=cv2.BORDER_REPLICATE)
                candidates.append((rotated,cv2.invertAffineTransform(matrix)))
        face=None;coordinates=None
        for candidate,inverse in candidates:
            image=self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=np.ascontiguousarray(candidate))
            result=self.face.detect(image)
            if result.face_landmarks:
                face=result;coordinates=np.array([[p.x*candidate.shape[1],p.y*candidate.shape[0]] for p in result.face_landmarks[0]])
                if inverse is not None:coordinates=np.c_[coordinates,np.ones(len(coordinates))]@inverse.T
                coordinates[:,0]+=ox;coordinates[:,1]+=oy;break
        features = {}
        points = []
        if geometry is not None:
            self.zoom_landmarks['yunet'] = geometry / w
            span = max(float(np.linalg.norm(geometry[0] - geometry[1])), 12)
            center = geometry[:2].mean(axis=0)
            features['yunet_yaw'] = float((geometry[2, 0] - center[0]) / span)
            features['yunet_pitch'] = float((geometry[2, 1] - center[1]) / span)
        # Keep scored head geometry in the landmark coordinate system even
        # when YuNet only provides the crop for a subset of frames.
        if coordinates is not None:
            self.zoom_landmarks['mesh'] = coordinates[[33, 263, 1, 152, 10]] / w
            geometry=np.array([(coordinates[33]+coordinates[133])/2,(coordinates[263]+coordinates[362])/2,coordinates[1],coordinates[61],coordinates[291]])
        if coordinates is not None:
            if self.face_bounds is None:
                lo = coordinates.min(axis=0) / (w, h)
                hi = coordinates.max(axis=0) / (w, h)
                self.face_bounds = (*lo, *(hi - lo))
            eyes=geometry[:2];span=max(float(np.linalg.norm(eyes[0]-eyes[1])),12)
            center=eyes.mean(axis=0);features['head_yaw']=float((geometry[2,0]-center[0])/span);features['head_pitch']=float((geometry[2,1]-center[1])/span)
        if coordinates is not None:
            points.extend((coordinates[i, 0] / w, coordinates[i, 1] / h, 'face')
                          for i in (1, 33, 133, 362, 263, 61, 291, 152, 10))
        elif geometry is not None:
            points.extend((x / w, y / h, 'face') for x, y in geometry)
        if face is not None:
            blend={b.category_name:b.score for b in face.face_blendshapes[0]} if face.face_blendshapes else {}
            if blend:
                features.update(blink=(blend.get('eyeBlinkLeft',0)+blend.get('eyeBlinkRight',0))/2,jaw=blend.get('jawOpen',0),brow=blend.get('browInnerUp',0))
        quality=1.0 if face is not None else .7 if geometry is not None else 0.0
        self.status_info={'face_detected':geometry is not None,'face_landmarks':face is not None,
            'method':'YuNet+MediaPipe' if detected is not None else 'MediaPipe','message':
            '얼굴·표정 특징 검출' if face is not None else '얼굴 위치 검출 · 고개 특징 측정 가능' if geometry is not None else '얼굴 미검출 · 영상 영역이나 피면담자의 위치를 확인하세요.'}
        return features, quality, points

    def analyze(self, frame):
        # Bound inference size while retaining the original preview / snapshots.
        h, w = frame.shape[:2]
        bgr = cv2.resize(frame, (960, round(h * 960 / w))) if w > 960 else frame
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        features, quality, points = self.detect_face(rgb, bgr)
        if self.face_bounds is None:
            self.previous_hands = None
            return features, quality, points
        pose = self.pose.detect(image)
        wrists = []
        if pose.pose_landmarks:
            joints = pose.pose_landmarks[0]
            visible = lambda i: joints[i].visibility >= .6 and joints[i].presence >= .6
            x, y, width, height = self.face_bounds
            if not (visible(0) and x <= joints[0].x <= x + width and y <= joints[0].y <= y + height):
                joints = None
        else:
            joints = None
        if joints is not None:
            points.extend((joints[i].x, joints[i].y, 'body')
                          for i in (11, 12, 13, 14, 15, 16) if visible(i))
            wrists = [(joints[i].x, joints[i].y) for i in (15, 16) if visible(i)]
            if visible(11) and visible(12):
                l, r = joints[11], joints[12]
                span = max(np.hypot(l.x-r.x, l.y-r.y), .03)
                features['shoulder_tilt'] = float((l.y-r.y) / span)
                features['torso_x'] = float((l.x+r.x) / 2)
                if visible(15) and visible(16):
                    a, b = joints[15], joints[16]
                    features['wrist_distance'] = float(np.hypot(a.x-b.x, a.y-b.y) / span)
        centers = []
        hands = self.hands.detect(image).hand_landmarks if wrists else ()
        for hand in hands:
            if any(np.hypot(hand[0].x - x, hand[0].y - y) <= .08 for x, y in wrists):
                points.extend((point.x, point.y, 'hand') for point in hand)
                centers.append([hand[0].x, hand[0].y])
        if centers:
            centers = np.array(sorted(centers))
            if self.previous_hands is not None and centers.shape == self.previous_hands.shape:
                features['hand_motion'] = float(np.linalg.norm(centers - self.previous_hands, axis=1).mean())
            self.previous_hands = centers
        else:
            self.previous_hands = None
        return features, quality, points

    def close(self):
        for node in self.nodes:
            node.close()
