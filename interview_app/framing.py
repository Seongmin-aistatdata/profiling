"""Identify proportional changes in visible facial landmarks over a short interval."""
from collections import deque
import math

import cv2
import numpy as np


PAIR_START, PAIR_END = np.triu_indices(5, k=1)
ZOOM_WINDOW = 1.4
ABRUPT_SCALE = math.log(1.14)
SUSTAINED_SCALE = math.log(1.09)
ACTIVE_STEP = math.log(1.0045)


class BackgroundPointTracker:
    """Track one corner outside the subject on a small grayscale frame."""

    def __init__(self):
        self.gray = None
        self.point = None
        self.track_id = 0
        self.next_search = -math.inf
        self.overlay = ()

    def update(self, t, frame, bounds, transform, subject_points):
        height, width = frame.shape[:2]
        factor = min(1., 224 / max(width, height))
        small = cv2.resize(frame, (max(1, round(width * factor)), max(1, round(height * factor))),
                           interpolation=cv2.INTER_AREA) if factor < 1. else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        old, self.gray = self.gray, gray
        point = None
        excluded = self.subject_rect(bounds, subject_points, w, h)
        if old is not None and old.shape == gray.shape and self.point is not None:
            point = self.follow(old, gray, self.point, transform)
            if point is not None and not self.usable(point, excluded, w, h):
                point = None
        if point is None and t >= self.next_search:
            self.next_search = t + .25
            if min(w, h) >= 24:
                mask = np.zeros_like(gray)
                margin = max(5, int(w * .07))
                vertical = max(5, int(h * .10))
                mask[vertical:h - vertical, margin:w - margin] = 255
                # Keep the point away from the optical center.
                mask[:, int(w * .38):int(w * .62)] = 0
                if excluded is not None:
                    x0, y0, x1 = excluded
                    mask[y0:, x0:x1] = 0
                corner = cv2.goodFeaturesToTrack(gray, 1, .025, 5, mask=mask)
                if corner is not None:
                    point = corner[0, 0]
                    self.track_id += 1
        self.point = point
        self.overlay = ()
        if point is None:
            return None
        x, y = map(float, point)
        self.overlay = ((x / w, y / h, 'background'),)
        # The face landmarks use the image width for both coordinates.
        return self.track_id, np.array((x / w, y / w))

    @staticmethod
    def subject_rect(bounds, subject_points, width, height):
        if bounds is None:
            return None
        x, y, w, h = bounds
        left, right = x - .65 * w, x + 1.65 * w
        for px, _, kind in subject_points:
            if kind in ('body', 'hand') and math.isfinite(px):
                left = min(left, px - .05)
                right = max(right, px + .05)
        return (max(0, int(left * width)),
                max(0, int((y - .35 * h) * height)),
                min(width, int(right * width)))

    @staticmethod
    def usable(point, excluded, width, height):
        x, y = point
        return (3 <= x < width - 3 and 3 <= y < height - 3
                and (excluded is None or y < excluded[1] or not excluded[0] <= x < excluded[2]))

    @staticmethod
    def follow(old, gray, point, transform):
        if np.array_equal(old, gray):
            return point
        if transform is not None:
            scale, offset = transform
            # LK assumes similar patches. Rescale only this small patch for a strong zoom.
            if abs(math.log(scale)) >= ABRUPT_SCALE:
                match = BackgroundPointTracker.match_zoom_patch(old, gray, point, scale, offset)
                if match is not None:
                    return match
        position = np.asarray(point, dtype=np.float32).reshape(1, 1, 2)
        moved, status, error = cv2.calcOpticalFlowPyrLK(old, gray, position, None, winSize=(17, 17), maxLevel=2)
        if moved is not None and status[0, 0] and error[0, 0] < 18.:
            return moved[0, 0]
        return None

    @staticmethod
    def match_zoom_patch(old, gray, point, scale, offset):
        h, w = gray.shape
        size = max(7, int(round(15 * scale)) | 1)
        if size >= min(w, h, 47):
            return None
        patch = cv2.getRectSubPix(old, (15, 15), tuple(map(float, point)))
        patch = cv2.resize(patch, (size, size))
        x, y = np.rint(scale * point + w * offset).astype(int)
        if not 0 <= x < w or not 0 <= y < h:
            return None
        radius = size // 2 + max(9, int(w * .055))
        left, top = max(0, x - radius), max(0, y - radius)
        area = gray[top:min(h, y + radius + 1), left:min(w, x + radius + 1)]
        if min(area.shape) < size:
            return None
        _, score, _, (px, py) = cv2.minMaxLoc(cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED))
        if score >= .72:
            return np.array((left + px + size // 2, top + py + size // 2), dtype=np.float32)
        return None


class LandmarkZoomFilter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.landmark_history = deque()
        self.background_tracker = BackgroundPointTracker()
        self.frame_time = None
        self.zoom_direction = 0
        self.last_zoom_at = -math.inf
        self.position_offset = 0.
        self.last_position = None
        self.needs_position_anchor = False

    def analyze(self, t, frame, landmarks, bounds, subject_points=()):
        previous = self.landmark_history[-1] if self.landmark_history else None
        transform = None
        if previous is not None and previous[0] == self.frame_time and t - previous[0] <= ZOOM_WINDOW:
            match = self.face_change(previous[1], landmarks)
            if match is not None and abs(match[0]) >= ABRUPT_SCALE:
                transform = match[1:]
        self.frame_time = t
        point = self.background_tracker.update(t, frame, bounds, transform, subject_points)
        return self.update(t, landmarks, point), self.background_tracker.overlay

    def update(self, t, landmarks, background):
        history = self.landmark_history
        while history and t - history[0][0] > ZOOM_WINDOW:
            history.popleft()
        if not landmarks:
            return False
        step, step_confirmed = self.recent_change(reversed(history), landmarks, background)
        active = t - self.last_zoom_at <= .20
        zoom = step is not None and step_confirmed and (
            abs(step) >= ABRUPT_SCALE or active and self.zoom_direction * step >= ACTIVE_STEP
        )
        if not zoom and step is not None and abs(step) >= ACTIVE_STEP:
            change, confirmed = self.recent_change(history, landmarks, background)
            zoom = confirmed and abs(change) >= SUSTAINED_SCALE and change * step > 0
        if zoom:
            self.needs_position_anchor = True
            self.zoom_direction = 1 if step > 0 else -1
            self.last_zoom_at = t
            history.clear()
        history.append((t, landmarks, background))
        return bool(zoom)

    @classmethod
    def recent_change(cls, history, landmarks, background):
        for _, before, old_point in history:
            if background is None or old_point is None or old_point[0] != background[0]:
                continue
            match = cls.face_change(before, landmarks)
            if match is not None:
                change, scale, offset = match
                return change, cls.background_agrees(old_point, background, scale, offset)
        return None, False

    @classmethod
    def face_change(cls, before, after):
        for model in ('mesh', 'yunet'):
            if model in before and model in after:
                change = cls.scale_change(before[model], after[model])
                if change is not None:
                    scale = math.exp(change)
                    offsets = after[model] - scale * before[model]
                    return change, scale, np.median(offsets[np.isfinite(offsets).all(axis=1)], axis=0)
        return None

    @staticmethod
    def background_agrees(before, after, scale, offset):
        if before is None or after is None or before[0] != after[0]:
            return False
        observed = after[1] - before[1]
        expected = scale * before[1] + offset - before[1]
        motion = float(np.linalg.norm(observed))
        predicted = float(np.linalg.norm(expected))
        minimum = .0004 if abs(scale - 1.) < .025 else .0012
        return (motion >= minimum and predicted >= minimum
                and observed @ expected >= .72 * motion * predicted
                and np.linalg.norm(observed - expected) <= max(.004, .45 * predicted))

    def align_position(self, features, reference):
        position = features.get('torso_x')
        if position is None or not math.isfinite(position):
            return features
        if self.needs_position_anchor:
            origin = reference if reference is not None else self.last_position
            self.position_offset = position - origin if origin is not None else 0.
            self.needs_position_anchor = False
        self.last_position = position - self.position_offset
        return {**features, 'torso_x': self.last_position} if self.position_offset else features

    @staticmethod
    def scale_change(before, after):
        # Pairs span the face in multiple directions. Translation and head roll
        # preserve these distances, while a zoom changes them together.
        old = np.linalg.norm(before[PAIR_START] - before[PAIR_END], axis=1)
        new = np.linalg.norm(after[PAIR_START] - after[PAIR_END], axis=1)
        usable = (old >= .009) & (new >= .009) & np.isfinite(old) & np.isfinite(new)
        if usable.sum() < 6:
            return None
        changes = np.log(new[usable] / old[usable])
        middle = float(np.median(changes))
        return middle if np.mean(np.abs(changes - middle) <= .10) >= .8 else None
