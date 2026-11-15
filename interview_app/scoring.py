from collections import deque
from itertools import combinations_with_replacement
import numpy as np

FEATURE_LABELS = {
    'head_yaw': '고개 좌우 방향 (세부점)', 'head_pitch': '고개 상하 방향 (세부점)',
    'yunet_yaw': '고개 좌우 방향 (부분 검출)', 'yunet_pitch': '고개 상하 방향 (부분 검출)',
    'blink': '눈 감김 계수', 'jaw': '입 벌림 계수', 'brow': '눈썹 움직임 계수',
    'shoulder_tilt': '어깨 기울기', 'torso_x': '상체 중심 위치', 'wrist_distance': '양 손목 간격',
    'hand_motion': '손 위치 변화', 'rms': '음량', 'pitch': '유성 구간 음높이',
}

TRACKING_GAP_SECONDS = .75
ZOOM_LINE_COLOR = '#EA8419'


class FaceTrackingGate:
    """Wait for stable face landmarks after loss or a sampling gap."""
    def __init__(self, *, allow_partial=False):
        self.allow_partial = allow_partial
        self.reset()

    def reset(self):
        self.first_valid = None
        self.last_valid = None
        self.frames = 0

    def update(self, t, quality, vision):
        detected = vision.get('face_landmarks', quality >= .55)
        if self.allow_partial:
            detected = vision.get('face_detected', detected)
        if not detected or quality < .55:
            self.reset()
            return 'missing'
        if self.last_valid is None or t - self.last_valid > TRACKING_GAP_SECONDS:
            self.reset()
            self.first_valid = t
        self.last_valid = t
        self.frames += 1
        if self.frames < 3 or t - self.first_valid < 1.:
            return 'reacquiring'
        return 'tracked'


def unmeasured_intervals(times, missing, period, duration=0., *, origin=0., samples_only=False):
    """Mark unreliable sample spans and gaps without inventing score values."""
    if not len(times):
        if not samples_only and duration > origin:
            return np.array([origin]), np.array([duration])
        return np.empty(0), np.empty(0)
    gaps = np.diff(times)
    # Cover ordinary sample intervals halfway to each adjacent sample.
    half_gaps = np.where((gaps > 0) & (gaps <= TRACKING_GAP_SECONDS), gaps / 2, period / 2)
    left = np.maximum(origin, times - np.r_[period / 2, half_gaps])
    right = times + np.r_[half_gaps, period / 2]
    if not samples_only and missing[0]:
        left[0] = origin
    if not samples_only and missing[-1] and duration > 0 and duration >= times[-1]:
        right[-1] = duration
    intervals = list(zip(left[missing], right[missing]))
    if not samples_only:
        intervals.extend(zip(right[:-1][gaps > TRACKING_GAP_SECONDS], left[1:][gaps > TRACKING_GAP_SECONDS]))
        if not missing[0] and times[0] - origin > TRACKING_GAP_SECONDS:
            intervals.append((origin, left[0]))
        if not missing[-1] and duration - times[-1] > TRACKING_GAP_SECONDS:
            intervals.append((right[-1], duration))
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1] + 1e-9:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return tuple(np.asarray(merged).T) if merged else (np.empty(0), np.empty(0))


def gap_lines(times, values, gaps, center):
    times = np.asarray(times)
    values = np.asarray(values)
    valid = np.isfinite(times) & np.isfinite(values)
    times, values = times[valid], values[valid]
    for start, end in gaps:
        left = int(np.searchsorted(times, start, side='right')) - 1
        right = int(np.searchsorted(times, end))
        if left >= 0 and right < len(times):
            yield times[left], values[left], times[right], values[right], True
        elif left >= 0:
            yield times[left], values[left], end, values[left], False
        elif right < len(times):
            yield start, values[right], times[right], values[right], False
        else:
            yield start, center, end, center, False


def colored_gap_lines(times, values, gaps, zoom_gaps, center):
    from bisect import bisect_right

    zoom_starts, zoom_ends = zoom_gaps
    for (start, end), (left, y0, right, y1, _) in zip(gaps, gap_lines(times, values, gaps, center)):
        if right <= left:
            continue
        cursor = left
        slope = (y1 - y0) / (right - left)
        for index in range(bisect_right(zoom_ends, start), len(zoom_starts)):
            zoom_start, zoom_end = zoom_starts[index], zoom_ends[index]
            if zoom_start >= end:
                break
            # A gap of only zoom samples connects both valid endpoints in orange.
            a = left if zoom_start <= start + 1e-9 else max(left, zoom_start)
            b = right if zoom_end >= end - 1e-9 else min(right, zoom_end)
            if a > cursor:
                yield cursor, y0 + slope * (cursor - left), a, y0 + slope * (a - left), False
            if b > a:
                yield a, y0 + slope * (a - left), b, y0 + slope * (b - left), True
            cursor = max(cursor, b)
        if right > cursor:
            yield cursor, y0 + slope * (cursor - left), right, y1, False


def saved_tracking(samples):
    gate = FaceTrackingGate()
    for row in samples:
        data = row['data']
        state = data.get('tracking')
        if state is None:
            state = gate.update(row['t'], row['quality'], data.get('vision', {}))
        yield state == 'tracked'


class BaselineScorer:
    """Calibrate each feature and pair from jointly observed, stable samples."""
    def __init__(self, seconds=30, min_samples=25, smoothing_seconds=3):
        self.seconds = seconds
        self.min_samples = min_samples
        self.smoothing_seconds = smoothing_seconds
        self.started_at = None
        self.ended_at = None
        self.collecting = True
        self.samples = 0
        self.pending = {}
        self.calibrated = {}
        self.history = deque()
        self.revision = 0
        self.inverse_covariances = {}

    def reset(self):
        self.__init__(self.seconds, self.min_samples, self.smoothing_seconds)

    def observe(self, t, valid):
        if self.started_at is None:
            self.started_at = t
        if not self.calibrated or any((key, key) not in self.calibrated for key in valid):
            self.samples += 1
        for pair in combinations_with_replacement(sorted(valid), 2):
            if pair in self.calibrated:
                continue
            count, mean_a, mean_b, cross = self.pending.get(pair, (0, 0., 0., 0.))
            a, b = valid[pair[0]], valid[pair[1]]
            count += 1
            offset = a - mean_a
            mean_a += offset / count
            mean_b += (b - mean_b) / count
            cross += offset * (b - mean_b)
            if count < self.min_samples or t - self.started_at < self.seconds:
                self.pending[pair] = (count, mean_a, mean_b, cross)
            else:
                self.calibrated[pair] = (mean_a, cross / max(1, count - 1))
                self.pending.pop(pair, None)
                self.revision += 1
        if self.revision:
            self.collecting = False
            if self.ended_at is None:
                self.ended_at = t

    def reference_value(self, feature):
        stats = self.calibrated.get((feature, feature))
        return stats[0] if stats is not None else None

    def matrix(self, keys):
        means = np.array([self.calibrated[(key, key)][0] for key in keys])
        floors = np.array([.0025 if key in ('head_yaw', 'head_pitch', 'yunet_yaw', 'yunet_pitch') else .0004
                           for key in keys])
        cov = np.zeros((len(keys), len(keys)))
        for i, a in enumerate(keys):
            for j, b in enumerate(keys[:i + 1]):
                cov[i, j] = cov[j, i] = self.calibrated.get((b, a), (0., 0.))[1]
        # Pairwise estimates can be inconsistent when valid samples differ by pair.
        scales = np.sqrt(np.diag(cov) + floors)
        correlation = cov / np.outer(scales, scales)
        np.fill_diagonal(correlation, 1.)
        values, directions = np.linalg.eigh(correlation)
        cov = ((directions * np.maximum(.2, values)) @ directions.T) * np.outer(scales, scales)
        return means, cov

    def add(self, t, features, quality):
        valid = {key: float(value) for key, value in features.items()
                 if key in FEATURE_LABELS and value is not None and np.isfinite(value)} if quality >= .55 else {}
        keys = tuple(sorted(key for key in valid if (key, key) in self.calibrated))
        # Both models can calibrate simultaneously. Use one head estimate per axis.
        keys = tuple(key for key in keys if not key.startswith('yunet_') or key.replace('yunet_', 'head_') not in keys)
        revision = self.revision
        result = {'score': None, 'raw': None, 'reason': '측정 불가 / 낮은 품질', 'contributions': {}}
        if keys:
            if keys not in self.inverse_covariances:
                mean, cov = self.matrix(keys)
                self.inverse_covariances[keys] = (mean, np.linalg.inv(cov), np.sqrt(np.diag(cov)))
            mean, precision, deviation = self.inverse_covariances[keys]
            delta = np.array([valid[key] for key in keys]) - mean
            distance = float(np.sqrt(max(0., delta @ precision @ delta) / len(keys)))
            z = np.abs(delta) / deviation
            contributions = {FEATURE_LABELS[key]: round(float(value), 3)
                             for key, value in sorted(zip(keys, z), key=lambda item: item[1], reverse=True)[:4]}
            if self.history and (self.history[-1][2] != keys or t - self.history[-1][0] > TRACKING_GAP_SECONDS):
                self.history.clear()
            self.history.append((t, distance, keys))
            while self.history and self.history[0][0] < t - self.smoothing_seconds:
                self.history.popleft()
            result = {'score': float(np.mean([item[1] for item in self.history])), 'raw': distance,
                      'reason': '개인 기준선 대비 변화', 'contributions': contributions,
                      'score_features': keys, 'baseline_revision': revision}
        else:
            self.history.clear()
            if valid:
                result['reason'] = '측정 항목의 기준선 표본 수집 중'
        if valid:
            self.observe(t, valid)
            if self.revision != revision:
                self.inverse_covariances.clear()
                self.history.clear()
        return result

    def serialize(self):
        result = {'start': self.started_at, 'end': self.ended_at, 'samples': self.samples}
        keys = sorted(a for a, b in self.calibrated if a == b)
        if keys:
            means, cov = self.matrix(keys)
            result.update(keys=keys, mean=means.tolist(), cov=cov.tolist(),
                          method='항목별 유효 표본 및 공동 공분산 / 정규화 마할라노비스 거리')
        return result


SPIKE_NOTE = '급등 후보 ·'


def find_sharp_changes(samples, threshold):
    """Find short, prominent peaks surrounded by measured, tracked frames."""
    for index in range(1, len(samples) - 1):
        before, peak = samples[index - 1:index + 1]
        score, previous = peak['score'], before['score']
        if score is None or previous is None or score < 2 * threshold or score - previous < threshold:
            continue
        if peak['t'] - before['t'] > .25:
            continue
        floor = previous + (score - previous) / 2
        end = peak
        after = None
        for following in samples[index + 1:index + 12]:
            if following['t'] - peak['t'] > .45 or following['t'] - end['t'] > .25:
                break
            if following['score'] is None or following['score'] > score:
                break
            if following['score'] < floor:
                after = following
                break
            end = following
        if after is None:
            continue
        neighbors = (before, peak, end, after)
        if any(row['data'].get('tracking') not in (None, 'tracked') or row['quality'] < .55 for row in neighbors):
            continue
        start_time = (before['t'] + peak['t']) / 2
        end_time = (end['t'] + after['t']) / 2
        if not .05 <= end_time - start_time < .6:
            continue
        regimes = {(row['data'].get('baseline_revision'), tuple(row['data'].get('score_features', ()))) for row in neighbors}
        note = f'{SPIKE_NOTE} 급등 시각 {peak["t"]:.3f}초, 점수 {previous:.2f} → {score:.2f} → {after["score"]:.2f}.'
        if len(regimes) > 1:
            note += ' 측정 항목 또는 기준선 버전 전환이 겹쳤습니다.'
        yield (start_time, end_time, score, peak['data'].get('contributions', {}), note)


def describe_event(details, *, duration=None, note=''):
    if not details:
        return note or '이 구간의 변화에 기여한 측정 항목이 기록되지 않았습니다.'
    ordered = sorted(details, key=details.get, reverse=True)
    names = ['고개가 좌우로 향한 정도' if key.startswith('고개 좌우') else
             '고개가 위아래로 향한 정도' if key.startswith('고개 상하') else
             '화면 안에서의 상체 중심 위치' if key == '상체 중심 위치' else key
             for key in ordered]
    measured = f'{duration:.2f}초간 ' if duration is not None else ''
    description = f'{measured}{names[0]}의 기준선 대비 편차가 가장 컸습니다({details[ordered[0]]:.2f}).' 
    if len(names) > 1:
        description += ' 함께 변한 항목은 ' + ', '.join(f'{name}({details[key]:.2f})' for name, key in zip(names[1:], ordered[1:])) + '입니다.'
    if any('부분 검출' in key for key in ordered):
        description += ' 고개 방향은 부분 검출 기준점으로 추정했습니다.'
    return f'{note} {description}'.strip()


class EventDetector:
    def __init__(self, threshold=2.5, duration=.6, cooldown=1.5):
        self.threshold, self.duration, self.cooldown = threshold, duration, cooldown
        self.active = None
        self.last_end = -1e9

    def add(self, t, score, details):
        if score is None:
            return self.flush(t)
        if score >= self.threshold:
            if self.active is None and t - self.last_end >= self.cooldown:
                self.active = {'start': t, 'end': t, 'peak': score, 'details': details}
            if self.active:
                self.active['end'] = t
                if score >= self.active['peak']:
                    self.active['peak'], self.active['details'] = score, details
        elif self.active and score < self.threshold * .8:
            return self.flush(t)
        return None

    def flush(self, t):
        event, self.active = self.active, None
        if event and event['end'] - event['start'] >= self.duration:
            self.last_end = t
            return event
        return None
