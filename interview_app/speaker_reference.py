"""Compare single-speaker Sherpa intervals with manually labelled reference audio."""
from collections import Counter, defaultdict, deque
from bisect import bisect_left, bisect_right
import math

import numpy as np

MIN_REFERENCE_SECONDS = 1.2
MIN_MATCH_SECONDS = .75
MIN_SIMILARITY = .55
MIN_MARGIN = .12
OVERLAP = object()


def embedding_for(extractor, audio, rate):
    if audio.size < rate * MIN_MATCH_SECONDS or not np.isfinite(audio).all():
        return None
    if float(np.sqrt(np.mean(audio ** 2))) < .002:
        return None
    stream = extractor.create_stream()
    stream.accept_waveform(rate, np.ascontiguousarray(audio, dtype=np.float32))
    stream.input_finished()
    if not extractor.is_ready(stream):
        return None
    vector = np.asarray(extractor.compute(stream), dtype=np.float32)
    magnitude = np.linalg.norm(vector)
    if not np.isfinite(magnitude) or magnitude <= 0:
        return None
    return vector / magnitude


def reference_models(extractor, audio, rate, references):
    profiles = defaultdict(list)
    used = []
    for item in references:
        start, end = item['start'], item['end']
        if end - start + 1e-6 < MIN_REFERENCE_SECONDS:
            continue
        left, right = int(round(start * rate)), int(round(end * rate))
        if not 0 <= left < right <= len(audio):
            continue
        vector = embedding_for(extractor, audio[left:right], rate)
        if vector is not None:
            profiles[item['role']].append(vector)
            used.append(item)
    return {label: np.stack(vectors) for label, vectors in profiles.items()}, used


def vote(embedding, profiles):
    if embedding is None or not profiles:
        return None, 0.
    scores = sorted(((float(np.max(vectors @ embedding)), label) for label, vectors in profiles.items()),
                    reverse=True)
    best, label = scores[0]
    if best < MIN_SIMILARITY or (len(scores) > 1 and best - scores[1][0] < MIN_MARGIN):
        return None, best
    return label, min(max(best, -1.), 1.)


def acoustic_ranges(turns):
    changes = defaultdict(Counter)
    for start, end, cluster, _ in turns:
        changes[start][cluster] += 1
        changes[end][cluster] -= 1
    active = Counter()
    last = None
    ranges = []
    for t, change in sorted(changes.items()):
        if last is not None and t > last and active:
            cluster = OVERLAP if len(active) > 1 else next(iter(active))
            if ranges and ranges[-1][1] == last and ranges[-1][2] == cluster:
                ranges[-1] = ranges[-1][0], t, cluster
            else:
                ranges.append((last, t, cluster))
        active.update(change)
        active = +active
        last = t
    return ranges


def label_turns(extractor, audio, rate, turns, profiles, rows, progress=None, *, group_roles, allow_numbered):
    boundaries = sorted({row[key] for row in rows for key in ('start', 'end')})
    windows = []
    for start, end, cluster in acoustic_ranges(turns):
        if cluster == OVERLAP:
            windows.append((start, end, OVERLAP))
            continue
        begin = bisect_left(boundaries, start + MIN_MATCH_SECONDS)
        finish = bisect_right(boundaries, end - MIN_MATCH_SECONDS)
        cuts = [start]
        for point in boundaries[begin:finish]:
            if point - cuts[-1] >= MIN_MATCH_SECONDS:
                cuts.append(point)
        cuts.append(end)
        for left, right in zip(cuts, cuts[1:]):
            pieces = max(1, math.ceil((right - left) / 5.))
            points = np.linspace(left, right, pieces + 1)
            windows.extend((float(a), float(b), cluster) for a, b in zip(points, points[1:]))

    groups = defaultdict(deque)
    for turn in sorted(turns, key=lambda turn: turn[0]):
        groups[turn[2]].append(turn)
    names = {}
    labelled = []
    for index, (start, end, cluster) in enumerate(windows, 1):
        if cluster is OVERLAP:
            labelled.append((start, end, OVERLAP, 0.))
        else:
            clip = audio[round(start * rate):round(end * rate)]
            vector = embedding_for(extractor, clip, rate) if profiles else None
            label, score = vote(vector, profiles)
            if label is not None or score >= MIN_SIMILARITY:
                # Similar scores for two known roles remain ambiguous.
                labelled.append((start, end, label, score))
            elif not allow_numbered and cluster not in group_roles:
                labelled.append((start, end, None, score))
            else:
                name = group_roles.get(cluster)
                if name is None:
                    name = names.setdefault(cluster, f'화자 {len(names) + 1}')
                spans = groups[cluster]
                while spans and spans[0][1] <= start:
                    spans.popleft()
                for left, right, _, confidence in spans:
                    if left >= end:
                        break
                    if right > start:
                        labelled.append((max(start, left), min(end, right), name, confidence))
        if progress and (index == 1 or index == len(windows) or index % 12 == 0):
            progress('기준 음성 비교', index, len(windows))
    return labelled
