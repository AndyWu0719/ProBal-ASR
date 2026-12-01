"""Learning-rate schedule of the model optimizer, read from the run configuration (key `lr_schedule`).

The value is a list of segments, each `{"until": <last update of the segment>, "kind": "const", "value": v}` or
`{"until": u, "kind": "linear", "from": a, "to": b}`. Segments follow one another from update 1; a linear segment
starting at update s interpolates `a + (t - s) / (u - s) * (b - a)`, so it reaches `b` at update `u`. After the last segment
the last value is held. See configs/toy/hparams_toy.json for a toy example; no recommended values are provided.
"""
import math

VERSION = 'stage06c_ssl_stage_transfer_v1'
_SEGMENTS = None


def parse_schedule(spec):
    if not isinstance(spec, list) or not spec:
        raise ValueError('lr_schedule must be a non-empty list of segments (see configs/toy/hparams_toy.json)')
    segments, start = [], 1
    for seg in spec:
        if not isinstance(seg, dict):
            raise ValueError('Each lr_schedule segment must be an object')
        until, kind = seg.get('until'), seg.get('kind')
        if type(until) is not int or until < start:
            raise ValueError('lr_schedule: "until" must be an integer larger than the end of the previous segment')
        if kind == 'const':
            first = last = seg.get('value')
        elif kind == 'linear':
            if until <= start:
                raise ValueError('lr_schedule: a linear segment needs at least two updates')
            first, last = seg.get('from'), seg.get('to')
        else:
            raise ValueError('lr_schedule: "kind" must be "const" or "linear"')
        for value in (first, last):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('lr_schedule: learning rates must be positive finite numbers')
        segments.append((start, until, kind, float(first), float(last)))
        start = until + 1
    return segments


def configure_schedule(spec):
    global _SEGMENTS
    _SEGMENTS = parse_schedule(spec)


def lr_at(t):
    if _SEGMENTS is None:
        raise RuntimeError('The learning-rate schedule is not configured (config key lr_schedule)')
    if t < 1:
        raise ValueError('Schedule requires a positive update')
    for first_update, last_update, kind, a, b in _SEGMENTS:
        if t <= last_update:
            return a if kind == 'const' else a + (t - first_update) / (last_update - first_update) * (b - a)
    return _SEGMENTS[-1][4]
