"""Unchanged historical text, audio metadata and overlap helpers."""
import argparse
from collections import Counter, defaultdict
import csv
import datetime
import hashlib
import itertools
import json
from pathlib import Path
import re
import string
import sys
import unicodedata
def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
def recipe_normalize(text):
    return re.sub(r'\[[^()]*\]', '', text).translate(str.maketrans('', '', string.punctuation)).upper()
def research_normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())
def audio_record(path):
    import numpy as np
    import soundfile as sf
    try:
        samples, sr = sf.read(path, dtype='float32', always_2d=True)
        if not np.isfinite(samples).all():
            raise ValueError('Nonfinite audio samples')
        return dict(original_sample_rate=sr, duration=len(samples) / sr, num_samples=len(samples), channels=samples.shape[1], audio_readable=True, audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    except Exception as exc:
        return dict(original_sample_rate=None, duration=None, num_samples=None, channels=None, audio_readable=False, audio_error=f'{type(exc).__name__}: {exc}', audio_sha256=None)
def distribution(values):
    import numpy as np
    values = [x for x in values if x is not None]
    if not values:
        return dict(min=None, p25=None, median=None, p75=None, p95=None, max=None)
    return dict(zip(['min', 'p25', 'median', 'p75', 'p95', 'max'], map(float, np.percentile(values, [0, 25, 50, 75, 95, 100]))))
def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['split'], row['group_id'])].append(row)
    result = []
    for (split, group), items in sorted(groups.items()):
        ids = [x['utt_id'] for x in items]
        result.append(dict(split=split, group_id=group, samples=len(items), duration_seconds=sum(x['duration'] or 0 for x in items), duration_hours=sum(x['duration'] or 0 for x in items) / 3600, duration_distribution=distribution([x['duration'] for x in items]), character_length_distribution=distribution([len(x['normalized_text']) for x in items]), empty_transcripts=sum(not x['raw_text'].strip() for x in items), empty_normalized_transcripts=sum(not x['normalized_text'].strip() for x in items), audio_unreadable=sum(not x['audio_readable'] for x in items), duplicate_ids=len(ids)-len(set(ids)), known_speakers=len({x['speaker_id'] for x in items if x['speaker_id']}), missing_speaker_ids=sum(x['speaker_id'] is None for x in items), missing_prompt_ids=sum(x['prompt_id'] is None for x in items), sample_rates=dict(Counter(x['original_sample_rate'] for x in items))))
    return result
def overlaps(rows):
    """Exact IDs/source/audio/normalized text, separately; text overlap is not audio leakage."""
    result = {}
    for field in ['utt_id', 'audio_path', 'audio_sha256', 'source_id', 'split_source_key', 'speaker_id', 'prompt_id', 'normalized_text']:
        by_split = defaultdict(set)
        for row in rows:
            if row.get(field):
                by_split[row['split']].add(row[field])
        comparisons = []
        for a, b in itertools.combinations(sorted(by_split), 2):
            shared = by_split[a] & by_split[b]
            comparisons.append(dict(split_a=a, split_b=b, unique_overlap=len(shared), examples=sorted(shared)[:10]))
        result[field] = comparisons
    return result
def write_protocol(directory, rows):
    rows = sorted(rows, key=lambda r:(r['split'], r['group_id'], r['utt_id']))
    write_jsonl(directory/'all.jsonl', rows)
    for split in sorted({r['split'] for r in rows}):
        write_jsonl(directory/f'{split}.jsonl', [r for r in rows if r['split']==split])
    stats = summarize(rows)
    dump(directory/'statistics.json', stats)
    dump(directory/'integrity.json', {'total_records':len(rows), 'unreadable_count':sum(not r['audio_readable'] for r in rows), 'cross_split_overlap':overlaps(rows), 'verification_python':sys.executable, 'verification_utc':datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')})
    with (directory/'statistics.csv').open('w') as out:
        fields = ['split','group_id','samples','duration_seconds','duration_hours','empty_transcripts','audio_unreadable','duplicate_ids','known_speakers','missing_speaker_ids','missing_prompt_ids']
        writer=csv.DictWriter(out,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(stats)
    return stats
def split_source_key(dataset, source):
    # Conservative filename-prefix blocks preserve related source clips together.
    # These are declared source proxies, never labeled verified speaker identities.
    if dataset == 'M-AILABS' and re.fullmatch(r'.+_f[0-9]+', source):
        return 'book_chapter_prefix:' + source.rsplit('_f', 1)[0]
    if dataset == 'voxforge':
        match = re.match(r'(.+-[0-9]{8})-', source)
        if match:
            return 'submitter_date_prefix:' + match.group(1)
    return 'original_clip:' + source
