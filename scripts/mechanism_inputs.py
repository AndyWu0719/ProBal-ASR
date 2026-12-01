"""Derive NI and SW settings from locally generated training trajectories."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

GROUPS = ['ces_commonvoice','cmn_fleurs','nan_commonvoice','pol_M-AILABS','ron_fleurs','spa_voxforge']
NOISE_NAMESPACE = 'probal_h20/mech_noise/v1'
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()

def noise_schedule(D3):
    """Variance of the realization term on the ProBal-ASR trajectory, per 500-update window and group: mean over the three D3 ProBal-ASR
    runs (MMS-Set1, seeds 0-2) of N - B^2, with N = mean e^2 and B = mean e over the window's 10 readings x K=4 draws,
    e = log(L_pair + eps) - log(L_ind + eps) = delta_ind - delta_pair (tools/summarize_d3.py). The offset B is removed: the noise is zero-mean."""
    import csv
    rows = [r for r in csv.DictReader(open(D3)) if r['method'] == 'ProBal']
    cell = {}
    for r in rows:
        cell.setdefault((int(r['window']), r['group']), []).append(float(r['N']) - float(r['B']) ** 2)
    windows = sorted({w for w, _ in cell})
    assert {r["job"] for r in rows} == {f"D3-mms-set1-ProBal-s{s}" for s in (0, 1, 2)}
    assert windows == list(range(8)) and all(len(cell[(w, g)]) == 3 for w in windows for g in GROUPS), 'D3 ProBal rows incomplete'
    variance = [[statistics.mean(cell[(w, g)]) for g in GROUPS] for w in windows]
    assert all(v >= 0 for row in variance for v in row)
    return dict(version='mech_noise_v1', namespace=NOISE_NAMESPACE, window=500, groups=GROUPS, variance=variance,
                source=dict(file=str(D3), sha256=sha(D3), runs=sorted({r['job'] for r in rows}),
                            rule='mean over the D3 ProBal-ASR runs (seeds 0-2) of N - B^2 per (window, group); window w = updates 500w+1 .. 500(w+1)'))

def static_weights(A2):
    """ProBal-ASR's mean effective coefficient a over all 4,000 updates of the five A2 MMS-Set1 seeds (canonical group order)."""
    per_seed, files = [], {}
    for s in range(5):
        p = A2 / f'A2-mms-set1-ProBal-s{s}/updates.jsonl'
        acc, n = [0.] * 6, 0
        with open(p) as f:
            for line in f:
                a = json.loads(line)['a']; acc = [x + y for x, y in zip(acc, a)]; n += 1
        assert n == 4000
        per_seed.append([x / n for x in acc]); files[str(p)] = sha(p)
    w = [statistics.mean(v[j] for v in per_seed) for j in range(6)]
    total = sum(w); w = [x / total for x in w]
    w[-1] = 1. - sum(w[:-1])
    assert abs(sum(w) - 1) < 1e-12 and all(x > 0 for x in w)
    return dict(groups=GROUPS, static_q=w, per_seed_mean_a=per_seed, files_sha256=files,
                rule='mean over updates 1-4000 and A2 ProBal-ASR seeds 0-4 of the logged coefficient a (sums to one per update), renormalized',
                hardest_two_share=w[1] + w[2])

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--shadow-windows', type=Path)
    inputs.add_argument('--paired-run-root', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.shadow_windows:
        settings = {'feedback_noise': noise_schedule(args.shadow_windows)}
    else:
        settings = {'static_q': static_weights(args.paired_run_root)['static_q']}
    with args.output.open('x') as out:
        json.dump(settings, out, indent=2)
