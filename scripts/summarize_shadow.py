#!/usr/bin/env python
"""D3 shadow-measurement summary (prereg docs/records/2026-10-26-预注册-D3影子测量.md §5-§7; CPU, descriptive;
reads training logs only, never any evaluation output).

  summarize_d3.py [--out DIR] [--methods ProBal,FAMO] [--seeds 0,1,2] [--root RUNS] [--allow-partial]

Per run D3-mms-set1-<method>-s<seed>:
  checks (§5): 80 shadow steps at 50,100,...,4000; ProBal: paired_equals_formal at every shadow step; per-step
  batch/RNG/sampler signatures vs the matching A2 run (reported, not gating the summary)
  metrics (§6), eps = 1e-8, windows of 500 updates (10 shadow steps each):
    e_{l,k}(t) = log(L_pair+eps) - log(L_ind_k+eps)      (= delta_ind - delta_pair)
    N_l(w) = mean e^2,  B_l(w) = mean e
    S_l(w): ProBal = variance of the formal delta_l over all 500 updates of w (feedback.delta);
            both methods also 'shadow-only' = variance of delta_pair_l(t) over the 10 shadow steps of w
    NSR = N / S; centred-sign agreement; Pearson(delta_ind, delta_pair) across the 6 languages
Writes <out>/D3_summary.json, D3_windows.csv, D3_summary.md, D3_nsr.png. Exit 75 if runs are missing
(unless --allow-partial). Exit 1 if a ProBal paired_equals_formal check fails (prereg §5.2: stop and report).
"""
import argparse, csv, hashlib, json, math, os, sys, time
from pathlib import Path

import numpy as np

EPS = 1e-8; STEPS = 4000; EVERY = 50; WIN = 500
SIG = ['batch_trace_sha256', 'before_rng_sha256', 'after_rng_sha256', 'before_sampler_sha256', 'after_sampler_sha256']
GROUPS = ['ces_commonvoice', 'cmn_fleurs', 'nan_commonvoice', 'pol_M-AILABS', 'ron_fleurs', 'spa_voxforge']


def read_rows(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def run_summary(root, method, seed):
    job = f'D3-mms-set1-{method}-s{seed}'; run = root / job
    if not (run / 'result.json').exists():
        return None
    rows = [r for r in read_rows(run / 'updates.jsonl') if r['step'] <= STEPS]
    assert [r['step'] for r in rows] == list(range(1, STEPS + 1)), f'{job}: incomplete log'
    sh = [r for r in rows if 'shadow' in r]
    checks = dict(shadow_steps_ok=[r['step'] for r in sh] == list(range(EVERY, STEPS + 1, EVERY)))
    if method == 'ProBal':
        checks['paired_equals_formal_all'] = all(r['shadow']['paired_equals_formal'] is True for r in sh)
    ref = run.parent / f'A2-mms-set1-{method}-s{seed}' / 'updates.jsonl'
    if ref.exists():
        ra = [r for r in read_rows(ref) if r['step'] <= STEPS]
        mism = [r['step'] for r, q in zip(rows, ra) if any(r.get(k) != q.get(k) for k in SIG)]
        checks['signatures_equal_A2_steps'] = len(rows) - len(mism); checks['first_signature_mismatch'] = mism[0] if mism else None
    Lb = np.array([r['L_before'] for r in sh]); Lp = np.array([r['shadow']['L_after_paired'] for r in sh])
    Li = np.array([r['shadow']['L_after_ind'] for r in sh])                      # (T, K, 6)
    t = np.array([r['step'] for r in sh])
    e = np.log(Lp + EPS)[:, None, :] - np.log(Li + EPS)                           # (T, K, 6)
    d_pair = np.log(Lb + EPS) - np.log(Lp + EPS)                                  # (T, 6)
    d_ind = np.log(Lb + EPS)[:, None, :] - np.log(Li + EPS)                       # (T, K, 6)
    formal = np.array([(r.get('feedback') or {}).get('delta') for r in rows], float)   # (4000, 6), paired for ProBal
    windows = []
    for w in range(STEPS // WIN):
        lo, hi = w * WIN + 1, (w + 1) * WIN
        m = (t >= lo) & (t <= hi)
        N = (e[m] ** 2).mean((0, 1)); B = e[m].mean((0, 1))
        S_shadow = d_pair[m].var(0, ddof=1)
        S_formal = formal[lo - 1:hi].var(0, ddof=1) if method == 'ProBal' else np.full(6, np.nan)
        ci = d_ind[m] - d_ind[m].mean(2, keepdims=True); cp = (d_pair[m] - d_pair[m].mean(1, keepdims=True))[:, None, :]
        agree = float((np.sign(ci) == np.sign(cp)).mean())
        corr = [float(np.corrcoef(d_ind[m][i, k], d_pair[m][i])[0, 1]) for i in range(int(m.sum())) for k in range(Li.shape[1])
                if d_ind[m][i, k].std() > 0 and d_pair[m][i].std() > 0]
        windows.append(dict(window=w, steps=[lo, hi], shadow_steps=int(m.sum()), N=N.tolist(), B=B.tolist(),
                            S_formal=S_formal.tolist(), S_shadow=S_shadow.tolist(),
                            NSR_formal=(N / S_formal).tolist(), NSR_shadow=(N / S_shadow).tolist(),
                            sign_agreement=agree, pearson_mean=float(np.mean(corr)) if corr else None))
    return dict(job=job, method=method, seed=seed, checks=checks, windows=windows,
                log_sha256=hashlib.sha256((run / 'updates.jsonl').read_bytes()).hexdigest(),
                shadow_seconds_total=float(sum(r['shadow']['seconds'] for r in sh)))


def pooled(runs, key):
    out = []
    for w in range(STEPS // WIN):
        v = np.array([x for r in runs for x in r['windows'][w][key]], float)
        v = v[np.isfinite(v)]
        out.append(dict(window=w, median=float(np.median(v)) if len(v) else None, min=float(v.min()) if len(v) else None,
                        max=float(v.max()) if len(v) else None, n=int(len(v))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--root', required=True)
    ap.add_argument('--methods', default='ProBal,FAMO'); ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--allow-partial', action='store_true')
    a = ap.parse_args(); root = Path(a.root); out = Path(a.out)
    runs = {m: [x for x in (run_summary(root, m, int(s)) for s in a.seeds.split(',')) if x] for m in a.methods.split(',')}
    expected = len(a.methods.split(',')) * len(a.seeds.split(','))
    have = sum(len(v) for v in runs.values())
    if have < expected and not a.allow_partial:
        print(f'D3 runs complete: {have}/{expected}; not ready', flush=True); sys.exit(75)
    out.mkdir(parents=True, exist_ok=True)
    stop = [r['job'] for v in runs.values() for r in v if r['checks'].get('paired_equals_formal_all') is False or not r['checks']['shadow_steps_ok']]
    summary = dict(status='STOP_IMPLEMENTATION_CHECK_FAILED' if stop else 'OK', failed_checks=stop, runs_present=have, runs_expected=expected,
                   per_run={r['job']: dict(checks=r['checks'], log_sha256=r['log_sha256'], shadow_seconds_total=r['shadow_seconds_total'])
                            for v in runs.values() for r in v},
                   pooled={m: dict(NSR_formal=pooled(v, 'NSR_formal') if m == 'ProBal' else None, NSR_shadow=pooled(v, 'NSR_shadow'))
                           for m, v in runs.items() if v},
                   sign_agreement={m: [float(np.mean([r['windows'][w]['sign_agreement'] for r in v])) for w in range(STEPS // WIN)]
                                   for m, v in runs.items() if v},
                   groups=GROUPS, eps=EPS, window=WIN, every=EVERY, prereg='docs/records/2026-10-26-预注册-D3影子测量.md',
                   tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    pb = summary['pooled'].get('ProBal', {}).get('NSR_formal')
    if pb:
        above = sum(1 for x in pb if x['median'] is not None and x['median'] > 1); below = sum(1 for x in pb if x['median'] is not None and x['median'] < 1)
        summary['interpretation_row'] = ('row1: >=6 of 8 windows NSR>1' if above >= 6 else 'row2: >=6 of 8 windows NSR<1' if below >= 6 else 'row3: mixed')
        summary['windows_above_1'] = above; summary['windows_below_1'] = below
    (out / 'D3_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    with open(out / 'D3_windows.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['job', 'method', 'seed', 'window', 'group', 'N', 'B', 'S_formal', 'S_shadow', 'NSR_formal', 'NSR_shadow', 'sign_agreement'])
        for v in runs.values():
            for r in v:
                for w in r['windows']:
                    for j, g in enumerate(GROUPS):
                        wr.writerow([r['job'], r['method'], r['seed'], w['window'], g, w['N'][j], w['B'][j], w['S_formal'][j], w['S_shadow'][j],
                                     w['NSR_formal'][j], w['NSR_shadow'][j], w['sign_agreement']])
    def fmt(p, w, key='median'):
        return '—' if not p or p[w][key] is None else f'{p[w][key]:.3g}'

    pool = lambda m, k: (summary['pooled'].get(m) or {}).get(k)
    pf, ps, fs = pool('ProBal', 'NSR_formal'), pool('ProBal', 'NSR_shadow'), pool('FAMO', 'NSR_shadow')
    sa = summary['sign_agreement']
    md = ['# D3 影子测量汇总（自动生成，只描述）', '', f"- 状态：{summary['status']}；run {have}/{expected}",
          f"- 预注册解读行：{summary.get('interpretation_row')}", '',
          '| 窗口（步） | ProBal NSR 中位数（全步信号） | ProBal min–max | ProBal NSR（影子步信号） | FAMO NSR（影子步信号） | 符号一致率 ProBal | 符号一致率 FAMO |',
          '|---|---|---|---|---|---|---|']
    for w in range(STEPS // WIN):
        sp = f"{sa['ProBal'][w]:.3f}" if 'ProBal' in sa else '—'; sf = f"{sa['FAMO'][w]:.3f}" if 'FAMO' in sa else '—'
        md.append(f'| {w * WIN + 1}–{(w + 1) * WIN} | {fmt(pf, w)} | {fmt(pf, w, "min")}–{fmt(pf, w, "max")} | {fmt(ps, w)} | {fmt(fs, w)} | {sp} | {sf} |')
    (out / 'D3_summary.md').write_text('\n'.join(md) + '\n')
    try:
        os.environ.setdefault('MPLCONFIGDIR', str(out / '.mpl'))
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.5)); x = [(w + .5) * WIN for w in range(STEPS // WIN)]
        for m, k, lab in (('ProBal', 'NSR_formal', 'ProBal trajectory'), ('FAMO', 'NSR_shadow', 'FAMO trajectory (shadow-step signal)')):
            p = (summary['pooled'].get(m) or {}).get(k)
            if p:
                ax.plot(x, [q['median'] for q in p], marker='o', label=lab)
                ax.fill_between(x, [q['min'] for q in p], [q['max'] for q in p], alpha=.15)
        ax.axhline(1, color='k', lw=.8, ls='--'); ax.set_yscale('log'); ax.set_xlabel('update'); ax.set_ylabel('noise / signal')
        ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / 'D3_nsr.png', dpi=150); plt.close(fig)
    except Exception as exc:                   # the figure is optional; the JSON/CSV are the record
        print('figure skipped:', repr(exc), flush=True)
    print(summary['status'], summary.get('interpretation_row'), flush=True)
    if stop:
        sys.exit(1)


if __name__ == '__main__':
    main()
