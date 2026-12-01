#!/usr/bin/env python
"""ProBal-ASR statistics (design 02 §6; prereg 2026-10-26 §10). CPU only, numpy/scipy, reads only.

  stats_probal.py --spec SPEC.json --out OUT.json [--resamples 10000] [--seed 20261026]

Unit of analysis: within one cell (set, encoder) and one seed, the paired difference
Delta = CER_comparator - CER_reference (positive = the reference, normally ProBal, is better), for
MCER (mean of per-language CERs), WCER (worst language) and PCER (pooled). Per-language CER =
100 * sum(E) / sum(N) from the scorer's integer files (E = S + D + I).

Hierarchical paired bootstrap (B resamples, fixed seed): resample the cell's seeds with replacement;
for every drawn seed, resample utterances with replacement within each language, with the SAME indices
for both methods (same evaluation utterances); Delta_b = mean over drawn seeds. 95% percentile CI.
Across cells: Wilcoxon signed-rank on cell-mean Deltas (exact; one-sided 'reference better' and
two-sided), per-seed win/loss counts, and Holm over the declared hypothesis family.
"Clearly" (prereg 2026-10-25 §3): at least 4 of 5 seeds (all of n<5) favour the same side and the CI
excludes 0.

SPEC: {"name", "profile": "E2", "split": "dev", "eval_name": "eval", "reference": "ProBal",
       "cells": [{"cell": "mms-set1", "runs": {"<method>": {"<seed>": "<run dir | integers csv[.gz]>"}}}],
       "comparisons": [["ProBal", "FAMO"], ...]            (reference, comparator); default: reference vs all
       "family": [["ProBal", "FAMO", "macro_cer", "greater"], ...]   Holm family over cell-level Wilcoxon}
A run dir resolves to <run>/<eval_name>/<split>/score/<profile>_integers.csv.
"""
import argparse, csv, gzip, hashlib, io, json, math, sys, time
from pathlib import Path

import numpy as np

METRICS = ('macro_cer', 'worst_cer', 'pooled_cer')
TOOL_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def integers_path(ref, spec):
    p = Path(ref)
    if p.name.endswith('.csv') or p.name.endswith('.csv.gz'):
        return p
    return p / spec.get('eval_name', 'eval') / spec['split'] / 'score' / f"{spec['profile']}_integers.csv"


def load_integers(path):
    path = Path(path)
    raw = gzip.open(path, 'rt', encoding='utf-8', newline='') if path.name.endswith('.gz') else open(path, encoding='utf-8', newline='')
    with raw as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        S, D, I, N, E = (int(r[k]) for k in ('S', 'D', 'I', 'N', 'E'))
        if E != S + D + I or N < 0:
            raise ValueError(f'{path}: inconsistent integers for {r["utt_id"]}')
        if r['utt_id'] in out:
            raise ValueError(f'{path}: duplicate utterance {r["utt_id"]}')
        out[r['utt_id']] = (r['group_id'], N, E)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=out)


def metrics_from(groups, N, E):
    """groups: sorted list of group names; N, E: per-group sums (arrays, last axis = group)."""
    cer = 100.0 * E / N
    return dict(macro_cer=cer.mean(axis=-1), worst_cer=cer.max(axis=-1), pooled_cer=100.0 * E.sum(axis=-1) / N.sum(axis=-1)), cer


def run_metrics(data):
    groups = sorted({g for g, _, _ in data['rows'].values()})
    N = np.array([sum(n for g2, n, _ in data['rows'].values() if g2 == g) for g in groups], dtype=float)
    E = np.array([sum(e for g2, _, e in data['rows'].values() if g2 == g) for g in groups], dtype=float)
    m, cer = metrics_from(groups, N, E)
    worst = groups[int(np.argmax(cer))]
    return dict(**{k: float(v) for k, v in m.items()}, worst_group=worst, groups={g: float(c) for g, c in zip(groups, cer)},
                utterances=len(data['rows']))


class Cell:
    """Aligned per-seed arrays for every method of one cell (same utterances, same references)."""
    def __init__(self, name, runs, spec):
        self.name = name; self.methods = sorted(runs); self.data = {}; self.inputs = {}
        seeds = None
        for m in self.methods:
            s = sorted(runs[m], key=int)
            seeds = s if seeds is None else seeds
            if s != seeds:
                raise ValueError(f'{name}: method {m} has seeds {s}, expected {seeds}')
        self.seeds = seeds
        for seed in seeds:
            loaded = {m: load_integers(integers_path(runs[m][seed], spec)) for m in self.methods}
            ref = loaded[self.methods[0]]['rows']
            utts = sorted(ref, key=lambda u: (ref[u][0], u))
            groups = sorted({ref[u][0] for u in utts})
            for m, d in loaded.items():
                if set(d['rows']) != set(ref):
                    raise ValueError(f'{name} seed {seed}: {m} evaluated a different utterance set')
                for u in utts:
                    if d['rows'][u][0] != ref[u][0] or d['rows'][u][1] != ref[u][1]:
                        raise ValueError(f'{name} seed {seed}: {m} differs in group/reference length for {u}')
                self.inputs[(m, seed)] = dict(path=d['path'], sha256=d['sha256'])
            gidx = np.array([groups.index(ref[u][0]) for u in utts])
            starts = np.searchsorted(gidx, np.arange(len(groups)))
            sizes = np.diff(np.append(starts, len(utts)))
            self.data[seed] = dict(groups=groups, starts=starts, sizes=sizes, gidx=gidx,
                                   N=np.array([ref[u][1] for u in utts], dtype=float),
                                   E={m: np.array([loaded[m]['rows'][u][2] for u in utts], dtype=float) for m in self.methods})

    def point(self, method, seed):
        d = self.data[seed]
        N = np.add.reduceat(d['N'], d['starts']); E = np.add.reduceat(d['E'][method], d['starts'])
        return {k: float(v) for k, v in metrics_from(d['groups'], N, E)[0].items()}

    def bootstrap(self, B, rng):
        """Returns {method: {metric: array(B)}} of the per-draw mean over drawn seeds (common draws for all methods)."""
        n = len(self.seeds); out = {m: {k: np.zeros(B) for k in METRICS} for m in self.methods}
        for b in range(B):
            drawn = rng.integers(0, n, n); acc = {m: {k: 0.0 for k in METRICS} for m in self.methods}
            for i in drawn:
                d = self.data[self.seeds[i]]
                u = rng.random(len(d['N']))
                idx = d['starts'][d['gidx']] + (u * d['sizes'][d['gidx']]).astype(np.int64)
                N = np.add.reduceat(d['N'][idx], d['starts'])
                for m in self.methods:
                    E = np.add.reduceat(d['E'][m][idx], d['starts'])
                    cer = 100.0 * E / N
                    acc[m]['macro_cer'] += cer.mean(); acc[m]['worst_cer'] += cer.max(); acc[m]['pooled_cer'] += 100.0 * E.sum() / N.sum()
            for m in self.methods:
                for k in METRICS:
                    out[m][k][b] = acc[m][k] / n
        return out


def clearly(per_seed_delta, lo, hi):
    n = len(per_seed_delta); pos = sum(d > 0 for d in per_seed_delta); neg = sum(d < 0 for d in per_seed_delta)
    need = 4 if n == 5 else n if n < 5 else math.ceil(0.8 * n)
    if pos >= need and lo > 0:
        return 'reference_clearly_better'
    if neg >= need and hi < 0:
        return 'comparator_clearly_better'
    return 'not_clear'


def wilcoxon(deltas):
    from scipy.stats import wilcoxon as w
    d = [x for x in deltas if x != 0]
    if len(d) < 1:
        return dict(n=len(deltas), n_nonzero=0, p_greater=None, p_two_sided=None)
    return dict(n=len(deltas), n_nonzero=len(d), statistic=float(w(d, alternative='greater', method='exact').statistic),
                p_greater=float(w(d, alternative='greater', method='exact').pvalue),
                p_two_sided=float(w(d, alternative='two-sided', method='exact').pvalue),
                min_attainable_p_greater=1.0 / 2 ** len(d))


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i]); m = len(pvals); adj = [None] * m; run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i])); adj[i] = run
    return adj


def analyse(spec, B, seed):
    rng = np.random.default_rng(seed)
    ref = spec.get('reference', 'ProBal'); result = dict(name=spec.get('name'), profile=spec['profile'], split=spec['split'],
        reference=ref, resamples=B, bootstrap_seed=seed, tool_sha256=TOOL_SHA, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        cells={}, across_cells={}, inputs={})
    cell_means = {}
    for c in spec['cells']:
        cell = Cell(c['cell'], c['runs'], spec)
        comps = spec.get('comparisons') or [[ref, m] for m in cell.methods if m != ref]
        boot = cell.bootstrap(B, rng)
        point = {m: {s: cell.point(m, s) for s in cell.seeds} for m in cell.methods}
        cres = dict(seeds=cell.seeds, per_seed=point,
                    method_means={m: {k: dict(mean=float(np.mean([point[m][s][k] for s in cell.seeds])),
                                              ci95=[float(np.percentile(boot[m][k], 2.5)), float(np.percentile(boot[m][k], 97.5))])
                                      for k in METRICS} for m in cell.methods}, comparisons={})
        for a, b in comps:
            key = f'{b}-minus-{a}'; cres['comparisons'][key] = {}
            for k in METRICS:
                ds = [point[b][s][k] - point[a][s][k] for s in cell.seeds]
                db = boot[b][k] - boot[a][k]; lo, hi = float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))
                mean_cmp = float(np.mean([point[b][s][k] for s in cell.seeds]))
                cres['comparisons'][key][k] = dict(per_seed_delta=ds, mean_delta=float(np.mean(ds)),
                    relative_delta_pct=100.0 * float(np.mean(ds)) / mean_cmp if mean_cmp else None, ci95=[lo, hi],
                    wins_reference=sum(d > 0 for d in ds), wins_comparator=sum(d < 0 for d in ds), ties=sum(d == 0 for d in ds),
                    verdict=clearly(ds, lo, hi))
                cell_means.setdefault((a, b, k), []).append(float(np.mean(ds)))
        result['cells'][cell.name] = cres
        result['inputs'].update({f'{cell.name}|{m}|{s}': v for (m, s), v in cell.inputs.items()})
    for (a, b, k), vals in cell_means.items():
        result['across_cells'][f'{b}-minus-{a}|{k}'] = dict(cell_mean_deltas=vals, **(wilcoxon(vals) if len(vals) > 1 else {}))
    fam = spec.get('family', [])
    if fam:
        ps = []
        for a, b, k, alt in fam:
            w = result['across_cells'][f'{b}-minus-{a}|{k}']
            ps.append(w['p_greater'] if alt == 'greater' else w['p_two_sided'])
        adj = holm([1.0 if p is None else p for p in ps])
        result['holm'] = [dict(hypothesis=f'{b}-minus-{a}|{k}', alternative=alt, p=p, p_holm=q)
                          for (a, b, k, alt), p, q in zip(fam, ps, adj)]
    return result



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Paired hierarchical bootstrap and across-cell tests')
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resamples', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20261026)
    args = parser.parse_args()
    result = analyse(json.loads(args.spec.read_text()), args.resamples, args.seed)
    with args.out.open('x') as handle:
        json.dump(result, handle, indent=2)
