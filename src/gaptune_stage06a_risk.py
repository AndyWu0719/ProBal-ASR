"""Finite-candidate CTC expected edit risk for Stage06A.

Search is detached and approximate. Retained sequence scores are exact CTC
marginals; the encoder is evaluated by the caller only once per before/after
view. All tensor interfaces below use [batch, time, vocabulary] log probabilities.
"""
from __future__ import annotations

import itertools
import math
import time
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit, types
from numba.typed import Dict

from gaptune_metrics import SCORER_VERSION, score_record

RISK_VERSION = "stage06a_finite_ctc_edit_risk_v1"
SEARCH_VERSION = "stage06a_ctc_prefix_beam_integer_trie_v1"


def ctc_collapse(path: Sequence[int], blank: int = 0) -> tuple[int, ...]:
    """Merge adjacent equal frame IDs *before* dropping blank."""
    return tuple(int(k) for k, _ in itertools.groupby(path) if int(k) != blank)


def token_text(sequence: Sequence[int], tokens: Sequence[str]) -> str:
    """Exact historical greedy token-to-text stage; LID removal is in scorer."""
    return "".join(tokens[int(k)] for k in sequence).replace("<space>", " ").replace("<sos/eos>", "")


def minimum_ctc_frames(sequence: Sequence[int]) -> int:
    return len(sequence) + sum(a == b for a, b in zip(sequence, sequence[1:]))


@njit(cache=True)
def _logadd(a, b):
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    hi, lo = max(a, b), min(a, b)
    return hi + np.log1p(np.exp(lo - hi))


@njit(cache=True)
def _prefix_kernel(frame_ids, frame_scores, blank_scores, beam_width, vocab_size):
    """Intern transcript prefixes in a trie; keep blank/nonblank masses distinct."""
    frames, topk = frame_ids.shape
    # At most one new transcript extension for each retained prefix/token/frame.
    capacity = 1 + frames * beam_width * topk
    parent = np.empty(capacity, dtype=np.int64)
    label = np.empty(capacity, dtype=np.int64)
    parent[0], label[0] = -1, -1
    nodes = 1
    children = Dict.empty(key_type=types.int64, value_type=types.int64)
    beam_nodes = np.zeros(beam_width, dtype=np.int64)
    beam_pb = np.full(beam_width, -np.inf)
    beam_pnb = np.full(beam_width, -np.inf)
    beam_pb[0] = 0.0
    beam_n = 1
    for t in range(frames):
        next_nodes = np.empty(beam_width * (topk + 1), dtype=np.int64)
        next_pb = np.full(beam_width * (topk + 1), -np.inf)
        next_pnb = np.full(beam_width * (topk + 1), -np.inf)
        positions = Dict.empty(key_type=types.int64, value_type=types.int64)
        count = 0
        for b in range(beam_n):
            node = beam_nodes[b]
            pb, pnb = beam_pb[b], beam_pnb[b]
            total = _logadd(pb, pnb)
            if node not in positions:
                positions[node] = count
                next_nodes[count] = node
                count += 1
            pos = positions[node]
            next_pb[pos] = _logadd(next_pb[pos], total + blank_scores[t])
            for j in range(topk):
                token = frame_ids[t, j]
                score = frame_scores[t, j]
                if token == label[node]:
                    # A-A remains A; A-blank-A extends to AA.
                    next_pnb[pos] = _logadd(next_pnb[pos], pnb + score)
                    source = pb
                else:
                    source = total
                if source == -np.inf or score == -np.inf:
                    continue
                key = node * vocab_size + token
                if key in children:
                    extension = children[key]
                else:
                    extension = nodes
                    parent[nodes], label[nodes] = node, token
                    children[key] = nodes
                    nodes += 1
                if extension not in positions:
                    positions[extension] = count
                    next_nodes[count] = extension
                    count += 1
                dest = positions[extension]
                next_pnb[dest] = _logadd(next_pnb[dest], source + score)
        totals = np.empty(count, dtype=np.float64)
        for j in range(count):
            totals[j] = _logadd(next_pb[j], next_pnb[j])
        # Selection with deterministic transcript-interning-ID tie breaks.
        beam_n = min(beam_width, count)
        for b in range(beam_n):
            best = -1
            for j in range(count):
                if best < 0 or totals[j] > totals[best] or (
                    totals[j] == totals[best] and next_nodes[j] < next_nodes[best]
                ):
                    best = j
            beam_nodes[b] = next_nodes[best]
            beam_pb[b], beam_pnb[b] = next_pb[best], next_pnb[best]
            totals[best] = -np.inf
    scores = np.empty(beam_n, dtype=np.float64)
    for b in range(beam_n):
        scores[b] = _logadd(beam_pb[b], beam_pnb[b])
    return beam_nodes[:beam_n], scores, parent[:nodes], label[:nodes]


def prefix_beam_search(log_probs, blank=0, beam_width=16, nonblank_topk=16):
    """Return (transcript tuple, approximate prefix mass) in descending score.

    Frame pruning includes up to `nonblank_topk` symbols plus blank. No lexicon,
    LM, language restriction, temperature or length normalization is used.
    Equal frame scores are ordered by token ID. Beam ties use deterministic
    transcript interning IDs, and final equal-score results use transcript IDs.
    """
    if isinstance(log_probs, torch.Tensor):
        log_probs = log_probs.detach().cpu().numpy()
    lp = np.asarray(log_probs, dtype=np.float64)
    if lp.ndim != 2 or not 0 <= blank < lp.shape[1]:
        raise ValueError("Expected effective [time,vocabulary] log probabilities")
    if np.isnan(lp).any() or np.isposinf(lp).any() or beam_width < 1 or nonblank_topk < 1:
        raise ValueError("Invalid CTC search scores or positive beam sizes")
    if lp.shape[0] == 0:
        return [((), 0.0)]
    nonblank = np.flatnonzero(np.arange(lp.shape[1]) != blank)
    if not len(nonblank):
        return [((), float(lp[:, blank].sum()))]
    k = min(nonblank_topk, len(nonblank))
    # Tiny V in exhaustive tests; V=2405 in ASR. Argpartition avoids full sorting.
    frame_ids = np.empty((len(lp), k), dtype=np.int64)
    for t in range(len(lp)):
        scores = lp[t, nonblank]
        if k < len(nonblank):
            threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
            eligible = nonblank[scores >= threshold]
        else:
            eligible = nonblank
        frame_ids[t] = eligible[np.lexsort((eligible, -lp[t, eligible]))[:k]]
    frame_scores = np.take_along_axis(lp, frame_ids, axis=1)
    result_nodes, result_scores, parents, labels = _prefix_kernel(
        frame_ids, frame_scores, np.ascontiguousarray(lp[:, blank]), beam_width, lp.shape[1]
    )
    result = []
    for node, score in zip(result_nodes, result_scores):
        if not math.isfinite(float(score)):
            continue
        seq = []
        while node != 0:
            seq.append(int(labels[node]))
            node = parents[node]
        result.append((tuple(reversed(seq)), float(score)))
    return sorted(result, key=lambda x: (-x[1], x[0]))


def prepare_candidates(log_probs, lengths, targets, rows, tokens, *, blank=0,
                       beam_width=16, nonblank_topk=16, max_model_candidates=4,
                       protocol="gaptune_set1_v1_posttraining"):
    """Freeze model candidates plus the actual encoded D_fit target for one view.

    `targets` is a list of unpadded sequences or a tensor padded with suffix -1.
    Return plain JSON-safe
    records; pass these exact records to before/after risk scoring. The target
    candidate is scored from its decoded text, including literal <unk> effects.
    """
    start = time.perf_counter()
    lp = log_probs.detach().cpu().numpy() if isinstance(log_probs, torch.Tensor) else np.asarray(log_probs)
    lengths = lengths.detach().cpu().tolist() if isinstance(lengths, torch.Tensor) else [int(x) for x in lengths]
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().tolist()
    if lp.ndim != 3 or len(rows) != len(lp) or len(targets) != len(rows):
        raise ValueError("Mismatched candidate batch")
    if not 1 <= max_model_candidates <= 4:
        raise ValueError("Stage06A permits at most four distinct model candidates")
    records = []
    for i, (row, n) in enumerate(zip(rows, lengths)):
        if row.get("split") not in (None, "D_fit", "fit", "train"):
            raise ValueError("Risk candidate generation may use D_fit training labels only")
        if not 0 < n <= lp.shape[1]:
            raise ValueError("Invalid effective CTC length")
        frame_scores = lp[i, :n]
        greedy = ctc_collapse(frame_scores.argmax(axis=-1).tolist(), blank)
        searched = prefix_beam_search(frame_scores, blank, beam_width, nonblank_topk)
        model_sequences = [greedy]
        search_scores = {seq: score for seq, score in searched}
        for seq, _ in searched:
            if len(model_sequences) >= max_model_candidates:
                break
            if seq not in model_sequences:
                model_sequences.append(seq)
        target_row = [int(k) for k in targets[i]]
        if -1 in target_row:
            padding_start = target_row.index(-1)
            if any(k != -1 for k in target_row[padding_start:]):
                raise ValueError("Target -1 padding is not a suffix")
            target_row = target_row[:padding_start]
        target = tuple(target_row)
        sequences = list(model_sequences)
        target_present = target in sequences
        if not target_present:
            sequences.append(target)
        reference = row.get("research_text_lid") or row.get("training_text")
        if not isinstance(reference, str):
            raise ValueError("Missing original research training reference")
        candidates = []
        reference_chars = None
        reference_scoring = None
        for seq in sequences:
            if any(k == blank or k < 0 or k >= len(tokens) for k in seq):
                raise ValueError(f"Invalid candidate token: {row['utt_id']}, {seq}")
            if minimum_ctc_frames(seq) > n:
                raise ValueError(f"Unalignable candidate: {row['utt_id']}, frames={n}, tokens={seq}")
            raw_hypothesis = token_text(seq, tokens)
            scored = score_record(row["utt_id"], row["group_id"], reference,
                                  raw_hypothesis, protocol, row.get("speaker_id"))
            reference_chars = scored["reference_chars"]
            reference_scoring = scored["reference_scoring"]
            candidates.append(dict(
                token_ids=list(seq), hypothesis=raw_hypothesis,
                hypothesis_scoring=scored["hypothesis_scoring"],
                edits=scored["edits"], substitutions=scored["substitutions"],
                deletions=scored["deletions"], insertions=scored["insertions"],
                is_greedy=seq == greedy, is_target=seq == target,
                from_model=seq in model_sequences,
                approximate_search_log_mass=search_scores.get(seq),
            ))
        unk_id = tokens.index("<unk>") if "<unk>" in tokens else None
        records.append(dict(
            utt_id=row["utt_id"], group_id=row["group_id"], effective_frames=n,
            reference=reference, reference_scoring=reference_scoring,
            reference_chars=reference_chars, candidates=candidates,
            model_candidate_count=len(model_sequences), target_in_model_candidates=target_present,
            target_has_unk=unk_id in target if unk_id is not None else False,
            same_text_distinct_sequences=len(candidates) - len({x["hypothesis_scoring"] for x in candidates}),
            distinct_edit_count=len({x["edits"] for x in candidates}),
            search_version=SEARCH_VERSION, risk_version=RISK_VERSION,
            scorer_version=SCORER_VERSION,
        ))
    return records, {"candidate_search_and_edit_seconds": time.perf_counter() - start,
                     "utterances": len(records), "candidate_sequences": sum(len(r["candidates"]) for r in records)}


def candidate_log_probabilities(log_probs, lengths, records, *, blank=0, chunk_size=8):
    """Exact sequence log marginals for frozen candidates, one acoustic graph.

    Candidate batches are chunked to limit [T,K,V] score copies. CTC uses
    reduction='none', zero_infinity=False; malformed/nonfinite events raise.
    """
    if log_probs.ndim != 3 or len(records) != len(log_probs) or chunk_size < 1:
        raise ValueError("Invalid candidate score batch")
    lengths_cpu = lengths.detach().cpu().tolist() if isinstance(lengths, torch.Tensor) else [int(x) for x in lengths]
    owners, sequences, offsets = [], [], [0]
    for i, record in enumerate(records):
        if record["effective_frames"] != lengths_cpu[i]:
            raise ValueError("Frozen candidate frame length changed within update")
        seqs = [c["token_ids"] for c in record["candidates"]]
        if not seqs or len(seqs) != len({tuple(s) for s in seqs}):
            raise ValueError("Candidates must be nonempty and token-unique")
        if any(minimum_ctc_frames(s) > lengths_cpu[i] for s in seqs):
            raise ValueError("Unalignable frozen candidate")
        owners.extend([i] * len(seqs))
        sequences.extend(seqs)
        offsets.append(len(sequences))
    parts = []
    for start in range(0, len(sequences), chunk_size):
        end = min(start + chunk_size, len(sequences))
        owner_tensor = torch.tensor(owners[start:end], dtype=torch.long, device=log_probs.device)
        lp_chunk = log_probs.index_select(0, owner_tensor).transpose(0, 1).contiguous()
        seq_chunk = sequences[start:end]
        flat = torch.tensor([k for seq in seq_chunk for k in seq], dtype=torch.long, device=log_probs.device)
        il = torch.tensor([lengths_cpu[i] for i in owners[start:end]], dtype=torch.long, device=log_probs.device)
        tl = torch.tensor([len(seq) for seq in seq_chunk], dtype=torch.long, device=log_probs.device)
        nll = F.ctc_loss(lp_chunk, flat, il, tl, blank=blank, reduction="none", zero_infinity=False)
        if not bool(torch.isfinite(nll).all()) or bool((nll < 0).any()):
            raise FloatingPointError("Nonfinite or negative exact candidate CTC loss")
        parts.append(-nll)
    return torch.cat(parts), offsets


def risk_from_log_probs(log_probs, lengths, records, *, blank=0, chunk_size=8):
    """Return differentiable sum_i E[character edits_i] / sum_i reference chars."""
    start = time.perf_counter()
    scores, offsets = candidate_log_probabilities(log_probs, lengths, records,
                                                 blank=blank, chunk_size=chunk_size)
    chars = sum(int(r["reference_chars"]) for r in records)
    if chars <= 0 or len({r["group_id"] for r in records}) != 1:
        raise ValueError("Risk requires one logical group with positive reference characters")
    expectations, diagnostics = [], []
    for i, record in enumerate(records):
        s = scores[offsets[i]:offsets[i + 1]]
        log_pi = F.log_softmax(s, dim=0)
        pi = log_pi.exp()
        edits = s.new_tensor([c["edits"] for c in record["candidates"]])
        expected = (pi * edits).sum()
        expectations.append(expected)
        with torch.no_grad():
            variance = (pi * (edits - expected).square()).sum()
            target_index = next(j for j, c in enumerate(record["candidates"]) if c["is_target"])
            diagnostics.append(dict(
                utt_id=record["utt_id"], candidates=len(pi),
                model_candidate_count=record["model_candidate_count"],
                model_only_oracle_edits=min(c["edits"] for c in record["candidates"] if c["from_model"]),
                with_target_oracle_edits=min(c["edits"] for c in record["candidates"]),
                target_edits=record["candidates"][target_index]["edits"],
                reference_chars=record["reference_chars"],
                entropy=float(-(pi * log_pi).sum()), top1_mass=float(pi.max()),
                expected_edits=float(expected), edit_variance=float(variance),
                target_probability=float(pi[target_index]),
                distinct_edit_count=record["distinct_edit_count"],
                target_in_model_candidates=record["target_in_model_candidates"],
                target_has_unk=record["target_has_unk"],
                same_text_distinct_sequences=record["same_text_distinct_sequences"],
                score_gradient_l1=float((pi * (edits - expected) / chars).abs().sum()),
            ))
    risk = torch.stack(expectations).sum() / chars
    if not bool(torch.isfinite(risk)) or bool(risk < 0):
        raise FloatingPointError("Nonfinite or negative candidate edit risk")
    return risk, dict(
        risk_version=RISK_VERSION, reference_chars=chars,
        expected_edits=float(torch.stack(expectations).detach().sum()),
        utterances=diagnostics,
        candidate_count_mean=float(np.mean([d["candidates"] for d in diagnostics])),
        entropy_mean=float(np.mean([d["entropy"] for d in diagnostics])),
        top1_mass_mean=float(np.mean([d["top1_mass"] for d in diagnostics])),
        edit_variance_mean=float(np.mean([d["edit_variance"] for d in diagnostics])),
        distinct_edit_fraction=float(np.mean([d["distinct_edit_count"] > 1 for d in diagnostics])),
        score_gradient_l1_sum=sum(d["score_gradient_l1"] for d in diagnostics),
        candidate_ctc_and_risk_seconds=time.perf_counter() - start,
        timing_boundary="CPU-observed call including finite/diagnostic synchronizations; not a CUDA kernel-only timer",
    )
