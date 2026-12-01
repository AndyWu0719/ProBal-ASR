"""Deterministic Stage02 development CER/LID and paired count bootstrap.

CER and differences use percentage points. No model or dataset is loaded here.
The unit-edit CER is shared across methods; it is not SCTK's 3/3/4 alignment.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
import string
import subprocess
import unicodedata

import jiwer
import numpy as np

from probal_sets import languages
GROUP_LANGUAGE = languages({
    "ces_commonvoice": "ces", "cmn_fleurs": "cmn", "nan_commonvoice": "nan",
    "pol_M-AILABS": "pol", "ron_fleurs": "ron", "spa_voxforge": "spa",
})
PROTOCOL_ALIASES = {
    "original_set1": "original_set1_reproduction",
    "original_set1_reproduction": "original_set1_reproduction",
    "gaptune_set1_v1": "gaptune_set1_v1_posttraining",
    "gaptune_stage07_set5_v1": "gaptune_stage07_set5_v1",
    "probal_generic_set": "probal_generic_set",
    "gaptune_set1_v1_posttraining": "gaptune_set1_v1_posttraining",
}
LID_PATTERN = re.compile(r"\[[a-z]{3}(?:_[a-z]{3})?\]")
KNOWN_LID_PATTERN = re.compile(r"\[(?:" + "|".join(re.escape(x) for x in GROUP_LANGUAGE.values()) + r")\]")
CHARACTERS = jiwer.Compose([jiwer.ReduceToListOfListOfChars()])
SCORER_VERSION = "stage02_unicode_unit_cer_v1"


def _lid(text):
    tags = LID_PATTERN.findall(text)
    predicted = tags[0][1:-1] if tags else None
    if not tags:
        status = "malformed" if "[" in text or "]" in text else "missing"
    elif len(tags) > 1:
        status = "multiple_first_used"
    elif predicted not in GROUP_LANGUAGE.values():
        status = "unknown_language"
    else:
        status = "single"
    return predicted, status, tags


def _scoring_text(text, protocol, expected_language, is_reference):
    # Literal <unk> and unexpected tokens remain characters and incur errors.
    # Token-to-text decoding must already have converted <space> to ASCII space.
    if protocol == "original_set1_reproduction":
        if is_reference:
            body = KNOWN_LID_PATTERN.sub("", text)
            body = re.sub(r"\[[^()]*\]", "", body)
            body = body.translate(str.maketrans("", "", string.punctuation)).upper()
            text = f"[{expected_language}] {body}"
        # tokenize_text -f 2- collapses whitespace before CharTokenizer removes LID.
        text = " ".join(text.split())
        return KNOWN_LID_PATTERN.sub("", text)
    text = unicodedata.normalize("NFC", text)
    # LID is metadata in protocol B; retain ordinary internal word spaces.
    return " ".join(KNOWN_LID_PATTERN.sub("", text).split())


def score_record(utt_id, group_id, reference, hypothesis, protocol, speaker_id=None):
    """Score decoded text against raw/normalized reference, never target-token text.

    A missing hypothesis is an empty string, not a dropped utterance. An optional
    reference LID must agree with group metadata. Hypothesis LID is never forced.
    Empty reference CER is None; its insertion count still aggregates normally.
    """
    if group_id not in GROUP_LANGUAGE:
        raise ValueError(f"Unknown fixed group: {group_id}")
    if protocol not in PROTOCOL_ALIASES:
        raise ValueError(f"Unknown protocol: {protocol}")
    if not isinstance(reference, str) or not isinstance(hypothesis, str):
        raise TypeError("reference and hypothesis must be strings")
    protocol = PROTOCOL_ALIASES[protocol]
    expected = GROUP_LANGUAGE[group_id]
    reference_lid, _, _ = _lid(reference)
    if reference_lid is not None and reference_lid in GROUP_LANGUAGE.values() and reference_lid != expected:
        raise ValueError("Reference LID disagrees with fixed group metadata")
    predicted, lid_status, lid_tokens = _lid(hypothesis)
    ref = _scoring_text(reference, protocol, expected, True)
    hyp = _scoring_text(hypothesis, protocol, expected, False)
    if ref:
        result = jiwer.process_characters(ref, hyp, CHARACTERS, CHARACTERS)
        substitutions, deletions, insertions, hits = (
            result.substitutions, result.deletions, result.insertions, result.hits)
    else:
        substitutions = deletions = hits = 0
        insertions = len(hyp)
    edits = substitutions + deletions + insertions
    return dict(
        utt_id=str(utt_id), group_id=group_id, protocol=protocol,
        scorer_version=SCORER_VERSION, speaker_id=speaker_id,
        reference=reference, hypothesis=hypothesis,
        reference_scoring=ref, hypothesis_scoring=hyp,
        substitutions=int(substitutions), deletions=int(deletions),
        insertions=int(insertions), hits=int(hits), edits=int(edits),
        reference_chars=len(ref), hypothesis_chars=len(hyp),
        cer=100.0 * edits / len(ref) if ref else None,
        lid_expected=expected, lid_predicted=predicted,
        lid_correct=predicted == expected, lid_status=lid_status, lid_tokens=lid_tokens,
        hypothesis_unknown_tokens=re.findall(r"<[^>]*>", hypothesis),
        empty_reference=not ref, empty_hypothesis=not hyp,
    )


def _rows(records):
    records = list(records)
    ids = [row["utt_id"] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate utterance IDs: do not pool seeds/checkpoints")
    if len({row.get("protocol") for row in records}) > 1:
        raise ValueError("Do not aggregate distinct scoring protocols")
    if len({row.get("scorer_version") for row in records}) > 1:
        raise ValueError("Do not aggregate distinct scorer versions")
    return records


def _mean_cer(groups, names):
    names = list(names)
    if not names:
        return None
    if len(names) != len(set(names)) or any(name not in groups for name in names):
        raise ValueError("H/R must contain distinct observed group IDs")
    values = [groups[name]["cer"] for name in names]
    return float(np.mean(values)) if all(x is not None for x in values) else None


def summarize(records, H=None, R=None, theta0=None):
    """Aggregate counts within groups, then macro-average group CER percentages.

    theta0 is a summary from this function; H/R must be the same frozen sets.
    Summaries of subsets explicitly list their observed groups.
    """
    records = _rows(records)
    grouped = defaultdict(list)
    for row in records:
        grouped[row["group_id"]].append(row)
    groups = {}
    for name in sorted(grouped):
        rows = grouped[name]
        counts = {key: sum(int(r[key]) for r in rows) for key in
                  ("substitutions", "deletions", "insertions", "edits", "reference_chars")}
        chars = counts["reference_chars"]
        groups[name] = dict(
            **counts, n_utterances=len(rows), cer=100.0 * counts["edits"] / chars if chars else None,
            lid_correct=sum(r["lid_correct"] for r in rows),
            lid_accuracy=100.0 * sum(r["lid_correct"] for r in rows) / len(rows),
            empty_references=sum(r["empty_reference"] for r in rows),
            empty_hypotheses=sum(r["empty_hypothesis"] for r in rows),
        )
    H, R = list(H or []), list(R or [])
    if set(H) & set(R):
        raise ValueError("Frozen H and R must be disjoint")
    valid = [g for g in groups if groups[g]["cer"] is not None]
    worst = max(valid, key=lambda g: (groups[g]["cer"], g)) if valid else None
    total_chars = sum(row["reference_chars"] for row in records)
    total_edits = sum(row["edits"] for row in records)
    out = dict(
        scorer_version=records[0]["scorer_version"] if records else SCORER_VERSION,
        cer_unit="percent", n_utterances=len(records),
        protocol=records[0]["protocol"] if records else None,
        groups=groups, observed_groups=sorted(groups),
        missing_set1_groups=sorted(set(GROUP_LANGUAGE) - set(groups)),
        macro_cer=_mean_cer(groups, groups),
        worst_group=worst, worst_group_cer=groups[worst]["cer"] if worst else None,
        edits=total_edits, reference_chars=total_chars,
        micro_cer=100.0 * total_edits / total_chars if total_chars else None,
        lid_accuracy=100.0 * sum(r["lid_correct"] for r in records) / len(records) if records else None,
        H=H, R=R, H_macro_cer=_mean_cer(groups, H), R_macro_cer=_mean_cer(groups, R),
        Gain_H=None, Degrade_R=None,
    )
    if theta0 is not None:
        if theta0.get("protocol") != out["protocol"]:
            raise ValueError("theta0 protocol differs from current model")
        if theta0.get("scorer_version") != out["scorer_version"]:
            raise ValueError("theta0 scorer version differs")
        base_h = _mean_cer(theta0["groups"], H)
        base_r = _mean_cer(theta0["groups"], R)
        if base_h is not None and out["H_macro_cer"] is not None:
            out["Gain_H"] = base_h - out["H_macro_cer"]
        if base_r is not None and out["R_macro_cer"] is not None:
            out["Degrade_R"] = out["R_macro_cer"] - base_r
    return out


def paired_bootstrap(records_a, records_b, H=None, R=None, n_resamples=2000, seed=0, confidence=0.95):
    """Paired B-minus-A CER differences, resampling utterances within each group.

    Each replicate first sums paired edits/reference lengths, then macro-averages.
    Run separately for each paired training seed. This dev CI is descriptive after
    selection, and utterance sampling does not establish speaker independence.
    """
    a = {r["utt_id"]: r for r in _rows(records_a)}
    b = {r["utt_id"]: r for r in _rows(records_b)}
    if not a or a.keys() != b.keys():
        raise ValueError("Bootstrap requires the exact same nonempty utterance set")
    if n_resamples < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap resample count or confidence")
    grouped = defaultdict(list)
    for utt in sorted(a):
        for key in ("group_id", "reference_scoring", "reference_chars", "protocol", "scorer_version", "speaker_id"):
            if a[utt].get(key) != b[utt].get(key):
                raise ValueError(f"Paired record mismatch: {utt}, {key}")
        grouped[a[utt]["group_id"]].append(utt)
    H, R = list(H or []), list(R or [])
    if set(H) & set(R) or any(g not in grouped for g in H + R):
        raise ValueError("H/R must be disjoint observed groups")
    rng = np.random.default_rng(seed)
    group_delta, group_point = {}, {}
    for group, ids in sorted(grouped.items()):
        chars = np.array([a[u]["reference_chars"] for u in ids], dtype=np.int64)
        delta = np.array([b[u]["edits"] - a[u]["edits"] for u in ids], dtype=np.int64)
        if np.any(chars <= 0):
            raise ValueError("Bootstrap requires nonempty reference for every utterance")
        indexes = rng.integers(0, len(ids), size=(n_resamples, len(ids)))
        group_delta[group] = 100.0 * delta[indexes].sum(axis=1) / chars[indexes].sum(axis=1)
        group_point[group] = 100.0 * delta.sum() / chars.sum()
    estimates = {}
    selections = {f"group:{g}": [g] for g in grouped}
    selections.update(macro_cer=sorted(grouped))
    if H:
        selections["H_macro_cer"] = H
    if R:
        selections["R_macro_cer"] = R
    for metric, groups in selections.items():
        samples = np.mean([group_delta[g] for g in groups], axis=0)
        low, high = np.quantile(samples, [(1 - confidence) / 2, (1 + confidence) / 2])
        estimates[metric] = dict(
            difference_b_minus_a=float(np.mean([group_point[g] for g in groups])),
            ci_low=float(low), ci_high=float(high),
        )
    return dict(
        scorer_version=next(iter(a.values()))["scorer_version"], difference_unit="absolute_CER_percentage_points",
        direction="B minus A; negative means lower CER for B", seed=int(seed),
        n_resamples=int(n_resamples), confidence=confidence,
        sampling_unit="utterance", stratification="fixed_group",
        n_paired_utterances=len(a), estimates=estimates,
        interpretation="Descriptive dev bootstrap after exploration/selection; speaker dependence not modeled. Training seeds are not pooled.",
    )


def author_sctk(records, output_dir, sclite_path=None):
    """Actually run author-style SCTK char scoring; retain all raw artifacts.

    Input is score_record output for protocol A. The author defaults are kept:
    3/3/4 alignment costs, case-insensitive comparison, -i rm and ordinary spaces
    represented as <space>. Artificial TRN speaker IDs are bookkeeping aliases
    for groups, NOT assertions of real speaker identity. Per-utterance counts
    are parsed from actual SGML alignment operations, never rounded report CER.
    """
    records = _rows(records)
    if not records or any(r["protocol"] != "original_set1_reproduction" for r in records):
        raise ValueError("Author SCTK helper accepts nonempty protocol-A records only")
    root = Path(__file__).resolve().parents[3]
    executable = Path(sclite_path) if sclite_path else root / "upstream/sctk/bin/sclite"
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: (r["group_id"], r["utt_id"]))
    groups = {g: i for i, g in enumerate(sorted({r["group_id"] for r in ordered}))}
    mapping, ref_lines, hyp_lines = {}, [], []
    for i, record in enumerate(ordered):
        alias = f"(g{groups[record['group_id']]:03d}-u{i:06d})"
        mapping[alias] = record
        for field, lines in (("reference_scoring", ref_lines), ("hypothesis_scoring", hyp_lines)):
            tokens = ["<space>" if char == " " else char for char in record[field]]
            lines.append(" ".join(tokens) + " " + alias)
    (out / "ref.trn").write_text("\n".join(ref_lines) + "\n", encoding="utf-8")
    (out / "hyp.trn").write_text("\n".join(hyp_lines) + "\n", encoding="utf-8")
    (out / "id_mapping.json").write_text(json.dumps(
        {alias: {k: row[k] for k in ("utt_id", "group_id", "speaker_id")}
         for alias, row in mapping.items()}, ensure_ascii=False, indent=2) + "\n")
    command = [str(executable), "-r", str(out / "ref.trn"), "trn", "-h", str(out / "hyp.trn"),
               "trn", "-i", "rm", "-o", "all", "sgml", "stdout"]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    (out / "sclite_stdout.txt").write_text(result.stdout, encoding="utf-8")
    (out / "sclite_stderr.txt").write_text(result.stderr, encoding="utf-8")
    (out / "sclite_command.json").write_text(json.dumps(dict(command=command, returncode=result.returncode), indent=2) + "\n")
    if result.returncode:
        raise RuntimeError(f"SCTK failed with exit {result.returncode}; see {out}")
    paths = re.findall(r'<PATH\b[^>]*\bid="([^"]*)"[^>]*>(.*?)</PATH>', result.stdout, re.DOTALL)
    scored, seen = [], set()
    for alias, body in paths:
        if alias not in mapping or alias in seen:
            raise RuntimeError(f"SCTK returned unexpected/repeated ID: {alias}")
        seen.add(alias)
        row = dict(mapping[alias])
        operations = re.findall(r"(?:^|:)([CSDI]),", body.strip())
        counts = {op: operations.count(op) for op in "CSDI"}
        chars = counts["C"] + counts["S"] + counts["D"]
        if chars != row["reference_chars"]:
            raise RuntimeError(f"SCTK changed the reference denominator for {row['utt_id']}: {chars} != {row['reference_chars']}")
        edits = counts["S"] + counts["D"] + counts["I"]
        row.update(scorer_version="author_sctk_3_3_4_case_insensitive_v1",
                   substitutions=counts["S"], deletions=counts["D"], insertions=counts["I"],
                   hits=counts["C"], edits=edits, cer=100.0 * edits / chars if chars else None)
        scored.append(row)
    if seen != mapping.keys():
        raise RuntimeError("SCTK omitted expected utterances")
    records_path = out / "author_sctk_records.jsonl"
    records_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in scored), encoding="utf-8")
    summary = summarize(scored)
    summary.update(sctk_records_path=str(records_path), sctk_stdout_path=str(out / "sclite_stdout.txt"),
                   sctk_command=command, speaker_aliases="Grouping aliases only; speaker identity is unknown")
    (out / "author_sctk_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary
