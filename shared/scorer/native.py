"""Execute pinned ESPnet tokenization and SCTK on already saved text.

No model, audio, decoding, text normalization, or expected-LID injection occurs.
E2 is the author's native default; E3 adds only SCTK ``-s`` on identical TRNs.
The wrapper is new; the tokenizer and scorer executables are actual upstream
code. Paper-era binary identity is unknown: RECIPE_SEMANTICS_VERIFIED.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache

ROOT = Path(os.environ["PROJECT_ROOT"])
TOOL_ROOT = Path(os.environ["SHARED_ASSET_ROOT"])
ESP = TOOL_ROOT / "third_party/espnet_scoring"
SCTK = Path(os.environ.get("PROBAL_SCTK_ROOT", str(Path(sys.prefix) / "share/probal-sctk")))
PYTHON = Path(sys.executable)
ESP_COMMIT = "c4258e0f60c3cba601101d9a85ffb85a6cd0a5ad"
SCTK_COMMIT = "9688a26882a688132a5e414cadcb4c19b6fffaba"
DEFAULT_NLS = Path(os.environ["PROBAL_DATA_ROOT"]) / "manifests/set1/nlsyms.txt"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cpu_env():
    """Set all relevant caches before importing upstream tokenization modules."""
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="", WANDB_MODE="disabled", PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               LC_ALL="C.UTF-8", LANG="C.UTF-8",
               PYTHONPATH=os.pathsep.join([str(ESP), str(ESP / "egs2/asr_dro/asr1/local")]))
    env["PATH"] = os.pathsep.join([str(PYTHON.parent), str(SCTK / "bin"), env.get("PATH", "")])
    return env


def run_command(command, out, name, *, cwd=None, env=None, check=True):
    """Retain exact argv, full streams, process resource use, and timestamps."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    resource_path = out / f"{name}.time.txt"
    measured = ["/usr/bin/time", "-v", "-o", str(resource_path), *map(str, command)]
    start, tick = utc_now(), time.monotonic()
    result = subprocess.run(measured, cwd=cwd, env=env or cpu_env(), capture_output=True)
    (out / f"{name}.stdout.txt").write_bytes(result.stdout)
    (out / f"{name}.stderr.txt").write_bytes(result.stderr)
    receipt = dict(command=list(map(str, command)), measured_command=measured,
                   cwd=str(cwd or Path.cwd()), start_utc=start, end_utc=utc_now(),
                   wall_seconds=time.monotonic() - tick, returncode=result.returncode,
                   cuda_visible_devices="", resource_path=str(resource_path))
    write_json(out / f"{name}.command.json", receipt)
    if check and result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}); see {out / (name + '.stderr.txt')}")
    return result, receipt


@lru_cache(maxsize=1)
def source_provenance():
    paths = [ESP / "egs2/asr_dro/asr1/run.sh", ESP / "egs2/TEMPLATE/asr1/asr.sh",
             ESP / "espnet2/bin/tokenize_text.py", ESP / "espnet2/text/char_tokenizer.py",
             ESP / "espnet2/text/build_tokenizer.py", ESP / "espnet2/text/cleaner.py",
             ESP / "egs2/asr_dro/asr1/local/data_prep.py",
             ESP / "egs2/asr_dro/asr1/local/split_results.py",
             ESP / "egs2/asr_dro/asr1/local/score.sh", SCTK / "bin/sclite",
             SCTK / "src/sclite/text.c", SCTK / "src/sclite/align.c"]
    commits = {}
    for repo, expected in ((ESP, ESP_COMMIT), (SCTK, SCTK_COMMIT)):
        receipt = json.loads((repo / 'TRANSFER_SOURCE.json').read_text())
        if receipt['commit'] != expected:
            raise RuntimeError('Pinned source commit mismatch')
        for rel, digest in receipt['files'].items():
            if sha256(repo / rel) != digest:
                raise RuntimeError('Vendored source hash mismatch: ' + rel)
        commits[str(repo)] = expected
    return dict(grade="RECIPE_SEMANTICS_VERIFIED", commits=commits,
                file_sha256={str(p): sha256(p) for p in paths},
                binary_paper_identity="UNKNOWN_NOT_ASSERTED", encoding_option="OMITTED_AUTHOR_DEFAULT_ASCII",
                locale="LC_ALL=C.UTF-8; SCTK has no setlocale call, C runtime locale remains C",
                alignment_costs=dict(C=0, I=3, D=3, S=4))


@lru_cache(maxsize=1)
def pinned_char_class():
    """Load the actual pinned CharTokenizer without tokenize_text's G2P imports."""
    source_provenance()
    path = ESP / "espnet2/text/char_tokenizer.py"
    name = "stage08_pinned_espnet_char_tokenizer"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    previous = list(sys.path)
    try:
        sys.path.insert(0, str(ESP))
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = previous
    import espnet2.text.abs_tokenizer as abstract
    if sha256(abstract.__file__) != sha256(ESP / "espnet2/text/abs_tokenizer.py"):
        raise RuntimeError("CharTokenizer abstract base differs from pinned upstream")
    return module.CharTokenizer


def author_char_token_lines(texts, nlsyms_path):
    """Exact ``-f 2- --cleaner none`` row adapter + real upstream CharTokenizer.

    This fast path is byte-verified against the full upstream CLI on all 7,812
    original bridge text lines and software fixtures. It is not a substitute
    Unicode tokenizer. Input aliases are removed by the CLI's split/join rule.
    """
    tokenizer = pinned_char_class()(non_linguistic_symbols=Path(nlsyms_path),
                                    space_symbol="<space>", remove_non_linguistic_symbols=True)
    lines = []
    for i, text in enumerate(texts):
        line = f"u{i:06d} {text}".rstrip()
        # tokenize_text.py: line.split(delimiter=None), field2slice('2-'),
        # ' '.join(tokens); TextCleaner(None) is identity.
        line = " ".join(line.split()[1:])
        lines.append(" ".join(tokenizer.text2tokens(line)))
    return lines


def parse_sgml(text, mapping):
    """Read actual SCTK paths and require complete one-to-one identity coverage."""
    matches = re.findall(r'<PATH\b([^>]*)>(.*?)</PATH>', text, re.DOTALL)
    scored, seen = [], set()
    for attrs, body in matches:
        alias = re.search(r'\bid="([^"]*)"', attrs).group(1)
        if alias not in mapping or alias in seen:
            raise RuntimeError(f"Unexpected/repeated SCTK identity {alias!r}")
        seen.add(alias)
        operations = re.findall(r'(?:^|:)([CSDI]),', body.strip())
        path_count = int(re.search(r'\bword_cnt="(\d+)"', attrs).group(1))
        if len(operations) != path_count:
            raise RuntimeError(f"Incomplete SCTK SGML parse: {alias}: {len(operations)} != {path_count}")
        counts = {op: operations.count(op) for op in "CSDI"}
        n = counts["C"] + counts["S"] + counts["D"]
        edits = counts["S"] + counts["I"] + counts["D"]
        row = dict(mapping[alias])
        row.update(N=n, S=counts["S"], I=counts["I"], D=counts["D"], C=counts["C"],
                   reference_chars=n, edits=edits, hits=counts["C"],
                   substitutions=counts["S"], insertions=counts["I"], deletions=counts["D"],
                   cer=100 * edits / n if n else None,
                   native_denominator_changed=(n != row["reference_token_count"]))
        scored.append(row)
    if seen != mapping.keys():
        raise RuntimeError(f"SCTK omitted {len(mapping.keys() - seen)} expected utterances")
    return sorted(scored, key=lambda r: (r["group_id"], r["utt_id"]))


def native_score(records, output_dir, case_sensitive=False, *, nlsyms_path=None, trn_input_dir=None,
                 tokenization_backend="cli", minimal_output=False):
    """Return ``records``, ``records_path``, ``summary`` and preserved artifacts.

    Required input keys: utt_id, group_id, reference, hypothesis, all strings.
    Empty hypothesis strings are valid; missing fields/duplicate IDs are errors.
    Set1 defaults to its original fixed six-language nonlinguistic-symbol list.
    Other sets must supply their frozen nlsyms_path (never infer it from outputs).
    E3 may pass E2's output as trn_input_dir; byte-identical TRNs are then copied
    after strict reference/hypothesis/ID/group/nonlinguistic-list identity checks.
    tokenization_backend='pinned_char_api' avoids repeated CLI/G2P startup using
    the actual pinned class and a CLI-byte-verified field adapter.
    minimal_output=True requests only SGML/stdout; it does not change alignment.
    """
    tick, start = time.monotonic(), utc_now()
    out = Path(output_dir).resolve()
    from probal_paths import output_path
    output_path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "native_summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite completed scoring: {out}")
    provenance = source_provenance()
    if tokenization_backend not in ("cli", "pinned_char_api"):
        raise ValueError("Unknown tokenizer backend")
    rows = [dict(r) for r in records]
    if not rows:
        raise ValueError("No scoring records")
    for r in rows:
        for key in ("utt_id", "group_id", "reference", "hypothesis"):
            if not isinstance(r.get(key), str):
                raise TypeError(f"Missing or non-string {key}; missing hypotheses are not silently invented")
        if not r["utt_id"] or not r["group_id"]:
            raise ValueError("Empty utterance/group ID")
        if any(c in r[field] for field in ("reference", "hypothesis") for c in "\r\n"):
            raise ValueError("Embedded CR/LF needs an explicit upstream text contract")
    if len({r["utt_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate utterance IDs")
    rows.sort(key=lambda r: (r["group_id"], r["utt_id"]))
    nls = Path(nlsyms_path or DEFAULT_NLS).resolve()
    nls_hash = sha256(nls)
    (out / "nlsyms.txt").write_bytes(nls.read_bytes())
    raw = [{key: r[key] for key in ("utt_id", "group_id", "reference", "hypothesis")} for r in rows]
    write_json(out / "input_identity.json", dict(rows=raw, nls_sha256=nls_hash))
    groups = {g: i for i, g in enumerate(sorted({r["group_id"] for r in rows}))}
    aliases = [f"(g{groups[r['group_id']]:03d}-u{i:06d})" for i, r in enumerate(rows)]
    if trn_input_dir is not None:
        previous = Path(trn_input_dir).resolve()
        if json.loads((previous / "input_identity.json").read_text()) != dict(rows=raw, nls_sha256=nls_hash):
            raise ValueError("E3 token-reuse input identity differs from E2")
        for name in ("ref.trn", "hyp.trn", "ref.tokens", "hyp.tokens", "ref.raw.txt", "hyp.raw.txt"):
            (out / name).write_bytes((previous / name).read_bytes())
        write_json(out / "token_reuse.json", dict(source=str(previous), exact_bytes=True))
    else:
        for field, side in (("reference", "ref"), ("hypothesis", "hyp")):
            raw_path = out / f"{side}.raw.txt"
            # Safe reversible aliases affect only IDs, not text or corpus identity.
            raw_path.write_text("".join(f"u{i:06d} {r[field]}\n" for i, r in enumerate(rows)), encoding="utf-8")
            command = [str(PYTHON), "-m", "espnet2.bin.tokenize_text", "-f", "2-",
                       "--input", str(raw_path), "--output", str(out / f"{side}.tokens"),
                       "--token_type", "char", "--cleaner", "none",
                       "--non_linguistic_symbols", str(out / "nlsyms.txt"),
                       "--remove_non_linguistic_symbols", "true"]
            if tokenization_backend == "cli":
                run_command(command, out, f"{side}_tokenize", cwd=out)
            else:
                token_tick = time.monotonic()
                token_lines = author_char_token_lines([r[field] for r in rows], out / "nlsyms.txt")
                (out / f"{side}.tokens").write_text("\n".join(token_lines) + "\n", encoding="utf-8")
                write_json(out / f"{side}_tokenize.api.json", dict(
                    actual_call="pinned CharTokenizer.text2tokens after exact -f 2- row split/join",
                    actual_module_path=str(ESP / "espnet2/text/char_tokenizer.py"),
                    source_sha256=sha256(ESP / "espnet2/text/char_tokenizer.py"),
                    equivalent_cli_argv=command, cli_executed_in_this_call=False,
                    field="2-", cleaner=None, token_type="char", space_symbol="<space>",
                    remove_non_linguistic_symbols=True, rows=len(rows), wall_seconds=time.monotonic() - token_tick))
            token_lines = (out / f"{side}.tokens").read_text(encoding="utf-8").splitlines()
            if len(token_lines) != len(rows):
                raise RuntimeError("Upstream tokenizer changed row coverage")
            (out / f"{side}.trn").write_text("".join(t + "\t" + a + "\n" for t, a in zip(token_lines, aliases)), encoding="utf-8")
    mapping = {}
    ref_tokens = (out / "ref.tokens").read_text(encoding="utf-8").splitlines()
    hyp_tokens = (out / "hyp.tokens").read_text(encoding="utf-8").splitlines()
    for i, (r, alias) in enumerate(zip(rows, aliases)):
        mapping[alias] = dict(utt_id=r["utt_id"], group_id=r["group_id"], speaker_id=r.get("speaker_id"),
                              reference=r["reference"], hypothesis=r["hypothesis"],
                              reference_token_count=len(ref_tokens[i].split()),
                              hypothesis_token_count=len(hyp_tokens[i].split()),
                              reference_tokens=ref_tokens[i].split(), hypothesis_tokens=hyp_tokens[i].split())
    write_json(out / "id_mapping.json", mapping)
    command = [str(SCTK / "bin/sclite"), "-r", str(out / "ref.trn"), "trn",
               "-h", str(out / "hyp.trn"), "trn", "-i", "rm"]
    if case_sensitive:
        command.append("-s")
    command += ["-o", "sgml", "stdout"] if minimal_output else ["-o", "all", "sgml", "stdout"]
    result, receipt = run_command(command, out, "sclite", cwd=out)
    native_text = result.stdout.decode("utf-8", errors="strict")
    systems = re.findall(r'<SYSTEM\b.*?</SYSTEM>', native_text, re.DOTALL)
    if len(systems) != 1:
        raise RuntimeError("Expected exactly one SCTK SGML SYSTEM")
    (out / "alignment.sgml").write_text(systems[0] + "\n", encoding="utf-8")
    scored = parse_sgml(native_text, mapping)
    evaluator = "E3_native_case_sensitive" if case_sensitive else "E2_native_default"
    for r in scored:
        r.update(evaluator=evaluator, scorer_version="stage08_actual_espnet_sctk_v1")
    records_path = out / "native_records.jsonl"
    records_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in scored), encoding="utf-8")
    group_counts = {}
    for group in groups:
        selected = [r for r in scored if r["group_id"] == group]
        counts = {k: sum(r[k] for r in selected) for k in ("N", "S", "I", "D", "C")}
        counts.update(utterances=len(selected), cer=100 * (counts["S"] + counts["I"] + counts["D"]) / counts["N"] if counts["N"] else None)
        group_counts[group] = counts
    summary = dict(evaluator=evaluator, grade=provenance["grade"], utterances=len(scored),
                   groups=group_counts, records_path=str(records_path), provenance=provenance,
                   macro_cer=sum(g["cer"] for g in group_counts.values()) / len(groups) if all(g["cer"] is not None for g in group_counts.values()) else None,
                   nonlinguistic_symbols_path=str(nls), nonlinguistic_symbols_sha256=nls_hash,
                   trn_sha256={side: sha256(out / f"{side}.trn") for side in ("ref", "hyp")},
                   denominator_changes=sum(r["native_denominator_changed"] for r in scored),
                   command=command, start_utc=start, end_utc=utc_now(), wall_seconds=time.monotonic() - tick,
                   gpu_seconds=0, case_sensitive=case_sensitive,
                   tokenization_backend="exact_trn_reuse" if trn_input_dir is not None else tokenization_backend,
                   output_reports="sgml stdout" if minimal_output else "all sgml stdout",
                   speaker_aliases="Reversible group bookkeeping only, not actual speaker identities")
    write_json(out / "native_summary.json", summary)
    return dict(records=scored, records_path=str(records_path), summary=summary, output_dir=str(out))
