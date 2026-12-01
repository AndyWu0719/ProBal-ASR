<p align="center">
  <a href="https://yuegroup.hkust.edu.hk/home"><img src="figures/owl_seal_banner.png" alt="Optical Wireless Lab (OWL) and Sustainable &amp; Efficient AI Lab (SEAL), HKUST" width="640"></a>
</p>

# ProBal-ASR: Paired Measurement of Training Progress for Language-Balanced Multilingual CTC Training

**Dongjun Wu, Wenhui Ou, Yijian Wu, Yu Sen To, Qiawei Zheng, and C. Patrick Yue** &nbsp;·&nbsp; dwubf@connect.ust.hk

[Lab (OWL)](https://yuegroup.hkust.edu.hk/home) · [Prof. C. Patrick Yue](https://ece.hkust.edu.hk/eepatrick) · Paper: *coming soon* · Checkpoints: *not released, see [below](#pretrained-checkpoints)*

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Python](https://img.shields.io/badge/python-3.11-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2%20%7C%20CUDA%2012.1-orange)

Code for **ProBal-ASR**, language-balanced multilingual CTC fine-tuning of self-supervised speech encoders (MMS-300M, XLS-R-300M).
The language weights are adapted with the FAMO controller (Liu et al., 2023) from each language's learning progress. ProBal-ASR changes how that
progress is measured: each language's loss is measured again after the shared update **under the random state replayed from the first
measurement**, so the change reflects learning rather than the noise of SpecAugment, dropout and LayerDrop.

<p align="center">
  <a href="figures/method_overview.png"><img src="figures/method_overview.png" alt="Figure 1 of the paper: one ProBal-ASR update in four steps. Before measurement, shared-model update, paired after measurement with the same batch and replayed random state, feedback and task update" width="720"></a>
  <br>
  <sub>Figure 1 of the paper: one ProBal-ASR update. The numbers in the figure are illustrative. Click the figure to enlarge.</sub>
</p>

## Key results

Dev split, six language-corpus groups per set, scoring profile E2 (pinned ESPnet and SCTK defaults). MCER: macro CER over the groups; WCER: worst group;
PCER: pooled CER (lower is better). Mean over seeds (MMS-Set1: 5, XLS-R-Set1: 3). Step time is relative to ERM (MMS-Set1). One GPU type (NVIDIA H20).

| Method | Step time | MMS MCER | MMS WCER | MMS PCER | XLS-R MCER | XLS-R WCER | XLS-R PCER |
|---|---|---|---|---|---|---|---|
| ERM | 1.00 | 22.81 | 53.05 | 12.04 | 23.52 | 55.33 | 12.30 |
| CTC-DRO | 1.00 | 22.24 | 52.39 | 12.15 | 22.24 | 51.62 | 11.98 |
| CAGrad | 1.49 | 23.10 | 55.52 | 12.33 | - | - | - |
| FAMO (independent measurement) | 1.23 | 27.96 | 74.19 | 13.91 | 28.96 | 82.24 | 14.18 |
| FAMO-Eval (deterministic measurement) | 1.47 | 21.57 | 48.55 | 12.15 | 21.94 | 49.46 | 12.46 |
| **ProBal-ASR (paired measurement)** | 1.23 | **21.55** | **46.84** | 12.40 | 22.15 | **47.95** | 12.79 |

## Installation

Tested: Python 3.11.6, PyTorch 2.1.2 with CUDA 12.1 wheels, NVIDIA H20. Needs `python3.11`, a C compiler and `make` (NIST SCTK is built from
`third_party/sctk`), and network access to GitHub, pypi.org and download.pytorch.org. Exact pins are in [`env/h20/`](env/h20/).

```bash
python3 scripts/prepare_dependencies.py                 # fetch and verify pinned ESPnet and SCTK sources
bash env/h20/install.sh $HOME/venvs/probal            # creates a NEW virtual environment; refuses to overwrite
source $HOME/venvs/probal/bin/activate
export PYTHONDONTWRITEBYTECODE=1 PROBAL_ROOT=$PWD
export PROBAL_DATA_ROOT=/your/data PROBAL_MODEL_ROOT=/your/models PROBAL_OUTPUT_ROOT=/your/outputs PROBAL_CACHE_ROOT=/your/cache
export PROBAL_SCTK_ROOT="$VIRTUAL_ENV/share/probal-sctk"
export PATH="$PROBAL_SCTK_ROOT/bin:$PATH"
python env/doctor.py                                  # expects Python 3.11.6, torch 2.1.2+cu121, s3prl 0.4.18; prints status PASS
```

`third_party/espnet` (patched ESPnet) is put on the import path by the scripts; ESPnet is not installed separately. Keep `PROBAL_OUTPUT_ROOT`
and the other roots outside the source tree.

## Data and pretrained encoders

Reconstruct the utterance lists locally from the pinned ML-SUPERB audio and transcripts. Split definitions are in [`configs/sets/`](configs/sets/). Source corpora keep their licenses (see [`NOTICE`](NOTICE)).

```bash
# 1. pretrained encoders at the exact revisions, copied or converted into $PROBAL_MODEL_ROOT/pretrained/
python scripts/prepare_encoder.py --encoder mms
python scripts/prepare_encoder.py --encoder xlsr

# 2. Set1 audio: ML-SUPERB 2.0, `eighth_version.zip` of ftshijt/mlsuperb_8th at revision 3f855b3b3d148b5d9b7e77cc659e187c21019667 (about 30 GB)
huggingface-cli download ftshijt/mlsuperb_8th eighth_version.zip --repo-type dataset \
    --revision 3f855b3b3d148b5d9b7e77cc659e187c21019667 --local-dir /your/downloads
# Extract the archive under PROBAL_DATA_ROOT; point --source-root to the directory containing fleurs/, commonvoice/, etc.
python scripts/prepare_data.py --set set1 --source-root "$PROBAL_DATA_ROOT/eighth_version"
```

- `facebook/mms-300m` is CC-BY-NC-4.0; `facebook/wav2vec2-xls-r-300m` is Apache-2.0. For XLS-R the two legacy weight-norm tensors are renamed to
  PyTorch 2.1's parametrization names (429 tensors, values unchanged).
- Set1 = Czech, Mandarin, Min Nan, Polish, Romanian, Spanish (Common Voice, FLEURS, M-AILABS, VoxForge). Split sizes D_fit / control / dev / test = 3075 / 762 / 651 / 621.
- Prepare Sets 2–5 with the same command and the corresponding `--set` value.
  `scripts/audit_data.py` checks exact overlap between splits.

## Training

A run configuration is composed from an encoder, a language set, a method and a protocol:

```bash
python scripts/make_config.py --encoder mms --set set1 --method ProBal --seed 0 \
    --protocol configs/protocols/default.json --hparams my_hparams.json --output $PROBAL_OUTPUT_ROOT/cfg.json
CUDA_VISIBLE_DEVICES= python scripts/initialize.py --config $PROBAL_OUTPUT_ROOT/cfg.json     # CPU: shared initial state, written once
python scripts/train.py --config $PROBAL_OUTPUT_ROOT/cfg.json --validate-only
CUDA_VISIBLE_DEVICES=<idle-gpu> python scripts/train.py --config $PROBAL_OUTPUT_ROOT/cfg.json        # add --resume to continue
```

Methods (`--method`): `ERM`, `CTC-DRO`, `CAGrad`, `FrozenLogits`, `MAFA`, `FAMO` (independent measurement), `FAMO-Eval` (deterministic measurement), `FAMO-K` (four independent measurements), `ProBal`
(paired measurement), and `FreshPaired` (fresh paired measurements). The controller is `FamoWeights` in `src/gaptune_stage04_weights.py`; the measurement protocols are `update()` in
`src/probel_stage10_feedback.py`. Exactly one GPU is used per run.

**The hyper-parameters of the reported runs are not included.** The configuration skeletons in `configs/` leave them as `null` and
`make_config.py` stops and lists what is missing. You provide them in a JSON file (`--hparams`) with this structure:

| Key | Meaning |
|---|---|
| `common.lr`, `common.weight_decay` | optimizer settings of the encoder and CTC head (Adam) |
| `common.grad_clip` | global gradient-norm clip |
| `common.lr_schedule` | list of `const` or `linear` segments, each ending at update `until` (see `src/gaptune_stage06c_protocol.py`) |
| `S5` (ProBal, FAMO, FAMO-Eval): `xi_lr`, `gamma` | learning rate and decay of the language-weight logits |
| `M2` (CTC-DRO): `eta_q`, `alpha` | group-weight step size and smoothing |
| `CAGrad`: `cagrad_c` | conflict-avoidance strength, in [0, 1) |
| `MAFA`: `mafa.alpha`, `mafa.task_lr` | MAFA controller settings |

## Inference and evaluation

```bash
CUDA_VISIBLE_DEVICES=<idle-gpu> python scripts/decode.py --config $PROBAL_OUTPUT_ROOT/cfg.json \
    --checkpoint <run dir>/latest_resume.pth --split dev --output $PROBAL_OUTPUT_ROOT/decode        # greedy CTC; needs the run's config
python scripts/score.py --set set1 --predictions $PROBAL_OUTPUT_ROOT/decode/utterances.jsonl --output $PROBAL_OUTPUT_ROOT/score
python scripts/lid.py   --set set1 --predictions $PROBAL_OUTPUT_ROOT/decode/utterances.jsonl --output $PROBAL_OUTPUT_ROOT/lid.json
```

A finished run keeps its final weights in `<run dir>/checkpoints/endpoint.pth`; `latest_resume.pth` is the rolling checkpoint. Scoring profiles:
E0 research text; E1 case-normalized; **E2 pinned ESPnet and SCTK defaults (primary)**; E3 as E2 with `sclite -s`. Output: per-utterance integer S/D/I/N and the macro,
pooled and worst-group CER; `lid.py` adds the strict-prefix language-identification accuracy.

## Quick check with toy settings

`configs/toy/hparams_toy.json` holds **toy values that only check that the pipeline runs end to end**. They are not tuned and are not the values behind
the results above. The toy setup was run on a fresh environment built with `env/h20/install.sh`, freshly prepared encoder and audio directories, and one idle H20:
`make_config.py` (with `--hparams configs/toy/hparams_toy.json`), `initialize.py`, `train.py --stop 2` (two updates), `decode.py --split dev` (651 utterances), `score.py`, `lid.py`.
After two updates the model has learned nothing (CER above 100%), so the numbers are meaningless; what the check shows is that every step and file format works.

```bash
python scripts/make_config.py --encoder mms --set set1 --method ProBal --seed 0 --protocol configs/protocols/default.json \
    --hparams configs/toy/hparams_toy.json --output $PROBAL_OUTPUT_ROOT/cfg.json
CUDA_VISIBLE_DEVICES= python scripts/initialize.py --config $PROBAL_OUTPUT_ROOT/cfg.json
CUDA_VISIBLE_DEVICES=<idle-gpu> python scripts/train.py --config $PROBAL_OUTPUT_ROOT/cfg.json --stop 2
python -m pytest -q --capture=sys tests                 # CPU tests of the schedule and of the configuration pipeline
```

## Repository layout

```text
src/ scripts/ shared/    training, decoding, scoring, data preparation code
vendor/                  pinned source hashes and ESPnet patches
third_party/             ESPnet and NIST SCTK sources generated by prepare_dependencies.py
configs/                 encoder and language-set definitions, method and protocol skeletons, toy hyper-parameters
env/                     pinned environment, installer, environment check
docs/                    preregistered comparison excerpts
figures/                 images used in this README
tests/                   CPU tests
```

[Supplementary experiment instructions](docs/supplementary-experiments.md) cover the diagnostics, training budgets and controls. Use [`scripts/paired_statistics.py`](scripts/paired_statistics.py) for confidence intervals and across-cell tests. The comparisons and their directions are recorded in [`docs/preregistration.md`](docs/preregistration.md).

## Pretrained checkpoints

**Trained checkpoints are not released.** The training data of the Set1 runs includes VoxForge recordings (GPL), other sets include further corpora whose licenses
have not been reviewed, and MMS-300M is CC-BY-NC-4.0. Whether those terms extend to fine-tuned weights has not been determined.
A placeholder page on Hugging Face links back here: <https://huggingface.co/AndyWu0719/ProBal-ASR>.

## Reproducibility and limitations

- For the reported runs, supply the settings in Section IV and Appendix C using `--hparams`. The repository includes the paired statistics script; the original run logs are held separately.
- Results come from one GPU type (NVIDIA H20) and are not claimed to be bitwise reproducible on other hardware.
- Exact reproduction would also need the original initial model states, which are not distributed; `scripts/initialize.py` writes new ones.
- The dev results above are not confirmatory. See the paper for the pre-specified analyses.

## Citation

The paper is in preparation. Until it is available:

```bibtex
@misc{probal_asr,
  title  = {{ProBal-ASR}: Paired Measurement of Training Progress for Language-Balanced Multilingual {CTC} Training},
  author = {Wu, Dongjun and Ou, Wenhui and Wu, Yijian and To, Yu Sen and Zheng, Qiawei and Yue, C. Patrick},
  note   = {In preparation},
  year   = {2026}
}
```

## License and acknowledgements

Code: Apache-2.0 ([`LICENSE`](LICENSE)). Third-party code, data and model weights keep their own licenses; see [`NOTICE`](NOTICE) and `licenses/`.
The FAMO controller follows [FAMO](https://github.com/Cranial-XIX/FAMO) (Liu et al., 2023); baselines are ports of [CAGrad](https://github.com/Cranial-XIX/CAGrad),
[CTC-DRO](https://github.com/Bartelds/ctc-dro) and MAFA (Xue et al., Interspeech 2021). Built on [ESPnet](https://github.com/espnet/espnet),
[s3prl](https://github.com/s3prl/s3prl), NIST SCTK and the ML-SUPERB 2.0 data lists.

## Contact

Dongjun Wu, dwubf@connect.ust.hk. [Optical Wireless Lab (OWL)](https://yuegroup.hkust.edu.hk/home), led by
[Prof. C. Patrick Yue](https://ece.hkust.edu.hk/eepatrick), Department of Electronic and Computer Engineering, HKUST, and Sustainable &amp; Efficient AI Lab (SEAL).
