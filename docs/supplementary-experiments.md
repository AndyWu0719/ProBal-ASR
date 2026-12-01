# Supplementary experiments

Supply optional fields as a JSON object via `make_config.py --settings FILE`. Use a distinct `--run-id` for each trajectory. The scripts read supporting measurements from the user's own training outputs.

| Experiment | Entry point or settings |
| --- | --- |
| Fixed-state diagnostics | Keep snapshots via `keep_state_steps`. Run `scripts/diagnose_h20.py --source-config CFG --step STEP --output DIR` on the corresponding full state. |
| Shadow readings | Set `shadow_every=50` and `shadow_k=4` on paired or independent MMS–Set1 runs. Use IDs `D3-mms-set1-{ProBal,FAMO}-s{seed}` for `scripts/summarize_shadow.py --root DIR --out DIR`. |
| Fresh paired / frozen logits | Choose `--method FreshPaired` or `--method FrozenLogits`. |
| Noise injection / static weights | Run `scripts/mechanism_inputs.py --shadow-windows D3_windows.csv --output ni.json` or `--paired-run-root DIR --output sw.json`. For static weights supply the five original paired trajectories as `A2-mms-set1-ProBal-s{seed}/updates.jsonl`. Pass the resulting settings to ProBal or ERM respectively. |
| Regularization off | Set `randomness_strength=0`. |
| 4,900-update continuation | Use `configs/protocols/continuation.json` with the 4,000-update ERM/CTC-DRO parent. The continuation script below builds the child's config from the completed parent receipt. |
| 5,800-update stretched schedule | For MMS–Set1 ERM or CTC-DRO, use `configs/protocols/stretched.json` and settings `{"steps":5800,"schedule_variant":"standard_stretched"}`. |
| Appendix I reconstruction | For MMS–Set2 or XLS-R–Set3 use `configs/protocols/accumulation.json` with `{"steps":3000,"sampler":"accum_single_group_v1","accum_batches":16,"schedule_variant":"constant_after_warmup","lr_warmup_updates":0,"devloss_interval":75}`. |

For a continuation, run `python scripts/make_continuation.py --parent-config CFG --run-id NEW_ID --output NEW_CFG`, then train with `NEW_CFG`. The endpoint, accepted update log and configuration identity are checked on restore.

`scripts/paired_statistics.py --spec SPEC.json --out SUMMARY.json` takes per-utterance integer error counts and computes paired intervals, cell-wise signed-rank tests, and Holm-adjusted results. The JSON input schema is in its module docstring. Include the same seeds for all methods in a comparison. For FAMO-K against ProBal use seeds 0–2 of both. For the registered family supply all seven cells and the three hypotheses. See [preregistration excerpts](preregistration.md).

Run the CPU configuration tests with `python -m pytest --capture=sys`. These tests exercise setup and admission of configurations without running acoustic training.
