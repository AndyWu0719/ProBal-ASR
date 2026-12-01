# Preregistered comparisons

The passages below reproduce the original Chinese wording of the design records for the main and held-out comparisons. The dates are the dates of the design records. The hashes identify the complete local source documents. These excerpts were prepared for code release.

The confirmatory family covers macro and worst-group error against FAMO and worst-group error against CTC-DRO. The signed-rank test is one-sided across the seven encoder–set cells. The records also specify a within-cell paired bootstrap and a two-sided comparison with FAMO-Eval.

## 2026-10-25 — Development protocol and held-out hypotheses

Source SHA-256: `87cf4d5eacd169eed7ec15339ffb711876922a1e3232e0ffd5482baed3968206`

- 主要比较（配对 seed，n=5）：
  - H1：ProBal vs FAMO（MCER、WCER）；
  - H3：ProBal vs FAMO-Eval（双侧）；
  - 次要：FAMO-Eval vs FAMO；ProBal vs ERM、CTC-DRO（固定 update 与算力匹配两种口径）。
- “明显”判定（设计 02 §2.5）：5 个 seed 中至少 4 个方向一致，且分层 bootstrap（seed 内重抽，再按语言重抽句子，10,000 轮）95% CI 不含 0。
- 词表只用训练集构建；文本规范化与 Set1 相同（NFC、合并空白、保留大小写与标点）。
- 方法：ERM、CTC-DRO、FAMO、ProBal（A2 触发条件追加时加 FAMO-Eval）；seed 0–2；4 个集合；共 48 个 run。初始状态：每个 (集合, seed) 用 `scripts/initialize.py` 新生成，同一 (集合, seed) 的所有方法共用一份。
- 主要假设族（Holm 校正，跨单元格 Wilcoxon 符号秩 + 分层 bootstrap，设计 02 §6）：H1 ProBal 优于 FAMO（MCER、WCER）；H2 ProBal 的 WCER 优于 CTC-DRO。对 CTC-DRO 的 MCER 做非劣效描述（界值 0.5 个百分点，仅描述）。

## 2026-10-26 — Seven held-out cells and paired inference

Source SHA-256: `442495b38d15033e978ae68e68920c057413b28890fd48b8a552d70402adb55c`

- 假设：沿用预注册 10-25 §4 的 H1、H2，以 1a+1b 合并的 7 个单元格（MMS Set2–5、XLS-R Set2–4）再做一次 Wilcoxon。
  - B-1a 单独（n=4）的分析照预注册 10-25 进行。
  - 事实说明：n=4 时 Wilcoxon 符号秩检验的最小单侧 p=0.0625，不可能低于 0.05。因此跨单元格检验里，只有设计 02 §6 中 n=7 的合并检验可能达到显著。这一点不改变 B-1a 的规则，论文中照实写明。
  - 检验方向：H1、H2 本身是有方向的假设，用单侧检验；同时报告双侧 p。H3（A2）按预注册 10-25 用双侧检验。
- 基本单位：同一 (集合, 编码器, seed) 下的配对差 Δ = CER_对照 − CER_ProBal，正值表示 ProBal 更好。同时报告百分点差与相对差。主指标 E2，E0 并列。
- 分层 bootstrap，10,000 轮，随机种子 20261026：
  1. 在单元格内有放回地重抽 seed；
  2. 对每个被抽中的 seed，在每种语言内有放回地重抽句子。两种方法用**同一组**重抽下标（配对）；
  3. 每种语言的 CER = Σ错误数 / Σ参考长度（来自 `score/E*_integers.csv` 的整数）；MCER 为各语言 CER 的平均，WCER 为最大值。
- 跨单元格：对单元格均值做 Wilcoxon 符号秩检验，并报告逐 seed 胜负计数。主要假设族用 Holm 校正（H1-MCER、H1-WCER、H2-WCER）。

