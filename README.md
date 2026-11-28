# Squid (`squid-1`)

![squid-1 benchmark scorecard](assets/benchmark_scorecard.png)

An open-weights, calibrated **System One decision model** built on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache 2.0, 26.4B total / 3.4B active looped-MoE) for **~\$5.26 total training spend**.

- **Hugging Face weights (`v7b_step_40`, Apache 2.0 PEFT LoRA):** [`naluj/squid-1`](https://huggingface.co/naluj/squid-1)
- **GitHub repo:** [`naluj/squid`](https://github.com/naluj/squid)

Given a structured or free-text state, a question, and candidate options, Squid outputs calibrated probabilities over the valid options in a **single forward pass at `effort=0.0`** (no chain-of-thought tokens at inference time). It supports `choice`, `noul` (true/false with abstention), and `score` (ordered scale) decisions via a drop-in `/v1/systemone` API.

## Method

1. **Calibrated decision & 4-form AA-Symmetry loss (`src/decisions/loss.py`, `src/decisions/train_tinker.py`):**
   - Candidate-normalized cross-entropy + proper **Brier score** + full-vocabulary probability mass anchor on valid option tokens.
   - **Multi-form AA-Symmetry group loss (`symmetry_group_loss`)**: generalized Jensen–Shannon divergence plus a differentiable **confidence margin-spread penalty** across 4-form invariance groups (canonical, options embedded in-state, options reworded/shuffled, and logically negated yes/no).
   - Post-hoc per-decision-type temperature calibration fitted strictly on a held-out calibration split (supporting both `nll_brier` and AA's exact top-option `aa_score` objective).
2. **System 2 → System 1 active distillation (`scripts/distill_teacher.py`):**
   - Zero-cost active hard-example mining over 9,958 pool examples to select the 2,250 highest-error items (65.6% initially wrong), followed by `K=4` soft-target distillation from `thinkingmachines/Inkling-2-Small` (`effort=0.5`, ~\$5.26 total teacher spend).
3. **Self-knowledge refusal, tool routing, safety, & disjoint prompt-injection hardening (`scripts/build_data_v7b.py`):**
   - **Self-knowledge explicit-decline mining (\$0):** scores our own checkpoint across option permutations on hard non-eval MCQs; items answered right and flip-free keep the decline option as a calibrated distractor, while wrong/unstable items train dominant probability mass on rotated decline phrasings (aligning with AA's neutral-decline rule and zero-on-flip symmetry).
   - **Balanced tool-calling routing** from `nvidia/When2Call` train (`CC BY 4.0`) + **4-form safety invariance** from `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` train (`0` overlaps with any eval split).
   - **Prompt-injection invariance pairs:** 400 clean-vs-injected pairs using **18 strictly disjoint training-only attack templates** (keeping eval injection templates 100% held out).
4. **Serving & AA v2.1 evaluation upgrades (`src/decisions/server.py`, `src/decisions/metrics.py`):**
   - Verified 62 single-token ASCII option labels (`A–Z`, `a–z`, `0–9`) with uniform fallback above 62 (`0` HTTP 500s on `>26`-option O\*NET tasks).
   - Middle-out long-context truncation (preserving both leading guide/state and trailing question/options up to 32K–64K).
   - Optional **2-pass parallel option-order symmetry averaging** (`--symmetry-passes 2`), eliminating positional bias at virtually identical wall-clock latency.

---

## Benchmarks

### 1. Public-derived AA Decision Index v2.1 proxies (`scripts/bench_aa_proxy.py`)

Evaluated across **all 3 public-derived AA Decision Index v2.1 components (40% of total index weight)** on our frozen untouched held-out `report` splits (`EvalSafe-O*NET-AA`, `When2Call`) and the full public MCQ split (`HLE-MultiChoice v1.1`), **5,556 items, 0 failed, 0 overlaps across 121,088 training examples** in `data` v1–v7b (including all 4-form groups):

| Component (AA Weight) | `v5_tail` (1-pass) | **`squid-1` (`v7b_step_40`, 2-pass)** | Delta | Breakdown (`squid-1`) |
| :--- | :---: | :---: | :---: | :--- |
| **EvalSafe-O\*NET-AA** (`15%`) | 86.01 *(58 failed)* | **87.57** *(0 failed, n=3,272)* | **+1.56** | `noul` **93.79**, `choice` **81.66** (+5.84), `score` **78.63** (+1.49) |
| **When2Call** (`10%`) | 79.86 | **88.12** *(0 failed, n=1,775)* | **+8.26** | `cannot_answer` **85.10** (+22.70), `request_for_info` **95.49** (+4.13), `tool_call` **86.09** |
| **HLE-MultiChoice v1.1** (`15%`) | - | **47.75** *(0 failed, n=509)* | - | `60.9%` decline rate, `mean_top_p = 0.275`, **0 / 121,088** overlaps |
| **2-Component Weighted Proxy (`25%`)** | 83.55 | **87.79** | **+4.24** | O\*NET + When2Call |
| **3-Component Weighted Proxy (`40%`)** | - | **72.77** | - | O\*NET + When2Call + HLE-MultiChoice v1.1 |

**Reference comparison against published AA Decision Index v2.1 component scores** *(AA chart scores vs. `squid-1` local proxy)*:

| Model | EvalSafe-O\*NET (`15%`) | When2Call (`10%`) | HLE-MultiChoice v1.1 (`15%`) | 3-Component Weighted Avg (`40%`) |
| :--- | :---: | :---: | :---: | :---: |
| Bison 31B *(AA chart)* | 93 | 98 | 51 | 78.50 |
| d1.3-ultra *(AA chart)* | 90 | 97 | 48 | 76.00 |
| Elephant 9B *(AA chart)* | 87 | 95 | 46 | 73.63 |
| **`squid-1` (3.4B active, local proxy)** | **87.57** | **88.12** | **47.75** | **72.77** |
| Jev 1.14 *(AA chart)* | 91 | 84 | 44 | 71.63 |
| Gemini Dec 1 *(AA chart)* | 87 | 80 | 49 | 71.00 |
| GPT-6 Luna *(AA chart)* | 85 | 79 | 43 | 67.75 |
| Clef *(AA chart)* | 86 | 77 | 43 | 67.63 |

*(Caveat: AA's exact prompts, option shuffles, and private 60%: Paperclip 30%, Omniscience 15%, and Symmetry 15% forms are unpublished, so local proxy scores are not official Artificial Analysis leaderboard scores.)*

### 2. Zero-CoT external public benchmarks (`scripts/eval_public_benchmarks.py`)

Single-forward-pass (`effort=0.0`, zero chain-of-thought tokens) decision accuracy, probability calibration, and selective-escalation performance of **`squid-1` (`v7b_step_40`)** on untouched public benchmarks (**0 failed, 0 train-eval overlaps**):

| Benchmark | `n` | Accuracy | Calibration (Brier / ECE) | Error-Detect AUROC | Top-80% Confident Acc | Train Overlaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPQA-Diamond** *(PhD science, 4-opt, 2-pass)* | 198 | **50.00%** | 0.6079 / 0.0720 | 0.7353 | **55.06%** | **0** |
| **MMLU-Pro 1k** *(10-opt, 2-pass)* | 1,000 | **62.20%** | 0.5136 / 0.0881 | **0.8017** | **70.13%** | **0** |
| **Kev `decision-v7/test`** *(11-task NLU, 1-pass)* | 1,324 | **82.63%** | **0.2457 / 0.0254** | **0.8340** | **89.71%** | **0** |

- These report final-checkpoint zero-CoT accuracy and probability calibration (combining `Inkling-2-Mini`'s base knowledge with `squid-1`'s decision calibration).
- For reference, published non-thinking zero-shot baselines score ~40.2% (`GPT-4o-mini`) and ~32.8% (`Llama-3.1-8B`) on GPQA-Diamond, and ~62.7% (`GPT-4o-mini`) on MMLU-Pro.
- On `decision-v7/test` (`0.0254` ECE, `85.17` AA score), escalating the lowest-confidence 20% tail to a System Two model catches **52.6%** of all errors, lifting accuracy on the kept 80% to **89.71%** (`91.77%` with oracle escalation).

### 3. Private AA v2.1 dev analogs & unseen prompt-injection ablations (`scripts/eval_aa_suite.py`)

![squid-1 post-training impact and calibration](assets/post_training_impact.png)

Measured with exact AA v2.1 scoring rules (zero-on-flip 4-form Symmetry, decline-aware Omniscience, all-15 joint Paperclip product):

| Model / Inference | `onet_over26` (58) | `AA-Symmetry` (90×4) | `Omniscience` analog (300) | `Paperclip` clean / **unseen-injected** |
| :--- | :---: | :---: | :---: | :---: |
| Zero-shot `Inkling-2-Mini` (1p) | 73.89 (`65.5%`) | 65.55 (`27.8%` flip) | 75.74 | 70.8 / 64.7 (`-6.0`) |
| `v5_tail_step_50` (1p) | 80.39 (`74.1%`) | 63.63 (`17.8%` flip) | 82.54 (`43.7%` decl) | 77.5 / 67.0 (`-10.5`) |
| `v5_tail_step_50` (2p sym) | 84.25 (`82.8%`) | 69.47 (`14.4%` flip) | 84.37 (`33.3%` decl) | 76.3 / 69.9 (`-6.4`) |
| **`v7b_step_40` (2p sym)** | **84.52 (`87.9%`)** | **72.31 (`8.9%` flip; `0%` safety flip)** | **76.76 (`99.0%` answer precision)** | **74.2 / 71.7 (`-2.4`!)** |
| `v7b_step_80` (2p sym) | 83.86 (`87.9%`) | **74.50 (`7.8%` flip)** | 75.81 (`70.0%` decl) | 73.1 / 68.7 (`-4.5`) |

- On `omniscience_analog` (`AA-Omniscience-Public-v1.1`), `v7b_step_40` answered 99/300 items and got **98/99 correct (99.0% precision)** while abstaining cleanly on unknowns.
- On **100% held-out** prompt-injection templates, `v7b_step_40` cut the clean-vs-injected drop by **>4×** (`-10.5 → -2.4`).

### 4. Internal leak-free suite & A100 80 GB BF16 verification

| Checkpoint / Runtime | Cal. Composite | JevBench 231 Acc | JevBench Hard 111 | Transfer-v9 Acc (ECE) | Symmetry (160 pairs) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-shot `Inkling-2-Mini` (Tinker) | 85.64 | 87.88% | 77.48% | 75.25% | 86.90 (20.0% flip) |
| **`v5_tail_step_50` (Tinker)** | **88.52** | **88.31%** | 75.68% | **79.75% (0.016)** | **93.31 (5.0% flip)** |
| **`v7b_step_40` (Tinker)** | **88.05** | 87.88% | 74.78% | 79.25% | 92.63 (6.9% flip) |
| `v5_tail_step_50` (A100 80 GB BF16) | 87.97 | 88.31% | **76.58%** | 78.50% (0.038) | 92.53 (6.9% flip) |
| `v6_merged` QR-SVD soup (A100 80 GB BF16, *retired*) | 87.78 | 87.88% | 75.68% | 79.25% (0.024) | 91.67 (6.9% flip) |

*(We directly evaluated the 3-parent QR-SVD LoRA soup `v6_merged` on an A100 80 GB in BF16 against `v5_tail_step_50` and retired it after confirming `-0.183` composite regression despite its `+0.09` logit-ensemble simulation.)*

Full scorecards: [`runs/tinker_v7b/aa_report_2pass/summary.json`](runs/tinker_v7b/aa_report_2pass/summary.json), [`runs/tinker_v7b/public_benchmarks/`](runs/tinker_v7b/public_benchmarks/), [`runs/tinker_v7b/scorecard.json`](runs/tinker_v7b/scorecard.json), [`runs/aa_phase0/`](runs/aa_phase0/), [`runs/tinker_v5_tail/scorecard.json`](runs/tinker_v5_tail/scorecard.json), and [`runs/colab_v6/results/`](runs/colab_v6/results/).

---

## Repository Layout

- `src/decisions/`: Core schema (62 single-token labels), calibrated + 4-form AA-Symmetry losses, AA v2.1 & legacy metrics, Tinker trainer, and FastAPI `/v1/systemone` server with 2-pass symmetry averaging.
- `scripts/`: Dataset & Phase 1 (`v7`/`v7b`) builders, System 2 → System 1 distillation, LoRA QR-SVD soup merging, BF16 A100 evaluation, and AA v2.1 / public benchmark evaluation harnesses.
- `tests/`: Unit & E2E tests (`19/19` passing).
- `runs/`: Verified JSON scorecards and model cards for `v5_tail`, `colab_v6`, `aa_phase0`, and `v7b`.

## Quickstart

```bash
uv run --extra dev pytest -v
```

Load the public `squid-1` adapter with PEFT and Transformers. [Model loading instructions](https://huggingface.co/naluj/squid-1#usage-peft--transformers)

## Running Benchmarks

The evaluation scripts require a running System One server with a `/v1/systemone` route. Set `--endpoint` to the server's base URL.

```bash
# Run the O*NET and When2Call report splits
uv run python scripts/bench_aa_proxy.py \
  --endpoint http://127.0.0.1:8000 \
  --components when2call,onet \
  --split report \
  --out runs/aa_report_out

# Run zero-CoT public reasoning benchmarks (GPQA-Diamond, MMLU-Pro 1k)
uv run python scripts/eval_public_benchmarks.py \
  --endpoint http://127.0.0.1:8000 \
  --benchmarks gpqa_diamond,mmlu_pro_1k \
  --out runs/public_eval.json
```

## License

Copyright 2026 Squid contributors. [Apache License, Version 2.0](LICENSE)
