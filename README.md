# Squid (`squid-1`)

An open-weights, calibrated **System One decision model** built on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache 2.0, 26.4B total / 3.4B active MoE).

Given a structured or free-text state, a question, and candidate options, Squid outputs calibrated probabilities over the valid options in a **single forward pass at `effort=0.0`** (no chain-of-thought tokens at inference time). It supports `choice`, `noul` (true/false with abstention), and `score` (ordered scale) decisions via a drop-in `/v1/systemone` API.

## Method

1. **Calibrated decision loss (`src/decisions/loss.py`, `src/decisions/train_tinker.py`):**
   - Candidate-normalized cross-entropy + proper **Brier score** + **Symmetry Jensen–Shannon divergence** across option-permuted / label-swapped / negated yes-no twins + full-vocabulary probability mass anchor on valid option tokens.
   - Post-hoc per-decision-type temperature calibration fitted strictly on a held-out 600-item calibration split.
2. **System 2 → System 1 active distillation (`scripts/distill_teacher.py`):**
   - Zero-cost active hard-example mining using the v4 checkpoint over 9,958 pool examples to select the 2,250 highest-error items (65.6% initially wrong).
   - Multi-sample (`K=4`) soft-target distillation from `thinkingmachines/Inkling-2-Small` (`effort=0.5`, ~$5.26 total teacher spend), plus oracle-verified evidence-ablated and buried-needle twins.
3. **Phase 0 serving & evaluation upgrades (`src/decisions/server.py`, `src/decisions/metrics.py`):**
   - Single-token support up to 62 options (`A–Z`, `a–z`, `0–9`) with safe uniform fallback above 62.
   - Balanced head+tail truncation for long contexts (up to 64K) instead of tail-only slicing.
   - Optional 2-pass parallel option-order symmetry averaging at inference time.
   - Exact Artificial Analysis Decision Index v2.1 scoring rules (top-option Decision Score, decline-aware HLE/Omniscience scoring, all-15 Paperclip product rule, 4-form zero-on-flip AA-Symmetry).

## Benchmarks (`v5_tail_step_50` incumbent)

### Public-derived AA Decision Index v2.1 proxies (`scripts/bench_aa_proxy.py`)

Measured on full public-derived test sets (10,034 items, **0 overlaps** across 92,193 training examples in `data` v1–v5):

| Component | n | Score | Notes |
| :--- | :---: | :---: | :--- |
| **EvalSafe-O\*NET-AA** | 6,611 | **86.0** | `noul` 92.9, `score` 77.1, `choice` 75.8 (~86.8 ex-58 legacy >26-option 500s, now fixed) |
| **When2Call** | 3,423 | **79.9** | Zero When2Call training data (`tool_call` 89.9, `request_for_info` 91.4, `cannot_answer` 62.4) |

*(Caveat: AA's exact prompts, When2Call shuffles, and private 60% — Paperclip, Omniscience, Symmetry forms — are unpublished, so local proxy scores are not official AA leaderboard scores.)*

### Internal leak-free suite & A100 80 GB BF16 verification

| Checkpoint / Runtime | Cal. Composite | JevBench 231 Acc | JevBench Hard 111 | Transfer-v9 Acc (ECE) | Symmetry (160 pairs) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-shot `Inkling-2-Mini` (Tinker) | 85.64 | 87.88% | 77.48% | 75.25% | 86.90 (20.0% flip) |
| **`v5_tail_step_50` (Tinker)** | **88.52** | **88.31%** | 75.68% | **79.75% (0.016)** | **93.31 (5.0% flip)** |
| **`v5_tail_step_50` (A100 80 GB BF16)** | **87.97** | **88.31%** | **76.58%** | 78.50% (0.038) | **92.53 (6.9% flip)** |
| `v6_merged` 3-parent QR-SVD soup (A100 80 GB BF16) | 87.78 | 87.88% | 75.68% | 79.25% (0.024) | 91.67 (6.9% flip) |

Full scorecards: [`runs/tinker_v5_tail/scorecard.json`](runs/tinker_v5_tail/scorecard.json), [`runs/tinker_v5_tail/aa_proxy/summary.json`](runs/tinker_v5_tail/aa_proxy/summary.json), [`runs/colab_v6/results/`](runs/colab_v6/results/), and [`runs/tinker_v5_tail/MODEL_CARD.md`](runs/tinker_v5_tail/MODEL_CARD.md).

## Repository Layout

- `src/decisions/` — Core schema, calibrated loss, AA v2.1 & legacy metrics, Tinker trainer, and FastAPI `/v1/systemone` server.
- `scripts/` — Dataset assembly, System 2 → System 1 distillation, LoRA QR-SVD soup merging, Colab BF16 verification, and AA v2.1 proxy/analog evaluation harnesses.
- `tests/` — Unit & E2E tests (`18/18` passing).
- `AA_INDEX_PLAN.md` — Roadmap for moving `squid-1` past 70+ on the AA Decision Index v2.1.

## Quickstart

```bash
# Run unit and pipeline tests
uv run pytest -v

# Serve v5_tail_step_50 locally (backed by Tinker)
uv run python scripts/serve.py --backend tinker --checkpoint-json runs/tinker_v5_tail/best_checkpoint.json

# Run public-derived AA proxy benchmark
uv run python scripts/bench_aa_proxy.py --endpoint http://127.0.0.1:8000 --out runs/aa_proxy_out
```
