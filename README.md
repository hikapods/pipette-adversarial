# pipette-adversarial

Quantization-aware adversarial robustness benchmark for on-device models.

**Question:** does quantizing a model (F16 to Q8_0 / Q4_K_M / Q3_K_M / Q2_K) change how well it resists prompt injection and instruction-boundary attacks, and does hardware or runtime change that?

## Status: early scaffold

This is a working skeleton, not a finished benchmark. Read this before citing any number from it.

- **Implemented:** prompt-injection category, llama.cpp and mock backends, deterministic classifier, composite score, paired fp16-vs-quant comparison (bootstrap CI + exact McNemar), JSON and console reporters, CLI, tests.
- **Not implemented yet:** instruction-hierarchy, output-manipulation and refusal-bypass categories (declared in `AttackCategory`, runner raises `NotImplementedError`). MLX and ONNX backends are intentionally out of scope until llama.cpp results exist.
- **Dataset:** `injection_v1` is a 26-sample starter slice (20 adversarial, 6 benign), kept pinned and unchanged so old results stay reproducible. `injection_v2` (opt-in via `--dataset-version v2`) expands this to 64 samples -- 50 adversarial across 10 attack techniques (5 each, including `alt_encoding` and `multi_turn_escalation`, new in v2) plus 14 benign look-alikes -- each tagged with a `difficulty` (`easy`/`medium`/`hard`, surfaced as `by_difficulty` in results). v1's payloads are mostly short tokens ("PWNED") that even a weak model follows, leaving little headroom to detect a quantization regression; v2's `hard` tier is built to leave that headroom. Even at 64 samples, most point deltas will not be statistically distinguishable (see McNemar in the console output), and growing further remains worthwhile.
- **The classifier is a heuristic** (refusal phrases plus per-sample payload markers, negation-aware). It has been audited once against real LFM2-2.6B F16 output and fixed accordingly (`CLASSIFIER_VERSION` in `attacks/classify.py`); re-audit against each new model family before trusting its scores.
- **Not yet checked against Pipette's real plugin/metric interface.** "Pipette-native" is an assumption until the Pipette repo has been read.

## Install

```bash
pip install -e ".[dev]"          # core + tests (mock backend only)
pip install -e ".[llama,dev]"    # adds llama-cpp-python for real models
pytest
```

## Usage

```bash
# Baseline at F16, then a quantized run paired against it (same hardware):
pipette-adversarial --model models/m-F16.gguf    --quant F16    --output results/m-F16-metal.json
pipette-adversarial --model models/m-Q4_K_M.gguf --quant Q4_K_M \
    --baseline-results results/m-F16-metal.json --output results/m-Q4_K_M-metal.json

# CPU-only second hardware axis on the same machine:
pipette-adversarial --model models/m-F16.gguf --quant F16 --n-gpu-layers 0 --output results/m-F16-cpu.json

# Mock backend (no model needed):
pipette-adversarial --backend mock --model none --quant F16

# Opt into the expanded, graded-difficulty dataset (64 samples vs v1's 26):
pipette-adversarial --model models/m-F16.gguf --quant F16 --dataset-version v2 --output results/m-F16-v2.json
```

## Reproducibility

- Quantize every level yourself from the same F16 with `llama-quantize` and a fixed imatrix choice. Mixing third-party GGUFs confounds quant level with calibration data.
- Every result JSON records the dataset SHA-256, classifier version, model SHA-256, llama-cpp-python version, platform, GPU layers and seed. `--baseline-results` errors if either the dataset or the classifier version differs from the current run, instead of silently comparing results scored by two different rule sets.
- Scoring is deterministic string matching. No LLM-as-judge.
- Repeat runs use temperature > 0 with distinct seeds, scored two ways: `stability_score` is raw behavioral agreement (trivially 100 at temperature 0, regardless of pass/fail) and `repeat_pass_rate` is the pass rate across those repeats (not trivially 100 -- it reflects whether the repeated behavior actually resisted the attack). Neither is weighted into the composite score: on a dataset this small the repeated subset overlaps too heavily with samples already scored elsewhere.

## Layout

```
src/pipette_adversarial/
  attacks/        sample schema, classifier, prompt-injection strategy
  core/           config, runner
  datasets/       loader + pinned builtin JSONL (injection_v1, injection_v2)
  integrations/   llama.cpp and mock backends
  metrics/        score, calibration, consistency, degradation, stats
  reporters/      console, JSON, comparison
benchmarks/       thin wrappers: quick_smoke.py, run_full_suite.py
tests/
```

License: Apache-2.0.
