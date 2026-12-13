# R53 NVFP4 attribution on Qwen3.5-9B: reproduction pack

**Result.** In run R53 on Qwen3.5-9B, `B5_soscale_d05`, our local reimplementation of
SoScale with GPTQ (damping 0.05), reaches a worst-domain KL ratio of **0.4265**. That is
**−57.35 %** against the NVFP4 absmax baseline `N0_absmax` (paired 95 % CI −59.50 % to −54.46 %;
3 calibration seeds, 16 × 8,192-token windows per domain on WikiText-2, C4 and code).
Fixed activation-derived scale grids combined with GPTQ d05 are statistically
indistinguishable from each other, including our own CovBias grid. CovBias adds no
measurable benefit over the plain fixed grids. On HumanEval-164 the CovBias arm was run
with a single calibration seed, and every Holm-adjusted McNemar p-value is 1.0, so no
downstream difference is shown. Our CUDA cross-checks on NVIDIA L4 were limited to
12,288 calibration tokens per seed and are not comparable with the MLX run.

This repository is a **pure offline reproduction measurement pack** containing aggregate numbers
and statistical checks only. It ships no model weights, no prompts, no completions, no corpus
text, no packed inference kernels, and makes no production latency or deployment claims.

## Reproduce

```sh
make reproduce
```

Python 3.10+ is required. NumPy is optional. With NumPy installed, the paired bootstrap
is replayed draw for draw. Without NumPy, an independent standard-library bootstrap
cross-checks the intervals to within 1.5 percentage points. The run takes about a second
on a laptop CPU and needs no GPU.

Expected output (NumPy installed, last lines):

```text
[PASS] exact bootstrap replay, 20,000 draws, seed 510051 (152 intervals)  (max abs err 5.6e-14)
...
[PASS] headline: HumanEval-164, 1 seed, every Holm p = 1.0

PASS: 28/28 checks
B5_soscale_d05 worst-domain KL ratio 0.4265 (-57.35 % vs N0_absmax, 95% CI -59.50 to -54.46 %)
```

Without NumPy the exact replay is reported as `SKIP` and the summary reads `PASS: 27/27 checks`.
Other targets:

| Command | Purpose |
|---|---|
| `make self-test` | Synthetic CPU fixtures for McNemar, Holm, Wilson, quantiles and the bootstrap |
| `make reproduce-strict` | Same as `reproduce`, but fails if NumPy is missing |
| `make test` | Release hygiene tests (paths, wording, file set) plus both runs above |

## What `reproduce.py` verifies

1. SHA-256 of `data/MASTER_METRICS.json` against `data/MASTER_METRICS.sha256.txt`.
2. Shapes: 12 arms × 3 seeds × 16 windows × 3 domains, all finite. BF16 is exactly 0.
3. Restore receipts: weight difference 0.0 and KL 0.0 against the teacher computed before quantization, for all 36 seed/arm pairs.
4. Domain mean KL, worst-domain ratios and all 140 reported percentage contrasts, recomputed from per-window KL.
5. The 152 corresponding release-table rows.
6. Crossed paired bootstrap with 20,000 draws and seed 510051. Seeds are resampled jointly and windows independently per domain. Both maxima are recomputed in every draw.
7. HumanEval-164: Wilson intervals, exact two-sided McNemar p and the Holm step-down adjustment.
8. The counts quoted in [ERRATA.md](ERRATA.md).
9. The 12,288-token scope of every CUDA L4 source.

## Arms

All quantized arms use the same packed size: 3,888,120,608 bytes, i.e. a 4.5-bit payload
per weight plus one FP32 global scale per projection, with +0.000 bpw against `N0_absmax`.

| Arm | Worst-domain KL ratio vs N0 | 95 % CI | Scale choice |
|---|---:|---:|---|
| `N0_absmax` | 1.0000 | — | absmax, round-to-nearest |
| `B1_4over6_exact` | 1.0136 | 0.9702 – 1.0751 | Four Over Six, block MSE |
| `B4_gptq_d05` | 0.5611 | 0.5242 – 0.6022 | absmax + GPTQ |
| `R53_eqH_absmax_gptq_d05` | 0.5636 | 0.5274 – 0.6050 | absmax + GPTQ, domain-equalized H |
| `B3_grid_gptq_d05` | 0.4531 | 0.4305 – 0.4952 | local-Hessian 16×16 grid (ModelOpt-style, local reimplementation) + GPTQ |
| `HScale_grid_gptq_d05` | 0.4480 | 0.4266 – 0.4828 | diag(H) grid + GPTQ |
| `CovBias_unnorm_gptq_d05` | 0.4487 | 0.4299 – 0.4985 | CovBias grid, raw moments + GPTQ |
| `CovBias_pooled_gptq_d05` | 0.4528 | 0.4313 – 0.5112 | CovBias grid, pooled moments + GPTQ |
| `R52_covbias_gptq_d05` | 0.4505 | 0.4303 – 0.5086 | CovBias grid, normalized six-view + GPTQ |
| `R53_eqH_covbias_gptq_d05` | 0.4514 | 0.4297 – 0.4940 | CovBias grid + GPTQ, domain-equalized H |
| `B5_soscale_d05` | **0.4265** | 0.4050 – 0.4554 | SoScale (local reimplementation), scale chosen jointly with GPTQ |

Selected paired worst-domain contrasts (pointwise 95 % intervals, no multiplicity adjustment):

| Arm | Baseline | Δ % | 95 % CI |
|---|---|---:|---:|
| `B5_soscale_d05` | `N0_absmax` | −57.35 | −59.50 to −54.46 |
| `B5_soscale_d05` | `B4_gptq_d05` | −23.99 | −25.44 to −18.86 |
| `B5_soscale_d05` | `B3_grid_gptq_d05` | −5.87 | −11.59 to −3.33 |
| `B5_soscale_d05` | `HScale_grid_gptq_d05` | −4.79 | −9.74 to −1.96 |
| `R52_covbias_gptq_d05` | `B3_grid_gptq_d05` | −0.57 | −1.98 to +7.15 |
| `R52_covbias_gptq_d05` | `HScale_grid_gptq_d05` | +0.57 | −0.73 to +9.05 |
| `R53_eqH_covbias_gptq_d05` | `R52_covbias_gptq_d05` | +0.20 | −5.21 to +1.13 |
| `R53_eqH_absmax_gptq_d05` | `B4_gptq_d05` | +0.45 | −0.46 to +1.53 |

The fixed-grid arms all land between 0.448 and 0.453, and every pairwise interval among
them contains zero. Most of the improvement over `B4_gptq_d05` comes from moving away
from absmax scales. Which fixed grid is used does not measurably matter. Equalizing the
Hessian across domains has no measurable effect either.

## HumanEval-164 (one seed)

Run R52 used calibration seed 5101 only. Pass@1 with Wilson 95 % intervals:
BF16 70.73 % (116/164), `N0_absmax` 64.63 %, local-Hessian grid 69.51 %,
CovBias mix without GPTQ 70.12 %, GPTQ absmax at damping 0.01 67.07 % and
`R52_covbias_gptq_d05` 68.29 %. The GPTQ absmax comparison therefore mixes two damping
values.
Exact McNemar tests of `R52_covbias_gptq_d05` against five controls give
p = 0.345, 0.832, 0.648, 0.832 and 0.481. After Holm adjustment, all are 1.0.
`B5_soscale_d05` has no downstream result yet.

## Data

`data/MASTER_METRICS.json` holds:

- per-window KL for every arm, seed and domain
- the values reported by the original run
- the matching release-table rows
- HumanEval counts and paired discordant counts
- SHA-256 receipts of the runner, model files, dataset manifest and per-arm result files

The packed checkpoints themselves are not distributed. Only their digests are listed.

## Read before citing

- [LIMITATIONS.md](LIMITATIONS.md): scope, statistics and what is not claimed
- [ERRATA.md](ERRATA.md): two corrected measurement errors in earlier runs (HumanEval detokenization; restore check R43–R49)
- [NOTICE](NOTICE): third-party model and dataset licenses
- [AI_USE.md](AI_USE.md), [SECURITY.md](SECURITY.md), [CITATION.cff](CITATION.cff)

## License

The code and documentation are licensed under Apache-2.0 ([LICENSE](LICENSE)). The licenses of the
models and datasets are separate and listed in [NOTICE](NOTICE).
