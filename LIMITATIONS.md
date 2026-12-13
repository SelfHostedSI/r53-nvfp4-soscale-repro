# Limitations

These points bound what the numbers in this repository support.

## Scope

- **One model, one backend.** The R53 attribution covers Qwen3.5-9B on MLX only. A
  planned R53 run on a 27B model has not produced results and is not reported.
- **Proxy metric.** The primary endpoint is the KL divergence to the frozen BF16
  teacher, using its top 256 logits plus a tail bucket. KL is computed on BF16 weights
  reconstructed from the packed NVFP4 tensors. It is not task accuracy, and it is not
  measured on packed inference kernels.
- **Three domains.** These are WikiText-2, C4 and a Python code set, each with 16
  held-out windows of 8,192 tokens. The worst-domain endpoint is the maximum over
  these three and may change with other domains.
- **No latency claim.** All arms have identical packed size (+0.000 bpw). This
  repository makes no speed or throughput claim for any arm.

## Statistics

- **Three calibration seeds.** The bootstrap resamples seeds jointly across domains.
  With only three seeds, seed-level uncertainty is captured coarsely.
- **Pointwise intervals.** The 95 % intervals and one-sided upper bounds are pointwise.
  KL contrasts are not adjusted for multiplicity. The contrast of `B5_soscale_d05`
  against `B3_grid_gptq_d05` (−5.87 %, CI −11.59 % to −3.33 %) excludes zero
  pointwise. No family-wise correction was applied to it, so treat it as one of many
  contrasts rather than as a confirmed ranking.
- **Shared windows.** All arms are evaluated on the same windows. This pairing
  sharpens the contrasts, but the results describe these windows and not a fresh
  sample.
- **"Indistinguishable" means not separated at this sample size.** It does not mean
  equivalent. We ran no equivalence test, and the intervals of some fixed-grid
  contrasts reach up to +9 %.

## Methods we did not invent

- `B5_soscale_d05` is our local reimplementation of SoScale (arXiv:2611.16426) with
  block act-order. Details may differ from the authors' code. Its result should not
  be read as the authors' result, nor as a contribution of ours.
- `B3_grid_gptq_d05` is a local reimplementation of a ModelOpt-style 16×16
  local-Hessian scale grid. `B1_4over6_exact` follows Four Over Six
  (arXiv:2512.02010). GPTQ follows Frantar et al. (ICLR 2023).
- The CovBias grids (`CovBias_*`, `R52_covbias_gptq_d05`, `R53_eqH_covbias_gptq_d05`)
  are our own idea. In this run they add nothing measurable over the plain fixed
  grids.

## Downstream accuracy

- HumanEval-164 was run for the CovBias arm and five controls with **one** calibration
  seed (5101). All Holm-adjusted McNemar p-values are 1.0, so no difference is shown.
- The arm names in that run differ from R53. `B3_local_hessian_126` and
  `B4_gptq_nvfp4_mix` correspond to the local-Hessian grid and GPTQ absmax. The
  GPTQ absmax control used damping 0.01 instead of 0.05.
- `B5_soscale_d05` has no downstream result. GSM8K (n = 1,319) is pending and not
  reported.

## CUDA cross-checks on NVIDIA L4

- Cross-family runs on a single NVIDIA L4 used Qwen3-8B, Mistral-7B-v0.3 and
  Llama-3.1-8B-Instruct. To fit the L4 session budget, they were capped at
  **12,288 calibration tokens per seed**, against 98,304 on MLX. Their windows had
  1,024 or 2,048 tokens instead of 8,192.
- These runs use different models, token budgets and window lengths. Their numbers
  are not comparable with R53 and are not pooled with it. `reproduce.py` only checks
  that every L4 source stays within this cap.

## Earlier errors

Two measurement errors in earlier runs are described in [ERRATA.md](ERRATA.md). Neither
affects the R53 KL values. R53 uses the corrected restore check.
