# Use of AI tools

AI assistants were used in this project. This page states for what, and how their
output was checked.

## Where AI assistants were used

- Drafting and reviewing experiment code, including the quantization arms and the
  bootstrap and test code.
- Code audits. The audit that found the restore-check error in [ERRATA.md](ERRATA.md)
  (E2) was assisted by AI review.
- Drafting the documentation in this repository, including this file.
- Assembling this repository from the original result files. The packaging and
  `reproduce.py` were written with an AI coding assistant.

## Where they were not used

- **No number in this repository was produced by a language model.** Every value
  comes from result files written by the measurement runs on local hardware. The
  file digests are recorded in `data/MASTER_METRICS.json`.
- Statistical results are recomputed by `reproduce.py` from the per-window data, so
  anyone can check them without trusting the text.

## Human responsibility

The maintainers reviewed and are responsible for all content, including mistakes.
AI review did not prevent the two errors described in [ERRATA.md](ERRATA.md). This is
why the repository relies on independent recomputation rather than on review alone.

## Data protection

No personal data, credentials, prompts, completions or corpus text are included. The
release tests (`test_p07_repro.py`) check for absolute local paths, e-mail addresses,
a list of non-public terms, oversized files and weight file formats.
