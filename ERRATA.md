# Errata

We found two measurement errors in earlier runs of this project. Both are documented
here so that readers can judge which numbers are affected. The original result files
were kept unchanged. Corrections were made in new runs and new files.

## E1. HumanEval scores were invalidated by a lost leading space (run R38b)

**What was wrong.** Our harness built each HumanEval completion by concatenating
the text segments emitted by a streaming detokenizer. The prompt token IDs were not
passed to the detokenizer. Under this usage it drops one leading space from the first
generated token when its output is still empty. In this tokenizer, a four-space Python
indentation before a keyword is encoded as a three-space token followed by a
space-prefixed keyword token. After the trim, the first line of every completion was
indented by three spaces instead of four. All later lines kept their full indentation.

**Why every task was affected.** 147 of the 164 HumanEval prompts end with `"""` and a
newline, and the other 17 end with `'''` and a newline. In all 164 cases the
continuation therefore starts at column 0, where the first line must carry the full
indentation. In all 164 stored completions of every arm, the first line began with
three spaces.

**Effect.** For the BF16 reference, 150 of 164 completions failed with
`IndentationError`. The other 14 started with a comment line, which the Python lexer
skips before checking indentation. The reported BF16 pass@1 was **2.4 %** (4/164).
Re-scoring the same stored completions with the space restored gives **70.7 %** (116/164).
The quantized arms of that run moved from 1.8–4.9 % to 65.2–69.5 %.

**Scope.** Only generated-text metrics were affected. Log-likelihood scores, such as
multiple-choice accuracy and all KL measurements, do not use the detokenizer and are
unaffected. All HumanEval numbers from run R38b are withdrawn.

**Fix.** From run R50 onward, completions are decoded in one call over the full
generated token sequence and then normalized. A CPU self-check covers the
three-versus-four-space case. The independent R52 run of the BF16 reference gives
116/164 (70.73 %), matching the corrected re-score. `reproduce.py` checks this
arithmetic.

## E2. Restore check in runs R43–R49 could not fail

**What was wrong.** After each quantized arm, the original BF16 weights were written
back. The closing check of runs R43, R44, R45, R46, R47, R48 and R49 then recomputed
the teacher distribution on the current weights and compared the student with that
fresh teacher. Both sides were computed from the same weights. The check would
therefore return a KL of 0.0 whether or not the restore had worked. The reported field
`restore_max_abs_kl = 0.0` in these runs is not evidence of an exact restore.

**What still holds.** A code audit of R46–R49 confirmed the following:

- The master BF16 weights were held as immutable array references.
- Every quantized matrix was built as a new array.
- KL was measured against teacher outputs computed before any quantization.
- The weights were reset to the master references directly after each arm.

On this basis the KL values of R44–R49 are not affected by weight carry-over.
Values in the overlap of R47 and R49 are bit-identical. An independent proof of exact
restoration is still missing for R49.

**Fix.** From run R50/R51 onward, including R53 in this repository, two checks are
required. The bitwise maximum weight difference to retained BF16 copies must be
exactly 0.0. The KL against the teacher computed **before** quantization must be at
most 1e-6. A unit test injects a teacher function that must never be called and
confirms that a drift above the tolerance is rejected. In R53 all 36 seed/arm pairs
report a weight difference of 0.0 and a KL of 0.0. `reproduce.py` checks this.

## Reporting

Please report suspected errors as described in [SECURITY.md](SECURITY.md) (for
security-relevant issues) or as a public issue (for everything else). Confirmed errors
will be added here with the affected numbers.
