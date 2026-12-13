#!/usr/bin/env python3
"""Recompute the published R53 statistics from data/MASTER_METRICS.json on CPU.

Checks, in order:
  1. data integrity      SHA-256 of the data file against data/MASTER_METRICS.sha256.txt
  2. schema              schema v1, unique keys, fixed dimensions, 140+12 rows, HumanEval 6+5 x 164
  3. shapes              12 arms x 3 seeds x 16 windows x 3 domains, finite, BF16 = 0
  3. point estimates     domain mean KL, worst-domain ratios, every reported delta_pct,
                         win fractions (pure standard library, exact to 1e-12)
  4. upstream rows       the release table rows for this run agree with the receipts
  5. bootstrap replay    crossed paired bootstrap, 20,000 draws, seed 510051.
                         With NumPy: bit-for-bit replay of the original procedure
                         (tolerance 1e-9). Without NumPy: an independent stdlib
                         bootstrap (different RNG) checks the CI bounds approximately.
  6. HumanEval-164       exact two-sided McNemar p, Holm adjustment, Wilson intervals
  7. errata arithmetic   the counts quoted in ERRATA.md
  8. scope               every CUDA L4 source used at most 12,288 fit tokens
  9. headline            the claims in README.md follow from the recomputed values

Usage:
  python3 reproduce.py                 full check (NumPy optional)
  python3 reproduce.py --self-test     synthetic CPU self-test, stdlib only
  python3 reproduce.py --require-numpy fail if the exact replay cannot run
  python3 reproduce.py --json          print the machine-readable summary only

Exit code 0 means every executed check passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "MASTER_METRICS.json"
DATA_SHA = HERE / "data" / "MASTER_METRICS.sha256.txt"

N0 = "N0_absmax"
BF = "BF16_ref"
B5 = "B5_soscale_d05"
B4 = "B4_gptq_d05"
B3 = "B3_grid_gptq_d05"
HS = "HScale_grid_gptq_d05"
RAW = "CovBias_unnorm_gptq_d05"
POOL = "CovBias_pooled_gptq_d05"
D05 = "R52_covbias_gptq_d05"
EQ_ABS = "R53_eqH_absmax_gptq_d05"
EQ_COV = "R53_eqH_covbias_gptq_d05"
FIXED_GRID_GPTQ = (B3, HS, RAW, POOL, D05, EQ_COV)
COVBIAS_ARMS = (RAW, POOL, D05, EQ_COV)

TOL_EXACT = 1e-12
TOL_REPLAY = 1e-9
TOL_STDLIB_PP = 1.5  # percentage points, independent RNG and fewer draws


class Check:
    """Collects named PASS/FAIL results."""

    def __init__(self, quiet: bool = False):
        self.rows: list[tuple[str, bool, str]] = []
        self.quiet = quiet

    def __call__(self, name: str, ok: bool, detail: str = "") -> bool:
        self.rows.append((name, bool(ok), detail))
        if not self.quiet:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
        return bool(ok)

    def skip(self, name: str, detail: str) -> None:
        if not self.quiet:
            print(f"[SKIP] {name}  ({detail})")

    @property
    def ok(self) -> bool:
        return all(r[1] for r in self.rows)

    @property
    def failed(self) -> list[str]:
        return [r[0] for r in self.rows if not r[1]]


# ----------------------------- statistics ------------------------------

def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs)


def quantile_linear(sorted_xs, q):
    """Same definition as numpy.quantile(method='linear')."""
    n = len(sorted_xs)
    pos = (n - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * frac


def interval(samples):
    s = sorted(samples)
    return [quantile_linear(s, 0.025), quantile_linear(s, 0.975)], quantile_linear(s, 0.95)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value (binomial test on discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = math.fsum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values, in input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def wilson(k: int, n: int, z: float = 1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (centre - half), 100 * (centre + half)


# ------------------------- point estimates -----------------------------

def domain_means(pw, arms, domains):
    return {d: {a: mean(x for seed in pw[d][a] for x in seed) for a in arms} for d in domains}


def worst_ratios(means, arms, domains):
    out = {}
    for a in arms:
        if any(means[d][N0] <= 0 for d in domains):
            raise ValueError("baseline domain mean must be positive")
        ratios = {d: means[d][a] / means[d][N0] for d in domains}
        # numpy.argmax returns the first maximum; replicate that tie rule
        best = max(ratios.values())
        worst = next(d for d in domains if ratios[d] == best)
        out[a] = (ratios[worst], worst)
    return out


def win_fractions(pw_d, a, b):
    xa = [x for s in pw_d[a] for x in s]
    xb = [x for s in pw_d[b] for x in s]
    win = mean(1.0 if p < q else 0.0 for p, q in zip(xa, xb))
    n_w = len(pw_d[a][0])
    ma = [mean(pw_d[a][s][w] for s in range(len(pw_d[a]))) for w in range(n_w)]
    mb = [mean(pw_d[b][s][w] for s in range(len(pw_d[b]))) for w in range(n_w)]
    wwin = mean(1.0 if p < q else 0.0 for p, q in zip(ma, mb))
    return win, wwin


# --------------------------- bootstrap ---------------------------------

def bootstrap_numpy(pw, arms, domains, resamples, seed):
    """Replays the original crossed bootstrap draw for draw.

    The original draws seed weights first, then window weights for each domain
    in the order wt2, c4, code, from one PCG64 stream. Every paired contrast in
    the original resets the stream, so all contrasts share these draws.
    Returns per-domain arrays y[d] (resamples x arms) and the worst-domain
    relative maxima boot (resamples x arms).
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    n_seeds = len(pw[domains[0]][arms[0]])

    def weights(n):
        return rng.multinomial(n, np.full(n, 1.0 / n), size=resamples) / n

    sw = weights(n_seeds)
    y, rel = {}, []
    base = arms.index(N0)
    for d in domains:
        raw = np.array([pw[d][a] for a in arms], dtype=np.float64)
        ww = weights(raw.shape[2])
        yd = np.einsum("bs,asw,bw->ba", sw, raw, ww, optimize=True)
        y[d] = yd
        rel.append(yd / yd[:, base, None])
    return {d: y[d] for d in domains}, np.max(rel, axis=0)


def bootstrap_stdlib(pw, arms, domains, resamples, seed):
    """Independent crossed bootstrap with Python's Mersenne Twister.

    Same estimator, different random stream: used when NumPy is missing and as a
    second method. Returns lists shaped like bootstrap_numpy.
    """
    rng = random.Random(seed)
    n_seeds = len(pw[domains[0]][arms[0]])

    def draw(n):
        counts = [0] * n
        for i in rng.choices(range(n), k=n):
            counts[i] += 1
        return [c / n for c in counts]

    sws = [draw(n_seeds) for _ in range(resamples)]
    y = {}
    for d in domains:
        n_w = len(pw[d][arms[0]][0])
        wws = [draw(n_w) for _ in range(resamples)]
        rows = []
        for sw, ww in zip(sws, wws):
            row = []
            for a in arms:
                row.append(math.fsum(sw[s] * math.fsum(ww[w] * pw[d][a][s][w]
                                                       for w in range(n_w) if ww[w])
                                     for s in range(n_seeds) if sw[s]))
            rows.append(row)
        y[d] = rows
    base = arms.index(N0)
    boot = [[max(y[d][b][i] / y[d][b][base] for d in domains) for i in range(len(arms))]
            for b in range(resamples)]
    return y, boot


def contrast_from_draws(col_a, col_b):
    samples = [100.0 * (p / q - 1.0) for p, q in zip(col_a, col_b)]
    ci, up = interval(samples)
    win = mean(1.0 if s < 0 else 0.0 for s in samples)
    return ci, up, win


# ------------------------------ checks ---------------------------------

def find(rows, arm, baseline):
    for r in rows:
        if r["arm"] == arm and r["baseline"] == baseline:
            return r
    raise KeyError((arm, baseline))


def _is_int(val) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_num(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def validate_schema(data) -> None:
    """Validate schema v1, unique keys, and required table cardinalities before computation."""
    if not isinstance(data, dict) or data.get("schema") != "r53-soscale-repro/1":
        raise ValueError("invalid or missing schema (expected r53-soscale-repro/1)")

    proto = data.get("protocol")
    if not isinstance(proto, dict):
        raise ValueError("missing protocol object")
    arms = proto.get("arms")
    domains = proto.get("domains")
    seeds = proto.get("seeds")
    if not (isinstance(arms, list) and len(arms) == 12 and len(set(arms)) == 12
            and all(isinstance(a, str) and a for a in arms)):
        raise ValueError("protocol.arms must contain 12 unique strings")
    required_arms = {BF, N0, B5, B4, B3, HS, RAW, POOL, D05, EQ_ABS, EQ_COV}
    if not required_arms.issubset(set(arms)):
        raise ValueError("protocol.arms missing required arms")
    if not (isinstance(domains, list) and len(domains) == 3 and len(set(domains)) == 3
            and all(isinstance(d, str) and d for d in domains)):
        raise ValueError("protocol.domains must contain 3 unique strings")
    if not (isinstance(seeds, list) and len(seeds) == 3 and len(set(seeds)) == 3
            and all(_is_int(s) for s in seeds)):
        raise ValueError("protocol.seeds must contain 3 unique integers")
    if proto.get("eval_windows_per_domain") != 16:
        raise ValueError("protocol.eval_windows_per_domain must be 16")
    boot_cfg = proto.get("bootstrap")
    if not isinstance(boot_cfg, dict) or not _is_int(boot_cfg.get("resamples")) or boot_cfg["resamples"] <= 0:
        raise ValueError("protocol.bootstrap.resamples must be a positive integer")
    if not _is_int(boot_cfg.get("rng_seed")):
        raise ValueError("protocol.bootstrap.rng_seed must be an integer")

    pw = data.get("per_window_kl")
    if not isinstance(pw, dict) or set(pw.keys()) != set(domains):
        raise ValueError("per_window_kl domain keys mismatch")
    for d in domains:
        if not isinstance(pw[d], dict) or set(pw[d].keys()) != set(arms):
            raise ValueError(f"per_window_kl[{d}] arm keys mismatch")
        for a in arms:
            rows = pw[d][a]
            if not (isinstance(rows, list) and len(rows) == 3
                    and all(isinstance(s, list) and len(s) == 16
                            and all(_is_num(x) and x >= 0 for x in s) for s in rows)):
                raise ValueError(f"per_window_kl[{d}][{a}] shape or values invalid")

    rc = data.get("restore_checks")
    expected_rc = {f"{s}/{a}" for s in seeds for a in arms}
    if not isinstance(rc, dict) or set(rc.keys()) != expected_rc:
        raise ValueError("restore_checks must have 36 unique seed/arm keys")
    for k, v in rc.items():
        if not (isinstance(v, dict) and _is_num(v.get("max_abs_w_diff")) and _is_num(v.get("max_abs_kl"))):
            raise ValueError(f"restore_checks[{k}] invalid")

    rep = data.get("reported")
    if not isinstance(rep, dict):
        raise ValueError("missing reported object")
    dm = rep.get("domain_mean_kl")
    if not isinstance(dm, dict) or set(dm.keys()) != set(domains):
        raise ValueError("reported.domain_mean_kl domains mismatch")
    for d in domains:
        if not isinstance(dm[d], dict) or set(dm[d].keys()) != set(arms) or not all(_is_num(dm[d][a]) for a in arms):
            raise ValueError(f"reported.domain_mean_kl[{d}] invalid")
    wdr = rep.get("worst_domain_relative_kl")
    if not isinstance(wdr, dict) or set(wdr.keys()) != set(arms):
        raise ValueError("reported.worst_domain_relative_kl arms mismatch")
    for a in arms:
        row = wdr[a]
        if not (isinstance(row, dict) and _is_num(row.get("estimate")) and _is_num(row.get("upper95"))
                and row.get("worst_domain") in domains and isinstance(row.get("ci95"), list)
                and len(row["ci95"]) == 2 and all(_is_num(x) for x in row["ci95"])):
            raise ValueError(f"reported.worst_domain_relative_kl[{a}] invalid")

    prim = rep.get("primary_contrasts")
    if not isinstance(prim, list) or not prim:
        raise ValueError("reported.primary_contrasts must be non-empty")
    seen_prim = set()
    for c in prim:
        if not isinstance(c, dict) or c.get("arm") not in arms or c.get("baseline") not in arms:
            raise ValueError("reported.primary_contrasts entry invalid")
        pair = (c["arm"], c["baseline"])
        if pair in seen_prim:
            raise ValueError("duplicate primary_contrasts pair")
        seen_prim.add(pair)
        if not (_is_num(c.get("delta_pct")) and _is_num(c.get("upper95"))
                and _is_num(c.get("bootstrap_win_fraction"))
                and isinstance(c.get("ci95"), list) and len(c["ci95"]) == 2
                and all(_is_num(x) for x in c["ci95"])):
            raise ValueError("reported.primary_contrasts numeric fields invalid")

    dcon = rep.get("domain_contrasts")
    if not isinstance(dcon, dict) or set(dcon.keys()) != set(domains):
        raise ValueError("reported.domain_contrasts domains mismatch")
    for d in domains:
        rows = dcon[d]
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"reported.domain_contrasts[{d}] empty")
        seen_dc = set()
        for c in rows:
            if not isinstance(c, dict) or c.get("arm") not in arms or c.get("baseline") not in arms:
                raise ValueError(f"reported.domain_contrasts[{d}] entry invalid")
            pair = (c["arm"], c["baseline"])
            if pair in seen_dc:
                raise ValueError(f"duplicate domain_contrasts[{d}] pair")
            seen_dc.add(pair)
            if not (_is_num(c.get("delta_pct")) and _is_num(c.get("upper95"))
                    and _is_num(c.get("win_fraction")) and _is_num(c.get("window_win_fraction"))
                    and _is_num(c.get("bootstrap_win_fraction"))
                    and isinstance(c.get("ci95"), list) and len(c["ci95"]) == 2
                    and all(_is_num(x) for x in c["ci95"])):
                raise ValueError(f"reported.domain_contrasts[{d}] numeric fields invalid")

    up = data.get("upstream_rows")
    if not isinstance(up, dict):
        raise ValueError("missing upstream_rows")
    up_kl, up_rat = up.get("kl"), up.get("ratios")
    if not (isinstance(up_kl, list) and len(up_kl) == 140):
        raise ValueError("upstream_rows.kl must have 140 rows")
    seen_kl = set()
    for r in up_kl:
        if not isinstance(r, dict) or r.get("domain") not in (*domains, "worst"):
            raise ValueError("upstream_rows.kl domain invalid")
        key = (r["domain"], r.get("arm"), r.get("baseline"))
        if key in seen_kl or not (isinstance(r.get("arm"), str) and isinstance(r.get("baseline"), str)):
            raise ValueError("upstream_rows.kl duplicate or missing key")
        seen_kl.add(key)
        if not all(_is_num(r.get(f)) for f in ("delta_pct", "upper95", "low95", "high95")):
            raise ValueError("upstream_rows.kl numeric fields invalid")
    if not (isinstance(up_rat, list) and len(up_rat) == 12):
        raise ValueError("upstream_rows.ratios must have 12 rows")
    seen_rat = set()
    for r in up_rat:
        if not isinstance(r, dict) or r.get("arm") not in arms or r["arm"] in seen_rat:
            raise ValueError("upstream_rows.ratios arm invalid or duplicate")
        seen_rat.add(r["arm"])
        if not all(_is_num(r.get(f)) for f in ("ratio", "low95", "high95", "upper95")):
            raise ValueError("upstream_rows.ratios numeric fields invalid")

    he = data.get("downstream_humaneval")
    if not isinstance(he, dict) or he.get("seed") != 5101 or he.get("n") != 164:
        raise ValueError("downstream_humaneval seed/n invalid")
    he_acc, he_paired = he.get("accuracy"), he.get("paired")
    if not (isinstance(he_acc, list) and len(he_acc) == 6):
        raise ValueError("downstream_humaneval.accuracy must have 6 rows")
    seen_acc = set()
    for r in he_acc:
        if not (isinstance(r, dict) and isinstance(r.get("arm"), str) and r["arm"]
                and r["arm"] not in seen_acc and r.get("n") == 164
                and _is_int(r.get("correct")) and 0 <= r["correct"] <= 164
                and all(_is_num(r.get(f)) for f in ("acc_pct", "low95", "high95"))):
            raise ValueError("downstream_humaneval.accuracy row invalid")
        seen_acc.add(r["arm"])
    if not (isinstance(he_paired, list) and len(he_paired) == 5):
        raise ValueError("downstream_humaneval.paired must have 5 rows")
    seen_hp = set()
    for r in he_paired:
        if not (isinstance(r, dict) and isinstance(r.get("arm"), str) and isinstance(r.get("baseline"), str)
                and (r["arm"], r["baseline"]) not in seen_hp and r.get("n") == 164
                and _is_int(r.get("base_only")) and _is_int(r.get("arm_only"))
                and r["base_only"] >= 0 and r["arm_only"] >= 0
                and r["base_only"] + r["arm_only"] <= 164
                and all(_is_num(r.get(f)) for f in ("p_exact", "p_holm", "delta_pp"))):
            raise ValueError("downstream_humaneval.paired row invalid")
        seen_hp.add((r["arm"], r["baseline"]))

    errata = data.get("errata_counts")
    if not isinstance(errata, dict) or not all(
        _is_int(errata.get(k)) for k in (
            "prompts_ending_triple_double_quote", "prompts_ending_triple_single_quote",
            "humaneval_prompts", "bf16_pass_before_fix", "bf16_pass_after_fix",
        )
    ):
        raise ValueError("errata_counts invalid")

    l4 = data.get("l4_cuda_scope")
    if not isinstance(l4, list) or not l4 or not all(
        isinstance(s, dict) and _is_int(s.get("fit_tokens")) and _is_int(s.get("tokens")) for s in l4
    ):
        raise ValueError("l4_cuda_scope invalid")


def run_checks(data, check: Check, use_numpy: str, stdlib_resamples: int) -> dict:
    validate_schema(data)
    check("schema v1, unique keys, 140+12 upstream rows, HumanEval 6+5 x 164", True)
    proto = data["protocol"]
    arms, domains, seeds = proto["arms"], proto["domains"], proto["seeds"]
    pw = data["per_window_kl"]
    rep = data["reported"]
    summary: dict = {}

    # 2. shapes
    shape_ok = all(len(pw[d][a]) == len(seeds) and
                   all(len(s) == proto["eval_windows_per_domain"] for s in pw[d][a])
                   for d in domains for a in arms)
    finite_ok = all(math.isfinite(x) and x >= 0 for d in domains for a in arms
                    for s in pw[d][a] for x in s)
    check("shape 12 arms x 3 seeds x 16 windows x 3 domains",
          shape_ok and len(arms) == 12 and len(seeds) == 3 and len(domains) == 3)
    check("all per-window KL finite and non-negative", finite_ok)
    check("BF16 reference KL is exactly 0",
          all(x == 0.0 for d in domains for s in pw[d][BF] for x in s))
    check("restore checks: weight diff 0.0 and KL 0.0 for all 36 seed/arm receipts",
          len(data["restore_checks"]) == 36 and
          all(v["max_abs_w_diff"] == 0.0 and v["max_abs_kl"] == 0.0
              for v in data["restore_checks"].values()))

    # 3. point estimates
    means = domain_means(pw, arms, domains)
    dm_err = max(abs(means[d][a] - rep["domain_mean_kl"][d][a]) /
                 max(rep["domain_mean_kl"][d][a], 1e-300)
                 for d in domains for a in arms if rep["domain_mean_kl"][d][a] > 0)
    check("domain mean KL recomputed (36 values)", dm_err < TOL_EXACT, f"max rel err {dm_err:.1e}")

    wr = worst_ratios(means, arms, domains)
    wr_ok = all(abs(wr[a][0] - rep["worst_domain_relative_kl"][a]["estimate"]) < TOL_EXACT and
                wr[a][1] == rep["worst_domain_relative_kl"][a]["worst_domain"] for a in arms)
    check("worst-domain ratio and worst domain for all 12 arms", wr_ok)

    prim_err = 0.0
    prim_ok = True
    for c in rep["primary_contrasts"]:
        base_ratio = wr[c["baseline"]][0]
        if base_ratio <= 0:
            prim_ok = False
            continue
        est = 100.0 * (wr[c["arm"]][0] / base_ratio - 1.0)
        prim_err = max(prim_err, abs(est - c["delta_pct"]))
    check(f"primary worst-domain delta_pct ({len(rep['primary_contrasts'])} contrasts)",
          prim_ok and prim_err < 1e-9,
          f"max abs err {prim_err:.1e} pp" if prim_ok else "zero baseline ratio")

    dom_err, win_err, n_dom, dom_ok = 0.0, 0.0, 0, True
    for d in domains:
        for c in rep["domain_contrasts"][d]:
            base_mean = means[d][c["baseline"]]
            if base_mean <= 0:
                dom_ok = False
                continue
            est = 100.0 * (means[d][c["arm"]] / base_mean - 1.0)
            dom_err = max(dom_err, abs(est - c["delta_pct"]))
            w, ww = win_fractions(pw[d], c["arm"], c["baseline"])
            win_err = max(win_err, abs(w - c["win_fraction"]), abs(ww - c["window_win_fraction"]))
            n_dom += 1
    check(f"per-domain delta_pct ({n_dom} contrasts)", dom_ok and dom_err < 1e-9,
          f"max abs err {dom_err:.1e} pp" if dom_ok else "zero baseline domain mean")
    check("per-domain seed x window and window win fractions", win_err < TOL_EXACT)

    # 4. upstream release rows
    up_err, up_n = 0.0, 0
    for r in data["upstream_rows"]["kl"]:
        src = rep["primary_contrasts"] if r["domain"] == "worst" else rep["domain_contrasts"][r["domain"]]
        c = find(src, r["arm"], r["baseline"])
        up_err = max(up_err, abs(r["delta_pct"] - c["delta_pct"]), abs(r["upper95"] - c["upper95"]),
                     abs(r["low95"] - c["ci95"][0]), abs(r["high95"] - c["ci95"][1]))
        up_n += 1
    for r in data["upstream_rows"]["ratios"]:
        w = rep["worst_domain_relative_kl"][r["arm"]]
        up_err = max(up_err, abs(r["ratio"] - w["estimate"]), abs(r["low95"] - w["ci95"][0]),
                     abs(r["high95"] - w["ci95"][1]), abs(r["upper95"] - w["upper95"]))
        up_n += 1
    check(f"release table rows match receipts ({up_n} rows)", up_err < TOL_EXACT)

    # 5. bootstrap
    boot_cfg = proto["bootstrap"]
    have_np = False
    if use_numpy != "never":
        try:
            import numpy  # noqa: F401
            have_np = True
        except ImportError:
            have_np = False
    if use_numpy == "require" and not have_np:
        check("NumPy available for exact bootstrap replay", False, "pip install numpy")
    if have_np:
        y, boot = bootstrap_numpy(pw, arms, domains, boot_cfg["resamples"], boot_cfg["rng_seed"])
        err, n = 0.0, 0
        for c in rep["primary_contrasts"]:
            i, j = arms.index(c["arm"]), arms.index(c["baseline"])
            ci, up, win = contrast_from_draws(boot[:, i].tolist(), boot[:, j].tolist())
            err = max(err, abs(ci[0] - c["ci95"][0]), abs(ci[1] - c["ci95"][1]),
                      abs(up - c["upper95"]), abs(win - c["bootstrap_win_fraction"]))
            n += 1
        for d in domains:
            for c in rep["domain_contrasts"][d]:
                i, j = arms.index(c["arm"]), arms.index(c["baseline"])
                ci, up, win = contrast_from_draws(y[d][:, i].tolist(), y[d][:, j].tolist())
                err = max(err, abs(ci[0] - c["ci95"][0]), abs(ci[1] - c["ci95"][1]),
                          abs(up - c["upper95"]), abs(win - c["bootstrap_win_fraction"]))
                n += 1
        for a in arms:
            ci, up = interval(boot[:, arms.index(a)].tolist())
            w = rep["worst_domain_relative_kl"][a]
            err = max(err, abs(ci[0] - w["ci95"][0]), abs(ci[1] - w["ci95"][1]), abs(up - w["upper95"]))
            n += 1
        check(f"exact bootstrap replay, {boot_cfg['resamples']:,} draws, seed {boot_cfg['rng_seed']} "
              f"({n} intervals)", err < TOL_REPLAY, f"max abs err {err:.1e}")
        summary["bootstrap"] = {"method": "numpy-exact-replay", "max_abs_err": err, "intervals": n}
    else:
        check.skip("exact bootstrap replay", "NumPy not installed; running stdlib cross-check only")
    if stdlib_resamples > 0:
        y2, boot2 = bootstrap_stdlib(pw, arms, domains, stdlib_resamples, boot_cfg["rng_seed"])
        err2 = 0.0
        for c in rep["primary_contrasts"]:
            i, j = arms.index(c["arm"]), arms.index(c["baseline"])
            ci, up, _ = contrast_from_draws([r[i] for r in boot2], [r[j] for r in boot2])
            err2 = max(err2, abs(ci[0] - c["ci95"][0]), abs(ci[1] - c["ci95"][1]), abs(up - c["upper95"]))
        check(f"independent stdlib bootstrap ({stdlib_resamples:,} draws) within "
              f"{TOL_STDLIB_PP} pp of reported primary CIs", err2 < TOL_STDLIB_PP,
              f"max abs diff {err2:.2f} pp")
        summary.setdefault("bootstrap", {})["stdlib_max_abs_diff_pp"] = err2

    # 6. HumanEval-164
    he = data["downstream_humaneval"]
    acc_ok = True
    for r in he["accuracy"]:
        lo, hi = wilson(r["correct"], r["n"])
        acc_ok &= (abs(100 * r["correct"] / r["n"] - r["acc_pct"]) < 1e-9 and
                   abs(lo - r["low95"]) < 1e-6 and abs(hi - r["high95"]) < 1e-6)
    check(f"HumanEval-164 accuracy and Wilson 95% intervals ({len(he['accuracy'])} arms)", acc_ok)
    ps = [mcnemar_exact(r["base_only"], r["arm_only"]) for r in he["paired"]]
    p_ok = all(abs(p - r["p_exact"]) < 1e-12 for p, r in zip(ps, he["paired"]))
    adj = holm(ps)
    h_ok = all(abs(a - r["p_holm"]) < 1e-12 for a, r in zip(adj, he["paired"]))
    d_ok = all(abs(100 * (r["arm_only"] - r["base_only"]) / r["n"] - r["delta_pp"]) < 1e-9
               for r in he["paired"])
    check(f"exact McNemar p ({len(ps)} paired tests)", p_ok,
          ", ".join(f"{p:.3f}" for p in ps))
    check("Holm-adjusted p", h_ok, ", ".join(f"{a:.3f}" for a in adj))
    check("paired delta in percentage points", d_ok)
    summary["humaneval"] = {"seed": he["seed"], "n": he["n"], "p_exact": ps, "p_holm": adj}

    # 7. errata arithmetic
    e = data["errata_counts"]
    check("errata: 147 + 17 = 164 prompts",
          e["prompts_ending_triple_double_quote"] + e["prompts_ending_triple_single_quote"]
          == e["humaneval_prompts"] == 164)
    before = 100 * e["bf16_pass_before_fix"] / 164
    after = 100 * e["bf16_pass_after_fix"] / 164
    check("errata: BF16 pass@1 2.4 % before fix, 70.7 % after fix",
          f"{before:.1f}" == "2.4" and f"{after:.1f}" == "70.7", f"{before:.2f} % -> {after:.2f} %")
    bf16_acc = next(r for r in he["accuracy"] if r["arm"] == "BF16_ref")
    check("errata: corrected BF16 rerun reproduces 116/164", bf16_acc["correct"] == e["bf16_pass_after_fix"])

    # 8. scope of the CUDA L4 runs
    l4 = data["l4_cuda_scope"]
    check(f"CUDA L4 sources capped at 12,288 fit tokens and <= 2,048 tokens/window ({len(l4)} sources)",
          bool(l4) and all(s["fit_tokens"] == 12288 and s["tokens"] <= 2048 for s in l4))

    # 9. headline
    b5 = find(rep["primary_contrasts"], B5, N0)
    check("headline: B5_soscale_d05 worst-domain ratio 0.4265",
          f"{wr[B5][0]:.4f}" == "0.4265", f"{wr[B5][0]:.6f}")
    check("headline: B5_soscale_d05 -57.35 % vs N0_absmax",
          f"{b5['delta_pct']:.2f}" == "-57.35", f"{b5['delta_pct']:.4f} %")
    pairs = [(a, b) for a in FIXED_GRID_GPTQ for b in FIXED_GRID_GPTQ if a != b]
    tested = []
    for a, b in pairs:
        try:
            c = find(rep["primary_contrasts"], a, b)
        except KeyError:
            continue
        tested.append(c["ci95"][0] < 0 < c["ci95"][1])
    check(f"headline: fixed activation grids + GPTQ d05 indistinguishable "
          f"(all {len(tested)} reported pairwise worst-domain CIs contain 0)", tested and all(tested))
    cb = [find(rep["primary_contrasts"], D05, b) for b in (B3, HS)]
    cb.append(find(rep["primary_contrasts"], EQ_COV, B3))
    cb.append(find(rep["primary_contrasts"], EQ_COV, HS))
    check("headline: CovBias adds nothing over the plain fixed grids (CIs vs B3/HScale contain 0)",
          all(c["ci95"][0] < 0 < c["ci95"][1] for c in cb))
    b5b3 = find(rep["primary_contrasts"], B5, B3)
    check("B5_soscale_d05 vs B3 grid: CI excludes 0 (pointwise, not multiplicity-adjusted)",
          b5b3["ci95"][1] < 0, f"{b5b3['delta_pct']:+.2f} % [{b5b3['ci95'][0]:+.2f}, {b5b3['ci95'][1]:+.2f}]")
    he_all_one = all(abs(a - 1.0) < 1e-12 for a in adj)
    check("headline: HumanEval-164, 1 seed, every Holm p = 1.0", he_all_one and he["seed"] == 5101)

    summary.update(
        b5_worst_ratio=wr[B5][0], b5_delta_pct=b5["delta_pct"],
        b5_ci95=b5["ci95"], worst_ratio={a: wr[a][0] for a in arms})
    return summary


# ----------------------------- self-test --------------------------------

def self_test(check: Check) -> None:
    """Synthetic fixtures with hand-checkable answers. Standard library only."""
    # McNemar: n = 6, k = 1 -> 2 * (1 + 6) / 64 = 0.21875
    check("self-test: McNemar exact (1, 5)", abs(mcnemar_exact(1, 5) - 0.21875) < 1e-15)
    check("self-test: McNemar exact (0, 0) = 1", mcnemar_exact(0, 0) == 1.0)
    check("self-test: McNemar symmetric", mcnemar_exact(11, 17) == mcnemar_exact(17, 11))
    check("self-test: McNemar exact (11, 17) = 0.344928...",
          abs(mcnemar_exact(11, 17) - 0.34492845088243484) < 1e-15)
    # Holm: p = [0.01, 0.04, 0.03] -> [0.03, 0.06, 0.06]
    h = holm([0.01, 0.04, 0.03])
    check("self-test: Holm step-down", all(abs(a - b) < 1e-15 for a, b in zip(h, [0.03, 0.06, 0.06])))
    check("self-test: Holm caps at 1", holm([0.6, 0.7]) == [1.0, 1.0])
    lo, hi = wilson(0, 10)
    check("self-test: Wilson 0/10 lower bound 0", abs(lo) < 1e-12 and 27.7 < hi < 27.8)
    check("self-test: linear quantile", quantile_linear([0.0, 1.0, 2.0, 3.0], 0.5) == 1.5)

    # Tiny crossed design with known worst domain
    arms = [BF, N0, "A", "B"]
    doms = ["d1", "d2"]
    pw = {
        "d1": {BF: [[0.0, 0.0], [0.0, 0.0]], N0: [[1.0, 1.0], [1.0, 1.0]],
               "A": [[0.5, 0.5], [0.5, 0.5]], "B": [[0.4, 0.6], [0.6, 0.4]]},
        "d2": {BF: [[0.0, 0.0], [0.0, 0.0]], N0: [[2.0, 2.0], [2.0, 2.0]],
               "A": [[1.6, 1.6], [1.6, 1.6]], "B": [[0.2, 0.2], [0.2, 0.2]]},
    }
    m = domain_means(pw, arms, doms)
    wr = worst_ratios(m, arms, doms)
    check("self-test: worst-domain ratio picks d2 for A (0.8)", wr["A"] == (0.8, "d2"))
    check("self-test: worst-domain ratio picks d1 for B (0.5)", wr["B"] == (0.5, "d1"))
    check("self-test: delta_pct A vs N0 = -20 %", abs(100 * (wr["A"][0] / wr[N0][0] - 1) + 20) < 1e-12)
    w, ww = win_fractions(pw["d1"], "B", "A")
    check("self-test: win fractions", w == 0.5 and ww == 0.0)
    y, boot = bootstrap_stdlib(pw, arms, doms, 200, 1)
    check("self-test: stdlib bootstrap keeps constant ratio A/N0 = 0.8",
          all(abs(r[2] - 0.8) < 1e-12 for r in boot))
    try:
        import numpy as np
    except ImportError:
        check.skip("self-test: NumPy einsum equals explicit loop", "NumPy not installed")
    else:
        yn, bn = bootstrap_numpy(pw, arms, doms, 50, 7)
        rng = np.random.default_rng(7)
        sw = rng.multinomial(2, [0.5, 0.5], size=50) / 2
        err = 0.0
        for d in doms:
            ww_ = rng.multinomial(2, [0.5, 0.5], size=50) / 2
            for b in range(50):
                for ai, a in enumerate(arms):
                    v = sum(sw[b, s] * ww_[b, w] * pw[d][a][s][w] for s in range(2) for w in range(2))
                    err = max(err, abs(v - yn[d][b, ai]))
        check("self-test: NumPy einsum equals explicit loop with the same draws", err < 1e-12)


# ------------------------------ main ------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--self-test", action="store_true")
    np_group = ap.add_mutually_exclusive_group()
    np_group.add_argument("--require-numpy", action="store_true")
    np_group.add_argument("--no-numpy", action="store_true", help="force the stdlib path")
    ap.add_argument("--stdlib-resamples", type=int, default=4000)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.stdlib_resamples <= 0:
        ap.error("--stdlib-resamples must be positive")
    check = Check(quiet=a.json)
    summary: dict = {}

    if a.self_test:
        self_test(check)
    else:
        try:
            raw = DATA.read_bytes()
            sha_tokens = DATA_SHA.read_text(encoding="utf-8").split()
            if not sha_tokens:
                raise ValueError("empty SHA-256 digest file")
            expected = sha_tokens[0]
            actual = hashlib.sha256(raw).hexdigest()
            if check("data/MASTER_METRICS.json SHA-256", actual == expected, expected[:16] + "..."):
                data = json.loads(raw)
                mode = "never" if a.no_numpy else ("require" if a.require_numpy else "auto")
                summary = run_checks(data, check, mode, a.stdlib_resamples)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            check("input and schema integrity", False, str(exc))

    passed = sum(1 for r in check.rows if r[1])
    result = {"status": "PASS" if check.ok else "FAIL", "passed": passed,
              "total": len(check.rows), "failed": check.failed, **summary}
    if a.json:
        print(json.dumps(result, indent=1, default=float))
    else:
        print(f"\n{result['status']}: {passed}/{len(check.rows)} checks")
        if not a.self_test and check.ok:
            print(f"B5_soscale_d05 worst-domain KL ratio {summary['b5_worst_ratio']:.4f} "
                  f"({summary['b5_delta_pct']:+.2f} % vs N0_absmax, 95% CI "
                  f"{summary['b5_ci95'][0]:+.2f} to {summary['b5_ci95'][1]:+.2f} %)")
    return 0 if check.ok else 1


if __name__ == "__main__":
    sys.exit(main())
