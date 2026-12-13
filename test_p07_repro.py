"""Release hygiene tests for the R53 reproduction pack (standard library only).

Run:  python3 -B -m unittest -v test_p07_repro
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEXT_SUFFIXES = {".md", ".py", ".json", ".cff", ".txt", ""}

# The seven release building blocks and their files.
BLOCKS = {
    "1 README": ["README.md"],
    "2 reproduction": ["reproduce.py", "Makefile", "data/MASTER_METRICS.json",
                       "data/MASTER_METRICS.sha256.txt"],
    "3 errata": ["ERRATA.md"],
    "4 limitations": ["LIMITATIONS.md"],
    "5 licensing": ["LICENSE", "NOTICE"],
    "6 citation": ["CITATION.cff"],
    "7 governance": ["AI_USE.md", "SECURITY.md"],
}
ALLOWED = {f for files in BLOCKS.values() for f in files} | {"test_p07_repro.py", ".gitignore"}

# Hype wording that must not appear in release text. This file is excluded from
# this one scan because it has to contain the list.
BANNED_PHRASES = ["world record", "sota", "breakthrough", "state of the art",
                  "state-of-the-art", "revolutionary", "groundbreaking",
                  "unprecedented", "first ever", "game changer"]

# Salted SHA-256 of lower-case non-public terms (names, internal project and host
# names). Only hashes are stored so that this public file does not contain them.
SALT = "r53-release-hygiene-v1:"
PRIVATE_TERM_HASHES = {
    "4c79d3fccc0fc45509a5348729989c3e8e8388ae212b8b1e94c674007339947a",
    "e9160242a96bb85d446274cbf67b497622d96492521593b8a0ad8507850c8055",
    "d7a712f6e785f82372d39ed9199197e0bfb1a2abb7ae9fb5345dc6bc1f010f1f",
    "77172d57b974828a5e76a17397a1aceed565d0b8852aff12847af7b03d8a1c01",
    "132bbba515b1805e02604335a9128fefa77277588598555bcd55254e845c45ae",
    "f141daa5d975c3d8e6b218ba59b73778409a9b357776b43ca39b901ece369856",
    "d139312737e144633fcc1069f37cbbad96c4372297f2093fa454d5dbb1937b97",
    "88094eb23dcdb76dc34d756b21d4bf4e072dbf88a02f624ff8b73bcc7330cbdc",
    "a19569fc96cb75b95b4aabed29b64cacc688d4bb765d41bc3d3d88c9de7af478",
    "63834cbea6b87a38c8fbc440f860fa1251068920be6d83ac82bc8b67d243fc22",
    "c3cb2f08b972bc7c3eeb0fbbc5cbe29921b19e9fd95267cb08012de5ab273251",
    "6b52728baba9336c2ef732b755b220a54c2c92129a9789e03cb864c0284b802c",
    "bf567eb3541c666a4406a2bdd5021c31ed8327fc939105e51f1cdc155015e3d6",
    "064ac4d00ab397ff012b8bc892d5194a97dfe391ad1824389a94b67e95f0bb12",
    "5ef783244bc44cb0bd6c3d574984fad930d5201772feaf1d5bc9e8d3fd704b3b",
    "552ca12c433737018ee1c8837ca9f8223fb4539dfb6eae4c1747503da6e71dd0",
    "216db8110831ed434f3c245395ada63c9fe93274a46364fb0d1b08d8d756d366",
    "1222bf5313352e63c5b29ad23d99c7405745ea3cd64b1699f0d86d6fc441cace",
    "754079b3e66093a426f4a07df2ec346a9f377f723f5129c3b329c7e1166a0812",
    "e72e7f718000d7c294242cb86b28bfe52b37c7d9d631e93fb7826026dd71ec19",
    "b458c0ba0b562f378b28598463694ce9dd66f43fd4c6fbb4a3ce4a2b3fd37caa",
}

ABS_PATH = re.compile("|".join([
    "/" + "Users/", "/" + "home/", "/" + "Volumes/", "/" + "private/var/",
    r"\b[A-Za-z]:\\", r"(?<![\w.])~" + "/",
]))
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}\b")
WEIGHT_SUFFIXES = {".safetensors", ".bin", ".gguf", ".pt", ".pth", ".ckpt", ".npz",
                   ".npy", ".parquet", ".arrow", ".h5", ".onnx", ".mlpackage"}


def release_files(root: Path = ROOT):
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_dir():
            continue
        parts = p.relative_to(root).parts
        if any(
            part == "__pycache__" or (part == ".git" and (root / Path(*parts[: i + 1])).is_dir())
            for i, part in enumerate(parts[:-1])
        ):
            continue
        out.append(p.relative_to(root).as_posix())
    return out


def text(rel, root: Path = ROOT):
    return (root / rel).read_text(encoding="utf-8")


def scan_text(rel, root: Path = ROOT):
    return (root / rel).read_bytes().decode("utf-8", errors="replace")


def ngrams(s, n_max=4):
    words = re.findall(r"[a-z0-9]+", s.lower())
    for n in range(1, n_max + 1):
        for i in range(len(words) - n + 1):
            yield " ".join(words[i:i + n])


def run(*args):
    return subprocess.run([sys.executable, "-B", str(ROOT / "reproduce.py"), *args],
                          capture_output=True, text=True, cwd=ROOT, timeout=600)


class TestReleaseBlocks(unittest.TestCase):
    def test_all_seven_blocks_present(self):
        self.assertEqual(len(BLOCKS), 7)
        for block, files in BLOCKS.items():
            for f in files:
                with self.subTest(block=block, file=f):
                    self.assertTrue((ROOT / f).is_file(), f"missing {f}")
                    self.assertGreater((ROOT / f).stat().st_size, 0)

    def test_no_unexpected_files(self):
        extra = sorted(set(release_files()) - ALLOWED)
        self.assertEqual(extra, [], f"unexpected files in release: {extra}")

    def test_license_is_apache2(self):
        lic = text("LICENSE")
        self.assertIn("Apache License", lic)
        self.assertIn("Version 2.0, January 2004", lic)
        self.assertIn("license: Apache-2.0", text("CITATION.cff"))

    def test_readme_headline_and_command(self):
        r = text("README.md")
        head = r[: r.index("## Reproduce")]
        for needle in ["B5_soscale_d05", "0.4265", "57.35", "N0_absmax", "Qwen3.5-9B",
                       "indistinguishable", "CovBias", "HumanEval-164", "single calibration seed",
                       "1.0", "L4", "12,288"]:
            with self.subTest(needle=needle):
                self.assertIn(needle, head)
        self.assertIn("make reproduce", r)
        self.assertIn("PASS: 28/28 checks", r)
        self.assertIn("LIMITATIONS.md", r)
        self.assertIn("ERRATA.md", r)

    def test_readme_tables_match_data(self):
        data = json.loads(text("data/MASTER_METRICS.json"))
        rep = data["reported"]
        r = text("README.md").replace("−", "-")
        arm_rows = re.findall(r"^\| `(\w+)` \| \**([\d.]+)\** \| ([\d.]+) – ([\d.]+) \|", r, re.M)
        self.assertEqual(len(arm_rows), 10)
        for arm, est, lo, hi in arm_rows:
            w = rep["worst_domain_relative_kl"][arm]
            with self.subTest(arm=arm):
                self.assertEqual(est, f"{w['estimate']:.4f}")
                self.assertEqual(lo, f"{w['ci95'][0]:.4f}")
                self.assertEqual(hi, f"{w['ci95'][1]:.4f}")
        con_rows = re.findall(r"^\| `(\w+)` \| `(\w+)` \| ([+-]?[\d.]+) \| ([+-]?[\d.]+) to ([+-]?[\d.]+) \|",
                              r, re.M)
        self.assertEqual(len(con_rows), 8)
        for arm, base, d, lo, hi in con_rows:
            c = next(x for x in rep["primary_contrasts"] if x["arm"] == arm and x["baseline"] == base)
            with self.subTest(arm=arm, base=base):
                self.assertAlmostEqual(float(d), c["delta_pct"], delta=0.0051)
                self.assertAlmostEqual(float(lo), c["ci95"][0], delta=0.0051)
                self.assertAlmostEqual(float(hi), c["ci95"][1], delta=0.0051)

    def test_errata_content(self):
        e = text("ERRATA.md")
        for needle in ["2.4 %", "70.7 %", "147", "17", "164", "R43", "R49",
                       "IndentationError", "before"]:
            with self.subTest(needle=needle):
                self.assertIn(needle, e)
        low = e.lower()
        self.assertNotIn("pull request", low)
        self.assertNotIn("upstream bug", low)

    def test_notice_lists_third_party_terms_without_redistribution(self):
        n = text("NOTICE")
        for name in ["Qwen", "Mistral", "Llama", "HumanEval", "GSM8K", "C4", "WikiText"]:
            with self.subTest(name=name):
                self.assertIn(name, n)
        self.assertIn("NO model weights", n)
        self.assertIn("NO", n.split("text from any dataset")[0][-40:])
        self.assertIn("Apache-2.0", n.split("Qwen3.5-9B")[1].splitlines()[0])
        self.assertIn("arXiv:2611.16426", n)
        cff = text("CITATION.cff")
        self.assertIn("SelfHostedSI", cff)
        self.assertIn("https://github.com/SelfHostedSI/r53-nvfp4-soscale-repro", cff)
        self.assertIn("arXiv:2611.16426", cff)
        self.assertNotIn("example.invalid", cff)
        self.assertNotIn("PUBLIC_AUTHOR_HANDLE", cff)


class TestNoLeaks(unittest.TestCase):
    def test_no_absolute_paths(self):
        for rel in release_files():
            with self.subTest(file=rel):
                hits = ABS_PATH.findall(scan_text(rel))
                self.assertEqual(hits, [], f"absolute path in {rel}")

    def test_no_banned_superlatives(self):
        for rel in release_files():
            if rel == "test_p07_repro.py":
                continue
            grams = set(ngrams(scan_text(rel)))
            with self.subTest(file=rel):
                self.assertEqual([p for p in BANNED_PHRASES
                                  if " ".join(re.findall(r"[a-z0-9]+", p)) in grams], [])

    def test_no_pii(self):
        for rel in release_files():
            t = scan_text(rel)
            with self.subTest(file=rel):
                self.assertEqual(EMAIL.findall(t), [], f"e-mail address in {rel}")
                self.assertEqual(IBAN.findall(t), [], f"IBAN-like string in {rel}")
                found = {g for g in ngrams(t)
                         if hashlib.sha256((SALT + g).encode()).hexdigest() in PRIVATE_TERM_HASHES}
                self.assertEqual(len(found), 0, f"{len(found)} non-public term(s) in {rel}")

    def test_hidden_dotfiles_are_scanned_and_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "repo"
            shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            planted_email = "leak" + "@" + "example.org"
            planted_path = "/" + "Users" + "/someone/secret"
            (copy / ".notes").write_text(f"contact: {planted_email}\n{planted_path}\n",
                                          encoding="utf-8")
            (copy / ".cache").mkdir()
            (copy / ".cache/n.md").write_text("Unverified world record claim.\n", encoding="utf-8")
            (copy / ".env").write_text("API_TOKEN=test\n", encoding="utf-8")
            files = release_files(copy)
            for expected in (".gitignore", ".notes", ".cache/n.md", ".env"):
                self.assertIn(expected, files)
            self.assertTrue(set(files) - ALLOWED)
            self.assertTrue(ABS_PATH.findall(scan_text(".notes", copy)))
            self.assertTrue(EMAIL.findall(scan_text(".notes", copy)))
            self.assertIn("world record", set(ngrams(scan_text(".cache/n.md", copy))))

    def test_hash_scan_detects_a_planted_term(self):
        # Proves the scan works without naming a real term: plant a synthetic one.
        planted = "zz-synthetic-canary"
        h = hashlib.sha256((SALT + " ".join(re.findall(r"[a-z0-9]+", planted))).encode()).hexdigest()
        grams = {hashlib.sha256((SALT + g).encode()).hexdigest()
                 for g in ngrams(f"text with {planted} inside")}
        self.assertIn(h, grams)
        self.assertEqual(len(PRIVATE_TERM_HASHES), 21)

    def test_no_weights_or_corpus_text(self):
        for rel in release_files():
            p = ROOT / rel
            with self.subTest(file=rel):
                self.assertNotIn(p.suffix.lower(), WEIGHT_SUFFIXES)
                self.assertLess(p.stat().st_size, 1_000_000)
        data = json.loads(text("data/MASTER_METRICS.json"))

        def strings(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    yield k
                    yield from strings(v)
            elif isinstance(o, list):
                for v in o:
                    yield from strings(v)
            elif isinstance(o, str):
                yield o
        longest = max(len(s) for s in strings(data))
        self.assertLess(longest, 200, "long string in data could be corpus text")

    def test_data_digest(self):
        raw = (ROOT / "data/MASTER_METRICS.json").read_bytes()
        expected = text("data/MASTER_METRICS.sha256.txt").split()[0]
        self.assertEqual(hashlib.sha256(raw).hexdigest(), expected)


class TestReproduce(unittest.TestCase):
    def test_cpu_self_test(self):
        p = run("--self-test")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("PASS:", p.stdout)
        self.assertNotIn("[FAIL]", p.stdout)

    def test_full_reproduction(self):
        p = run("--json")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        res = json.loads(p.stdout)
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["failed"], [])
        self.assertEqual(f"{res['b5_worst_ratio']:.4f}", "0.4265")
        self.assertEqual(f"{res['b5_delta_pct']:.2f}", "-57.35")
        self.assertTrue(all(abs(p - 1.0) < 1e-12 for p in res["humaneval"]["p_holm"]))

    def test_stdlib_only_path(self):
        p = run("--no-numpy")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("[SKIP] exact bootstrap replay", p.stdout)

    def test_reproduce_reads_only_repo_files(self):
        src = text("reproduce.py")
        self.assertNotRegex(src, r"\bopen\(|urllib|socket|requests|subprocess")
        self.assertIn('HERE / "data" / "MASTER_METRICS.json"', src)

    def test_reproduce_rejects_bad_flags_hash_and_schema(self):
        conflict = run("--require-numpy", "--no-numpy")
        self.assertEqual(conflict.returncode, 2)
        zero_resamples = run("--no-numpy", "--stdlib-resamples", "0")
        self.assertEqual(zero_resamples.returncode, 2)

        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "repo"
            shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

            def run_copy(*args):
                return subprocess.run(
                    [sys.executable, "-B", str(copy / "reproduce.py"), *args],
                    capture_output=True, text=True, cwd=copy, timeout=60,
                )

            data_path = copy / "data" / "MASTER_METRICS.json"
            sha_path = copy / "data" / "MASTER_METRICS.sha256.txt"

            # Bad SHA-256 aborts immediately with FAIL JSON
            data_path.write_text('{"schema": "tampered"}\n', encoding="utf-8")
            bad_hash = run_copy("--json")
            self.assertEqual(bad_hash.returncode, 1)
            res = json.loads(bad_hash.stdout)
            self.assertEqual(res["status"], "FAIL")
            self.assertEqual(res["total"], 1)

            # Matching SHA-256 but empty upstream_rows fails schema check cleanly under --json
            obj = json.loads(text("data/MASTER_METRICS.json"))
            obj["upstream_rows"]["kl"] = []
            raw_bad = json.dumps(obj).encode("utf-8")
            data_path.write_bytes(raw_bad)
            sha_path.write_text(hashlib.sha256(raw_bad).hexdigest() + "  MASTER_METRICS.json\n",
                                encoding="utf-8")
            bad_schema = run_copy("--json")
            self.assertEqual(bad_schema.returncode, 1)
            res_schema = json.loads(bad_schema.stdout)
            self.assertEqual(res_schema["status"], "FAIL")
            self.assertIn("input and schema integrity", res_schema["failed"])

            # Matching SHA-256 but malformed JSON fails cleanly under --json
            raw_json = b"{broken-json"
            data_path.write_bytes(raw_json)
            sha_path.write_text(hashlib.sha256(raw_json).hexdigest() + "  MASTER_METRICS.json\n",
                                encoding="utf-8")
            bad_json = run_copy("--json")
            self.assertEqual(bad_json.returncode, 1)
            res_json = json.loads(bad_json.stdout)
            self.assertEqual(res_json["status"], "FAIL")


if __name__ == "__main__":
    unittest.main(verbosity=2)
