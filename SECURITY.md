# Security policy

## Scope

This repository contains a CPU-only verification script, aggregate JSON data and
documentation. It downloads nothing, executes no model code and loads no weights.
`reproduce.py` reads only files inside this repository and uses the Python standard
library. NumPy is optional.

## Reporting a vulnerability

Please use the hosting platform's **private vulnerability reporting** for this
repository. Do not open a public issue for security problems. Include the affected file
and steps to reproduce. We aim to acknowledge within 7 days.

Relevant reports include:

- code paths in `reproduce.py` or the tests that read or write outside the repository
- data in this repository that should not be public, such as personal data, credentials
  or third-party text
- integrity problems, such as a data file that no longer matches its recorded SHA-256

Errors in the numbers or methods are not security issues. Please report them publicly.
Confirmed errors are listed in [ERRATA.md](ERRATA.md).

## Supported versions

Only the latest commit on the default branch is supported.
