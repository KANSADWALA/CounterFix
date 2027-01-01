# Project

## Releases

- **Package:** [counterfix on PyPI](https://pypi.org/project/counterfix/). Versions follow
  semantic versioning; as a 0.x project, APIs may still change between minor versions.
- **What changed in each version:**
  [CHANGELOG](https://github.com/KANSADWALA/CounterFix/blob/main/CHANGELOG.md). A version
  marked "unreleased" there is in preparation and not yet on PyPI.
- **Upgrading:** [Upgrading to 0.5](migrating.md).

## Roadmap

Announced for 0.6: the extras `llamaindex`, `cache`, `cli` and `report`, which install
nothing since 0.5, will be removed.

Next, with no version assigned:

1. Read Langfuse and MLflow traces, so failures found there can be explained and fixed.
2. A public dataset of diagnosed failures with their verified fixes.
3. Larger labelled sets and full profiles for more models.
4. A BFCL loader, so the tool-use probe set can compare models.

Three gaps in the verdict listed as open up to 0.5.2 (a verified change could hide another
new failure type, the summary status could hide a regression, a self-judged verification
of F4 to F9 was not labelled) were closed in 0.5.3; the remaining limits are in
[Limitations](limitations.md).

## Evidence

- [Measured results](results.md): detection accuracy on labelled sets, the fix-search
  simulations, the harm-check measurement, with dates and the engine version they were
  measured with.
- [Limitations](limitations.md): what has not been measured. No fix-success rate is claimed
  (the independent measurement covers 38 failures and two models), and the harm
  check is not validated for serious harm.
- [How it works](concepts.md#why-the-baseline-matters): the statistical test behind
  "verified".
- An external review of 0.5.5 and three retests: every case they reported is now a test
  (`tests/test_external_*.py`), fixed in 0.5.6.

## Contributing

Bug reports, failure cases a check gets wrong, new fixes and docs improvements are
welcome: [CONTRIBUTING.md](https://github.com/KANSADWALA/CounterFix/blob/main/CONTRIBUTING.md).
The test suite runs offline: no live API calls and no key.

```bash
pip install -e ".[dev,openai]"
pytest
ruff check . && ruff format --check . && mypy && lint-imports
pip install -e ".[docs]" && mkdocs build --strict
```

CI runs these on Python 3.10 to 3.14 on Linux, and the tests on Windows (3.10 and 3.13) and
with every optional integration installed.

## Security

Report vulnerabilities privately (GitHub: Security, then Report a vulnerability):
[SECURITY.md](https://github.com/KANSADWALA/CounterFix/blob/main/SECURITY.md). How keys,
hosts and code execution are handled: [Safety of fixes](safety-overview.md#keys-hosts-and-code).

## License

MIT.
