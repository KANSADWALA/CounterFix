"""Run any bench script or counterfix command under a hard HTTP request cap, with a manifest.

    python bench/run_counted.py --cap groq=120 --cap gemini=200 \
        --manifest bench/results/runs/x.json -- bench/fix_seed.py --type F1
    python bench/run_counted.py --cap groq=330 --manifest ... -- counterfix benchmark injection \
        --model groq:openai/gpt-oss-120b --fix 10

A provider without a --cap cannot send any request. At the cap the run stops like Ctrl+C
(resumable scripts keep finished items); the manifest is written either way.
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench._harness import BudgetStop, Harness, load_prices


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--cap", action="append", default=[], metavar="PROVIDER=N", help="HTTP request cap"
    )
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--prices", help="JSON {model: {input, output}} in $ per 1M tokens")
    ap.add_argument(
        "--model", action="append", default=[], dest="models", help="recorded in the manifest"
    )
    ap.add_argument(
        "--data", action="append", default=[], help="data file to hash into the manifest"
    )
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        ap.error("give the script or 'counterfix ...' to run after --")
    caps = {}
    for item in args.cap:
        provider, _, n = item.partition("=")
        caps[provider] = int(n)
    harness = Harness(caps, name=" ".join(command), prices=load_prices(args.prices))
    harness.install()
    code = 0
    try:
        if command[0] == "counterfix":
            from counterfix.cli import main as cli_main

            code = cli_main(command[1:]) or 0
        else:
            sys.argv = command
            runpy.run_path(command[0], run_name="__main__")
    except BudgetStop as stop:
        print(f"\nStopped: {stop}", file=sys.stderr)
        code = 3
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        doc = harness.write_manifest(
            args.manifest, models=args.models, data_files=args.data, exit_code=code
        )
        http = doc["http"]
        print(
            f"HTTP sent {http['sent']}, refused {http['refused_unsent']}; manifest {args.manifest}",
            file=sys.stderr,
        )
    return code


if __name__ == "__main__":
    sys.exit(main())
