"""Deterministically generate or verify fixtures/nms.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nmscliff.fixtures import build_suite, dumps_suite  # noqa: E402

FIXTURE_PATH = ROOT / "fixtures" / "nms.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify checked-in fixtures/nms.json matches deterministic regeneration",
    )
    args = parser.parse_args(argv)
    suite = build_suite()
    text = dumps_suite(suite)
    if args.check:
        if not FIXTURE_PATH.is_file():
            print(f"missing fixture suite: {FIXTURE_PATH}", file=sys.stderr)
            return 1
        if FIXTURE_PATH.read_text(encoding="utf-8") != text:
            print("fixtures/nms.json is stale relative to generator", file=sys.stderr)
            return 1
        print(
            f"fixtures fresh: {len(suite['boundary'])} boundary, "
            f"{len(suite['controls'])} controls, "
            f"{len(suite['dispatch_cliff']['witnesses'])} cliff witnesses"
        )
        return 0
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(text, encoding="utf-8")
    print(
        f"wrote {FIXTURE_PATH.relative_to(ROOT)}: {len(suite['boundary'])} boundary, "
        f"{len(suite['controls'])} controls, "
        f"{len(suite['dispatch_cliff']['witnesses'])} cliff witnesses"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
