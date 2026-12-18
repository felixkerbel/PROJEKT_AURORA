import argparse
import json
from pathlib import Path


def run_smoke_test(fixture_path: Path) -> None:
    try:
        with fixture_path.open("r", encoding="utf-8") as fixture_file:
            fixture = json.load(fixture_file)
    except OSError as error:
        raise SystemExit(
            f"Cannot read smoke fixture '{fixture_path}': {error}"
        ) from error
    except json.JSONDecodeError as error:
        raise SystemExit(f"Smoke fixture is not valid JSON: {error}") from error
    except UnicodeError as error:
        raise SystemExit(f"Smoke fixture is not valid UTF-8: {error}") from error

    if not isinstance(fixture, dict):
        raise SystemExit("Smoke fixture must contain a JSON object:")

    fixture_id = fixture.get("fixture_id")
    if not isinstance(fixture_id, str) or not fixture_id.strip():
        raise SystemExit("Smoke fixture must have a non-empty 'fixture_id'.")

    if fixture.get("kind") != "synthetic":
        raise SystemExit("Smoke fixture must have kind 'synthetic'.")

    print(f"Smoke test passed: loaded synthetic fixture '{fixture_id}'.")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="aurora",
        description=(
            "AURORA: open-source language model and verified "
            "financial reasoning research."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    smoke_parser = subparsers.add_parser(
        "smoke",
        help="load the local offline smoke-test fixture",
    )
    smoke_parser.add_argument(
        "--fixture",
        type=Path,
        default=Path("benchmarks/fixtures/m0_smoke.json"),
        help="path to the local JSON fixture",
    )

    args = parser.parse_args()
    if args.command == "smoke":
        run_smoke_test(args.fixture)