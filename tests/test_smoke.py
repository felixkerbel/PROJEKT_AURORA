import json

import pytest

from aurora_lab.cli import run_smoke_test


def test_smoke_accepts_a_valid_synthetic_fixture(tmp_path, capsys):
    fixture_path = tmp_path / "fixture.json"
    fixture_path.write_text(
        json.dumps(
            {
                "fixture_id": "test-fixture",
                "kind": "synthetic",
                "description": "A test fixture",
            }
        ),
        encoding="utf-8",
    )

    run_smoke_test(fixture_path)

    captured = capsys.readouterr()
    assert "test-fixture" in captured.out


def test_smoke_rejects_invalid_json(tmp_path):
    fixture_path = tmp_path / "broken.json"
    fixture_path.write_text("{", encoding="utf-8")

    with pytest.raises(SystemExit, match="Smoke fixture is not valid JSON"):
        run_smoke_test(fixture_path)


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("[]", "must contain a JSON object"),
        ('{"kind": "synthetic"}', "non-empty 'fixture_id'"),
        (
            '{"fixture_id": "test", "kind": "real"}',
            "kind 'synthetic'",
        ),
    ],
)
def test_smoke_rejects_invalid_fixture_data(tmp_path, contents, message):
    fixture_path = tmp_path / "invalid.json"
    fixture_path.write_text(contents, encoding="utf-8")

    with pytest.raises(SystemExit, match=message):
        run_smoke_test(fixture_path)


def test_smoke_reports_a_missing_fixture(tmp_path):
    fixture_path = tmp_path / "missing.json"

    with pytest.raises(SystemExit, match="Cannot read smoke fixture"):
        run_smoke_test(fixture_path)


def test_smoke_reports_non_utf8_fixture(tmp_path):
    fixture_path = tmp_path / "non-utf8.json"
    fixture_path.write_bytes(b"\xff")

    with pytest.raises(SystemExit, match="Smoke fixture is not valid UTF-8"):
        run_smoke_test(fixture_path)
