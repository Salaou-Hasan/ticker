import json

import script_utils


def test_repo_paths_point_to_expected_directories():
    assert script_utils.ROOT_DIR.name == "ticker"
    assert script_utils.SCRIPTS_DIR == script_utils.ROOT_DIR / "scripts"
    assert script_utils.BENCHMARKS_DIR == script_utils.ROOT_DIR / "benchmarks"
    assert (script_utils.BENCHMARKS_DIR / "benchmark.jsonl").is_file()


def test_jsonl_helpers_skip_blank_lines_and_report_line(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert script_utils.load_jsonl(path) == [{"a": 1}, {"a": 2}]

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"ok": true}\n{bad}\n', encoding="utf-8")
    try:
        script_utils.load_jsonl(bad)
    except ValueError as exc:
        assert "line 2" in str(exc)
    else:
        raise AssertionError("expected invalid JSONL error")


def test_write_json_roundtrip_and_creates_parent(tmp_path):
    path = tmp_path / "nested" / "report.json"
    payload = {"ok": True, "items": [1, 2]}
    script_utils.write_json(path, payload)
    assert json.loads(path.read_text(encoding="utf-8")) == payload


def test_stable_seed_is_deterministic_and_bounded():
    a = script_utils.stable_seed("question-1", 20261229)
    b = script_utils.stable_seed("question-1", 20261229)
    c = script_utils.stable_seed("question-2", 20261229)
    assert a == b
    assert a != c
    assert 0 <= a < 2**31 - 1


def test_sha256_file_matches_known_digest(tmp_path):
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    assert script_utils.sha256_file(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_chunked_preserves_order_and_tail():
    assert list(script_utils.chunked(range(5), 2)) == [[0, 1], [2, 3], [4]]


def test_write_jsonl_roundtrip(tmp_path):
    path = tmp_path / "rows.jsonl"
    script_utils.write_jsonl(path, [{"a": 1}, {"a": 2}])
    assert script_utils.load_jsonl(path) == [{"a": 1}, {"a": 2}]


def test_mean_and_percentile_match_report_helpers():
    assert script_utils.mean([1, None, 3]) == 2.0
    assert script_utils.mean([]) == 0.0
    assert script_utils.percentile([1, 2, 3], 50) == 2
    assert script_utils.percentile([1, 2, 3, 4], 50) == 3
    assert script_utils.percentile([], 95) is None
