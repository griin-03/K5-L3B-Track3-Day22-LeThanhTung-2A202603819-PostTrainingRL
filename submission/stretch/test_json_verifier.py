"""Tests for Bonus S3 strict JSON verifier."""

from submission.stretch.json_verifier import verify_json_answer


def test_valid_json_answer():
    assert verify_json_answer('{"answer": 135}', 135) == 1.0
    assert verify_json_answer('  {"answer": -24}\n', -24) == 1.0
    assert verify_json_answer('{"answer": 0}', 0) == 1.0


def test_blocks_duplicate_keys():
    assert verify_json_answer('{"answer": 999, "answer": 135}', 135) == 0.0


def test_blocks_bool_values():
    assert verify_json_answer('{"answer": true}', 1) == 0.0
    assert verify_json_answer('{"answer": false}', 0) == 0.0


def test_blocks_wrong_value_and_schema():
    assert verify_json_answer('{"answer": 134}', 135) == 0.0
    assert verify_json_answer('{"answer": "135"}', 135) == 0.0
    assert verify_json_answer('{"answer": 135.0}', 135) == 0.0
    assert verify_json_answer('{"answer": 135, "extra": 1}', 135) == 0.0
    assert verify_json_answer("not json", 135) == 0.0
