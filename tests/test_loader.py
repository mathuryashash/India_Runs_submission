import pytest
import pandas as pd
import tempfile
import os
import json
from src.loader import load_candidates_stream, flatten_candidate

def test_flatten_candidate_valid():
    candidate = {
        "candidate_id": "CAND_0000001",
        "profile": {
            "anonymized_name": "John Doe",
            "years_of_experience": 5.0,
            "current_company": "Acme"
        },
        "career_history": [{"company": "Acme", "title": "Developer"}],
        "education": [],
        "skills": [],
        "redrob_signals": {
            "profile_completeness_score": 90.0,
            "skill_assessment_scores": {"Python": 80.0}
        }
    }
    flat = flatten_candidate(candidate)
    assert flat["candidate_id"] == "CAND_0000001"
    assert flat["profile_anonymized_name"] == "John Doe"
    assert flat["profile_years_of_experience"] == 5.0
    assert flat["signal_profile_completeness_score"] == 90.0
    assert flat["skill_assessment_scores"] == {"Python": 80.0}
    assert len(flat["career_history"]) == 1

def test_flatten_candidate_invalid_id():
    candidate = {"candidate_id": "INVALID_123"}
    with pytest.raises(ValueError, match="Invalid candidate_id format"):
        flatten_candidate(candidate)

def test_load_candidates_stream():
    candidates = [
        {
            "candidate_id": "CAND_0000001",
            "profile": {"anonymized_name": "A", "years_of_experience": 3.0},
            "career_history": [],
            "education": [],
            "skills": [],
            "redrob_signals": {}
        },
        {
            "candidate_id": "CAND_0000002",
            "profile": {"anonymized_name": "B", "years_of_experience": 4.0},
            "career_history": [],
            "education": [],
            "skills": [],
            "redrob_signals": {}
        }
    ]
    with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".jsonl", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c) + "\n")
        temp_name = f.name
        
    try:
        df = load_candidates_stream(temp_name)
        assert len(df) == 2
        assert list(df["candidate_id"]) == ["CAND_0000001", "CAND_0000002"]
        assert list(df["profile_anonymized_name"]) == ["A", "B"]
    finally:
        os.unlink(temp_name)

def test_flatten_candidate_invalid_prefix_collision():
    for invalid_id in ["CAND_1", "CAND_12", "CAND_123456", "CAND_12345678", "cand_0000001"]:
        candidate = {"candidate_id": invalid_id}
        with pytest.raises(ValueError, match="Invalid candidate_id format"):
            flatten_candidate(candidate)
