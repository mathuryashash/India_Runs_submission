import pytest
import pandas as pd
from src.honeypots import check_is_honeypot, flag_honeypots

def test_clean_candidate():
    candidate = {
        "profile_years_of_experience": 5.0,
        "career_history": [
            {"duration_months": 24, "company": "A"},
            {"duration_months": 36, "company": "B"}
        ],
        "skills": [
            {"name": "Python", "proficiency": "advanced", "duration_months": 36}
        ],
        "skill_assessment_scores": {"Python": 90.0}
    }
    is_hp, reason = check_is_honeypot(candidate)
    assert not is_hp
    assert reason == ""

def test_experience_mismatch_honeypot():
    candidate = {
        "profile_years_of_experience": 10.0,
        "career_history": [
            {"duration_months": 12, "company": "A"}
        ],
        "skills": [],
        "skill_assessment_scores": {}
    }
    is_hp, reason = check_is_honeypot(candidate)
    assert is_hp
    assert "experience_mismatch" in reason

def test_skill_zero_duration_honeypot():
    candidate = {
        "profile_years_of_experience": 5.0,
        "career_history": [
            {"duration_months": 60, "company": "A"}
        ],
        "skills": [
            {"name": "Python", "proficiency": "expert", "duration_months": 0}
        ],
        "skill_assessment_scores": {}
    }
    is_hp, reason = check_is_honeypot(candidate)
    assert is_hp
    assert "skill_zero_duration" in reason

def test_assessment_mismatch_honeypot():
    candidate = {
        "profile_years_of_experience": 5.0,
        "career_history": [
            {"duration_months": 60, "company": "A"}
        ],
        "skills": [
            {"name": "Python", "proficiency": "expert", "duration_months": 36}
        ],
        "skill_assessment_scores": {"Java": 90.0}
    }
    is_hp, reason = check_is_honeypot(candidate)
    assert is_hp
    assert "assessment_mismatch" in reason

def test_flag_honeypots_df():
    data = [
        {
            "candidate_id": "CAND_0000001",
            "profile_years_of_experience": 5.0,
            "career_history": [{"duration_months": 60}],
            "skills": [],
            "skill_assessment_scores": {}
        },
        {
            "candidate_id": "CAND_0000002",
            "profile_years_of_experience": 10.0,
            "career_history": [{"duration_months": 12}], # mismatch
            "skills": [],
            "skill_assessment_scores": {}
        }
    ]
    df = pd.DataFrame(data)
    df = flag_honeypots(df)
    assert len(df) == 2
    assert not df.loc[0, "is_honeypot"]
    assert df.loc[1, "is_rule_honeypot"]
    assert df.loc[1, "is_honeypot"]
    assert not df.loc[1, "is_blacklisted"]
    assert "experience_mismatch" in df.loc[1, "honeypot_reason"]

def test_blacklist_filtering():
    data = [
        {
            "candidate_id": "CAND_0000001",
            "profile_years_of_experience": 5.0,
            "career_history": [{"duration_months": 60}],
            "skills": [],
            "skill_assessment_scores": {}
        },
        {
            "candidate_id": "CAND_0000002",
            "profile_years_of_experience": 5.0,
            "career_history": [{"duration_months": 60}],
            "skills": [],
            "skill_assessment_scores": {}
        }
    ]
    df = pd.DataFrame(data)
    blacklist = {"CAND_0000002"}
    df = flag_honeypots(df, blacklist)
    assert len(df) == 2
    assert not df.loc[0, "is_honeypot"]
    assert df.loc[1, "is_blacklisted"]
    assert df.loc[1, "is_honeypot"]
    assert not df.loc[1, "is_rule_honeypot"]
    assert "blacklist_match" in df.loc[1, "honeypot_reason"]

def test_salary_inversion_honeypot():
    candidate_clean = {
        "signal_expected_salary_range_inr_lpa": {"min": 10.0, "max": 20.0}
    }
    candidate_inverted = {
        "signal_expected_salary_range_inr_lpa": {"min": 30.0, "max": 20.0}
    }
    
    # Check default (False)
    is_hp, reason = check_is_honeypot(candidate_inverted, check_salary_inversion=False)
    assert not is_hp
    
    # Check enabled (True)
    is_hp, reason = check_is_honeypot(candidate_inverted, check_salary_inversion=True)
    assert is_hp
    assert "salary_inversion" in reason
    
    # Clean check
    is_hp, reason = check_is_honeypot(candidate_clean, check_salary_inversion=True)
    assert not is_hp

