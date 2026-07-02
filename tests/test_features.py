import pytest
import pandas as pd
from src.features import extract_features

def test_extract_features_valid():
    data = [
        {
            "candidate_id": "CAND_0000001",
            "profile_years_of_experience": 6.0,
            "profile_current_title": "Senior AI Engineer",
            "profile_headline": "Applied ML Specialist",
            "profile_location": "Noida, Uttar Pradesh",
            "profile_country": "India",
            "career_history": [
                {"company": "Swiggy", "duration_months": 24}, # Product
                {"company": "TCS", "duration_months": 12}    # Service
            ],
            "skills": [
                {"name": "Python", "proficiency": "expert", "duration_months": 48, "endorsements": 10},
                {"name": "LLM", "proficiency": "advanced", "duration_months": 12, "endorsements": 5}
            ],
            "skill_assessment_scores": {"Python": 90.0},
            "signal_last_active_date": "2026-06-10",
            "signal_recruiter_response_rate": 0.8,
            "signal_open_to_work_flag": True,
            "signal_notice_period_days": 30,
            "signal_github_activity_score": 75,
            "signal_saved_by_recruiters_30d": 15,
            "signal_willing_to_relocate": True,
            "signal_preferred_work_mode": "hybrid",
            "profile_summary": "I build RAG systems and do LLM fine-tuning."
        }
    ]
    df = pd.DataFrame(data)
    df_feat = extract_features(df)
    
    assert len(df_feat) == 1
    assert df_feat.loc[0, "feat_experience_fit"] == 1.0
    assert df_feat.loc[0, "feat_title_match"] > 0.8
    # Product trajectory: Swiggy (24 months) vs Total (36 months) = 24/36 = 0.67
    assert pytest.approx(df_feat.loc[0, "feat_product_trajectory"], 0.01) == 0.67
    assert df_feat.loc[0, "feat_skill_overlap"] > 0.01
    assert df_feat.loc[0, "feat_skill_depth"] > 0.1
    assert df_feat.loc[0, "feat_assessment_verified"] > 0.1
    assert df_feat.loc[0, "feat_engagement_recency"] > 0.8
    assert df_feat.loc[0, "feat_notice_period"] == 0.9
    assert df_feat.loc[0, "feat_location_fit"] == 1.0
    assert "feat_salary_fit" in df_feat.columns
    assert "feat_jumpiness_penalty" in df_feat.columns
    assert "feat_proficiency_inflation_penalty" in df_feat.columns

def test_extract_features_missing_cols():
    # Test KeyError protection (very minimal dataframe missing almost all columns)
    data = [{"candidate_id": "CAND_0000001"}]
    df = pd.DataFrame(data)
    df_feat = extract_features(df)
    assert len(df_feat) == 1
    # Check that all features exist with safe default-computed scores
    assert "feat_experience_fit" in df_feat.columns
    assert "feat_title_match" in df_feat.columns
    assert "feat_product_trajectory" in df_feat.columns
    assert "feat_skill_overlap" in df_feat.columns
    assert "feat_salary_fit" in df_feat.columns
    assert df_feat.loc[0, "feat_salary_fit"] == 1.0 # 25.0 min salary default is ideal

def test_extract_features_salary_nan():
    import numpy as np
    data = [
        {"candidate_id": "CAND_0000001", "signal_expected_salary_range_inr_lpa": np.nan},
        {"candidate_id": "CAND_0000002", "signal_expected_salary_range_inr_lpa": {"min": 25.0, "max": 35.0}}
    ]
    df = pd.DataFrame(data)
    df_feat = extract_features(df)
    assert len(df_feat) == 2
    assert df_feat.loc[0, "feat_salary_fit"] == 1.0
    assert df_feat.loc[1, "feat_salary_fit"] == 1.0

