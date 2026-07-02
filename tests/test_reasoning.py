import pytest
import pandas as pd
from src.reasoning import generate_reasoning_for_candidate, generate_reasoning_for_all

def test_generate_reasoning_for_candidate():
    # Test case 1: Top-tier candidate
    row_top = {
        "candidate_id": "CAND_0000001",
        "profile_current_title": "Senior AI Engineer",
        "profile_years_of_experience": 8.5,
        "profile_current_company": "Razorpay",
        "profile_location": "Noida",
        "signal_notice_period_days": 30,
        "signal_willing_to_relocate": True,
        "rank": 1,
        "skills": [
            {"name": "Python"},
            {"name": "RAG"},
            {"name": "embeddings"}
        ],
        "trace_group_a": 0.9,
        "feat_product_trajectory": 0.9,
        "feat_assessment_verified": 0.8,
        "feat_github_activity": 0.7
    }
    
    reasoning_top = generate_reasoning_for_candidate(row_top)
    assert len(reasoning_top) > 10
    # Top-tier should have positive framing and mention Razorpay or experience
    assert "Razorpay" in reasoning_top or "Senior AI Engineer" in reasoning_top
    assert "8.5" in reasoning_top
    assert '"' not in reasoning_top  # Double quotes should be escaped/replaced
    
    # Test case 2: Bottom-tier candidate (rank 80)
    row_bottom = {
        "candidate_id": "CAND_0000080",
        "profile_current_title": "Software Engineer",
        "profile_years_of_experience": 3.0,
        "profile_current_company": "TCS",
        "profile_location": "Bangalore",
        "signal_notice_period_days": 90,
        "signal_willing_to_relocate": False,
        "rank": 80,
        "skills": [
            {"name": "Python"}
        ],
        "trace_group_a": 0.4,
        "feat_product_trajectory": 0.0,
        "feat_assessment_verified": 0.0,
        "feat_github_activity": 0.0,
        "feat_engagement_recency": 0.2
    }
    reasoning_bottom = generate_reasoning_for_candidate(row_bottom)
    assert len(reasoning_bottom) > 10
    # Should highlight concerns, like notice period or location
    assert "TCS" in reasoning_bottom or "Software Engineer" in reasoning_bottom
    assert "3.0" in reasoning_bottom
    assert "90 days" in reasoning_bottom or "unwilling to relocate" in reasoning_bottom or "lower score" in reasoning_bottom

def test_generate_reasoning_for_all():
    data = [
        {
            "candidate_id": "CAND_0000001",
            "profile_current_title": "Senior AI Engineer",
            "profile_years_of_experience": 8.5,
            "profile_current_company": "Razorpay",
            "profile_location": "Noida",
            "signal_notice_period_days": 30,
            "signal_willing_to_relocate": True,
            "rank": 1,
            "skills": [{"name": "Python"}],
            "trace_group_a": 0.9,
            "feat_product_trajectory": 0.9,
            "feat_assessment_verified": 0.8,
            "feat_github_activity": 0.7
        },
        {
            "candidate_id": "CAND_0000002",
            "profile_current_title": "ML Engineer",
            "profile_years_of_experience": 5.0,
            "profile_current_company": "CRED",
            "profile_location": "Pune",
            "signal_notice_period_days": 15,
            "signal_willing_to_relocate": True,
            "rank": 2,
            "skills": [{"name": "Python"}],
            "trace_group_a": 0.8,
            "feat_product_trajectory": 0.8,
            "feat_assessment_verified": 0.7,
            "feat_github_activity": 0.6
        }
    ]
    df = pd.DataFrame(data)
    df_reasoning = generate_reasoning_for_all(df)
    
    assert "reasoning" in df_reasoning.columns
    assert len(df_reasoning["reasoning"].unique()) == 2
    assert all(isinstance(r, str) and len(r) > 10 for r in df_reasoning["reasoning"])
