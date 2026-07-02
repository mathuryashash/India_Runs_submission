import pytest
import pandas as pd
import tempfile
import os
import json
from src.scoring import populate_embedding_similarity, score_and_rank_candidates

def test_populate_embedding_similarity_lookup():
    data = [
        {"candidate_id": "CAND_0000001", "skills": [], "profile_current_title": "", "profile_summary": ""},
        {"candidate_id": "CAND_0000002", "skills": [], "profile_current_title": "", "profile_summary": ""}
    ]
    df = pd.DataFrame(data)
    
    # Save a mock lookup map
    similarity_map = {"CAND_0000001": 0.85}
    with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".json", encoding="utf-8") as f:
        json.dump(similarity_map, f)
        temp_name = f.name
        
    try:
        df_sim = populate_embedding_similarity(df, temp_name)
        assert df_sim.loc[0, "feat_embedding_similarity"] == 0.85
        # CAND_0000002 is not in map, defaults to neutral 0.5 when no JD available
        assert df_sim.loc[1, "feat_embedding_similarity"] == 0.5
    finally:
        os.unlink(temp_name)

def test_score_and_rank_candidates():
    # Setup two clean candidates, one blacklist, one rule honeypot
    data = [
        {
            "candidate_id": "CAND_0000001",
            "is_blacklisted": False, "is_rule_honeypot": False,
            "feat_title_match": 0.9, "feat_product_trajectory": 0.8, "feat_experience_fit": 1.0,
            "feat_skill_overlap": 0.8, "feat_skill_depth": 0.7, "feat_endorsement_trust": 0.5, "feat_assessment_verified": 0.0,
            "feat_engagement_recency": 0.9, "feat_response_rate": 0.8, "feat_open_to_work": 1.0, "feat_notice_period": 0.9, "feat_github_activity": 0.7, "feat_recruiter_demand": 0.5,
            "feat_location_fit": 1.0, "feat_relocation_willingness": 1.0, "feat_work_mode_match": 1.0, "feat_salary_fit": 0.9,
            "feat_skill_count_penalty": 0.0, "feat_keyword_density_penalty": 0.0, "feat_jumpiness_penalty": 0.0, "feat_proficiency_inflation_penalty": 0.0,
            "career_history": [{"company": "Swiggy", "duration_months": 24}]
        },
        {
            "candidate_id": "CAND_0000002",
            "is_blacklisted": True, "is_rule_honeypot": False, # blacklisted honeypot
            "feat_title_match": 0.9, "feat_product_trajectory": 0.8, "feat_experience_fit": 1.0,
            "feat_skill_overlap": 0.8, "feat_skill_depth": 0.7, "feat_endorsement_trust": 0.5, "feat_assessment_verified": 0.0,
            "feat_engagement_recency": 0.9, "feat_response_rate": 0.8, "feat_open_to_work": 1.0, "feat_notice_period": 0.9, "feat_github_activity": 0.7, "feat_recruiter_demand": 0.5,
            "feat_location_fit": 1.0, "feat_relocation_willingness": 1.0, "feat_work_mode_match": 1.0, "feat_salary_fit": 0.9,
            "feat_skill_count_penalty": 0.0, "feat_keyword_density_penalty": 0.0, "feat_jumpiness_penalty": 0.0, "feat_proficiency_inflation_penalty": 0.0,
            "career_history": []
        },
        {
            "candidate_id": "CAND_0000003",
            "is_blacklisted": False, "is_rule_honeypot": False,
            "feat_title_match": 0.9, "feat_product_trajectory": 0.0, "feat_experience_fit": 1.0, # Services only career (trajectory=0.0)
            "feat_skill_overlap": 0.8, "feat_skill_depth": 0.7, "feat_endorsement_trust": 0.5, "feat_assessment_verified": 0.0,
            "feat_engagement_recency": 0.9, "feat_response_rate": 0.8, "feat_open_to_work": 1.0, "feat_notice_period": 0.9, "feat_github_activity": 0.7, "feat_recruiter_demand": 0.5,
            "feat_location_fit": 1.0, "feat_relocation_willingness": 1.0, "feat_work_mode_match": 1.0, "feat_salary_fit": 0.9,
            "feat_skill_count_penalty": 0.0, "feat_keyword_density_penalty": 0.0, "feat_jumpiness_penalty": 0.0, "feat_proficiency_inflation_penalty": 0.0,
            "career_history": [{"company": "TCS", "duration_months": 24}] # Only service jobs
        },
        {
            "candidate_id": "CAND_0000004",
            "is_blacklisted": False, "is_rule_honeypot": True, # rule-detected honeypot
            "feat_title_match": 0.9, "feat_product_trajectory": 0.8, "feat_experience_fit": 1.0,
            "feat_skill_overlap": 0.8, "feat_skill_depth": 0.7, "feat_endorsement_trust": 0.5, "feat_assessment_verified": 0.0,
            "feat_engagement_recency": 0.9, "feat_response_rate": 0.8, "feat_open_to_work": 1.0, "feat_notice_period": 0.9, "feat_github_activity": 0.7, "feat_recruiter_demand": 0.5,
            "feat_location_fit": 1.0, "feat_relocation_willingness": 1.0, "feat_work_mode_match": 1.0, "feat_salary_fit": 0.9,
            "feat_skill_count_penalty": 0.0, "feat_keyword_density_penalty": 0.0, "feat_jumpiness_penalty": 0.0, "feat_proficiency_inflation_penalty": 0.0,
            "career_history": [{"company": "Swiggy", "duration_months": 24}]
        }
    ]
    df = pd.DataFrame(data)
    ranked = score_and_rank_candidates(df)
    
    # We keep all in ranked, but let's check their scores and ranks
    cand_1_row = ranked[ranked["candidate_id"] == "CAND_0000001"].iloc[0]
    cand_2_row = ranked[ranked["candidate_id"] == "CAND_0000002"].iloc[0]
    cand_3_row = ranked[ranked["candidate_id"] == "CAND_0000003"].iloc[0]
    cand_4_row = ranked[ranked["candidate_id"] == "CAND_0000004"].iloc[0]
    
    # Assert ranks
    assert cand_1_row["rank"] == 1
    # CAND_3 is services-only (multiplier 0.1)
    # CAND_4 is rule honeypot (multiplier 0.1)
    # CAND_2 is blacklisted (multiplier 0.0)
    assert cand_2_row["score"] == 0.0
    
    # Tighter checks on specific scores
    base_score = 0.35 * (0.9*0.3 + 0.8*0.3 + 1.0*0.2 + 0.5*0.2) + 0.30*(0.8*0.4 + 0.7*0.4 + 0.5*0.1) + 0.20*(0.9*0.3 + 0.8*0.3 + 1.0*0.1 + 0.9*0.2 + 0.7*0.05 + 0.5*0.05) + 0.10*(1.0*0.4 + 1.0*0.2 + 1.0*0.2 + 0.9*0.2) + 0.05*(1.0)
    assert pytest.approx(cand_1_row["score"], 0.01) == round(base_score, 4)
    assert cand_3_row["score"] > 0
    assert cand_4_row["score"] > 0
    assert cand_1_row["score"] > cand_3_row["score"] * 9
