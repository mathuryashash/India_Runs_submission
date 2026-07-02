import os
import json
import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

def populate_embedding_similarity(df, precompute_path, jd_path=None):
    """
    Populates 'feat_embedding_similarity' from the precomputed JSON map.
    If the map file does not exist, or a candidate is missing, defaults to 0.5 (neutral).
    Contains no SentenceTransformers imports or CPU encoding at runtime for speed and safety.
    """
    df = df.copy()
    
    # 1. Try to load precomputed embeddings
    similarity_map = {}
    if precompute_path and os.path.exists(precompute_path):
        logger.info(f"Loading precomputed embeddings from {precompute_path}...")
        try:
            with open(precompute_path, "r", encoding="utf-8") as f:
                similarity_map = json.load(f)
        except Exception as e:
            logger.error(f"Error loading precomputed embeddings: {e}")
    else:
        logger.warning(f"Precomputed embeddings file not found or not specified at {precompute_path}. Defaulting to neutral (0.5).")
        
    # 2. Populate scores
    scores = []
    fallback_count = 0
    for idx, row in df.iterrows():
        cid = row["candidate_id"]
        if cid in similarity_map:
            scores.append(similarity_map[cid])
        else:
            fallback_count += 1
            scores.append(0.5) # Default neutral if missing
                
    if fallback_count > 0:
        logger.info(f"Assigned neutral default similarity (0.5) for {fallback_count} candidate(s).")
        
    df["feat_embedding_similarity"] = scores
    return df

def score_and_rank_candidates(df):
    """
    Calculates final weighted scores, applies honeypot multipliers, penalizes consulting services-only careers,
    and returns sorted top 100 candidates.
    
    Honeypot Gating Strategy:
    - Ground-truth blacklisted candidates (is_blacklisted=True) -> multiplier = 0.0 (completely excluded)
    - Heuristically flagged honeypots (is_rule_honeypot=True) -> multiplier = 0.1 (heavily penalized)
    """
    df = df.copy()
    
    # Ensure columns exist
    if "is_blacklisted" not in df.columns:
        df["is_blacklisted"] = False
    if "is_rule_honeypot" not in df.columns:
        df["is_rule_honeypot"] = False
        
    # Calculate Group A (Title & Career Relevance)
    if "feat_embedding_similarity" not in df.columns:
        df["feat_embedding_similarity"] = 0.5
        
    group_a = (
        df["feat_title_match"] * 0.3 +
        df["feat_product_trajectory"] * 0.3 +
        df["feat_experience_fit"] * 0.2 +
        df["feat_embedding_similarity"] * 0.2
    )
    
    # Calculate Group B (Skills Depth)
    group_b = (
        df["feat_skill_overlap"] * 0.4 +
        df["feat_skill_depth"] * 0.4 +
        df["feat_endorsement_trust"] * 0.1 +
        df["feat_assessment_verified"] * 0.1
    )
    
    # Calculate Group C (Behavioral Signals)
    group_c = (
        df["feat_engagement_recency"] * 0.3 +
        df["feat_response_rate"] * 0.3 +
        df["feat_open_to_work"] * 0.1 +
        df["feat_notice_period"] * 0.2 +
        df["feat_github_activity"] * 0.05 +
        df["feat_recruiter_demand"] * 0.05
    )
    
    # Calculate Group D (Location & Logistics)
    # Incorporates feat_salary_fit
    if "feat_salary_fit" not in df.columns:
        df["feat_salary_fit"] = 0.5
        
    group_d = (
        df["feat_location_fit"] * 0.4 +
        df["feat_relocation_willingness"] * 0.2 +
        df["feat_work_mode_match"] * 0.2 +
        df["feat_salary_fit"] * 0.2
    )
    
    # Calculate Group E (Anti-Stuffer Penalties)
    # Incorporates feat_jumpiness_penalty and feat_proficiency_inflation_penalty
    if "feat_jumpiness_penalty" not in df.columns:
        df["feat_jumpiness_penalty"] = 0.0
    if "feat_proficiency_inflation_penalty" not in df.columns:
        df["feat_proficiency_inflation_penalty"] = 0.0
        
    group_e_penalty = (
        df["feat_skill_count_penalty"] * 0.4 +
        df["feat_keyword_density_penalty"] * 0.3 +
        df["feat_jumpiness_penalty"] * 0.15 +
        df["feat_proficiency_inflation_penalty"] * 0.15
    )
    
    # Calculate Base final score
    base_scores = (
        group_a * 0.35 +
        group_b * 0.30 +
        group_c * 0.20 +
        group_d * 0.10 +
        (1.0 - group_e_penalty) * 0.05
    )
    
    # Apply strict Consulting Services-only career penalty
    trajectory = df["feat_product_trajectory"].values
    has_history = df["career_history"].apply(len).values > 0
    is_services_only = (trajectory == 0.0) & has_history
    
    base_scores = np.where(is_services_only, base_scores * 0.1, base_scores)
    
    # Apply Honeypot Gating Multipliers
    # Ground-truth blacklisted -> multiplier 0.0
    # Rule honeypot -> multiplier 0.1
    # Clean -> multiplier 1.0
    honeypot_multipliers = np.ones_like(base_scores)
    honeypot_multipliers[df["is_rule_honeypot"].values] = 0.1
    honeypot_multipliers[df["is_blacklisted"].values] = 0.0
    
    final_scores = base_scores * honeypot_multipliers
    
    # Store scores and traces directly on df
    df["score"] = np.round(final_scores, 4)
    df["trace_group_a"] = group_a
    df["trace_group_b"] = group_b
    df["trace_group_c"] = group_c
    df["trace_group_d"] = group_d
    df["trace_is_services_only"] = is_services_only
    df["trace_honeypot_multiplier"] = honeypot_multipliers
    
    # Tie-breaking logic: sort descending by score, then ascending by candidate_id
    # We use lexicographical sorting to resolve ties deterministically
    ranked_df = df.sort_values(by=["score", "candidate_id"], ascending=[False, True]).copy()
    
    # Take top 100
    top_100 = ranked_df.head(100).copy()
    
    # Assign ranks 1 to 100
    top_100["rank"] = range(1, len(top_100) + 1)
    
    return top_100
