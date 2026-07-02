import numpy as np
import pandas as pd
import re
from datetime import datetime
from rapidfuzz import fuzz, process
import logging

logger = logging.getLogger(__name__)

# Constants
TARGET_DATE = datetime(2026, 6, 19)

AI_TITLES = [
    "Senior AI Engineer",
    "Founding AI Engineer",
    "AI Engineer",
    "Machine Learning Engineer",
    "ML Engineer",
    "Recommendation Systems Engineer",
    "Data Scientist",
    "Applied Scientist",
    "NLP Engineer",
    "Search Engineer",
    "Information Retrieval Engineer"
]

SERVICES_COMPANIES = {
    "TCS", "Infosys", "Wipro", "Capgemini", "HCL", "Accenture", 
    "Cognizant", "Tech Mahindra", "Mindtree", "Mphasis", "Genpact AI"
}

TARGET_SKILLS = {
    'embeddings', 'retrieval', 'ranking', 'nlp', 'llm', 'rag', 
    'vector database', 'python', 'fine-tuning', 'recommendation', 
    'search', 'pytorch', 'tensorflow', 'bert', 'transformer', 
    'machine learning', 'deep learning', 'pinecone', 'faiss', 
    'weaviate', 'qdrant', 'milvus', 'elasticsearch', 'opensearch', 
    'knowledge graph', 'information retrieval', 'natural language processing'
}

KEYWORD_PATTERN = re.compile(rf"\b({"|".join(re.escape(k) for k in TARGET_SKILLS)})\b", re.IGNORECASE)

PROFICIENCY_MULTIPLIERS = {
    "beginner": 0.25,
    "intermediate": 0.5,
    "advanced": 0.75,
    "expert": 1.0
}

def extract_features(df):
    """
    Computes normalized feature scores (0.0 to 1.0) for all candidates.
    Returns a copy of df with computed feature columns.
    """
    df = df.copy()

    # Ensure all required columns exist with safe defaults to prevent KeyErrors
    if "profile_years_of_experience" not in df.columns:
        df["profile_years_of_experience"] = 0.0
    if "profile_current_title" not in df.columns:
        df["profile_current_title"] = ""
    if "profile_headline" not in df.columns:
        df["profile_headline"] = ""
    if "profile_location" not in df.columns:
        df["profile_location"] = ""
    if "profile_country" not in df.columns:
        df["profile_country"] = ""
    if "profile_summary" not in df.columns:
        df["profile_summary"] = ""
    if "career_history" not in df.columns:
        df["career_history"] = [[] for _ in range(len(df))]
    if "skills" not in df.columns:
        df["skills"] = [[] for _ in range(len(df))]
    if "skill_assessment_scores" not in df.columns:
        df["skill_assessment_scores"] = [{} for _ in range(len(df))]
    if "signal_last_active_date" not in df.columns:
        df["signal_last_active_date"] = "2020-01-01"
    if "signal_recruiter_response_rate" not in df.columns:
        df["signal_recruiter_response_rate"] = 0.0
    if "signal_open_to_work_flag" not in df.columns:
        df["signal_open_to_work_flag"] = False
    if "signal_notice_period_days" not in df.columns:
        df["signal_notice_period_days"] = 90
    if "signal_github_activity_score" not in df.columns:
        df["signal_github_activity_score"] = -1.0
    if "signal_saved_by_recruiters_30d" not in df.columns:
        df["signal_saved_by_recruiters_30d"] = 0
    if "signal_willing_to_relocate" not in df.columns:
        df["signal_willing_to_relocate"] = False
    if "signal_preferred_work_mode" not in df.columns:
        df["signal_preferred_work_mode"] = "flexible"
    if "signal_expected_salary_range_inr_lpa" not in df.columns:
        df["signal_expected_salary_range_inr_lpa"] = [{"min": 25.0, "max": 25.0} for _ in range(len(df))]
    else:
        df["signal_expected_salary_range_inr_lpa"] = df["signal_expected_salary_range_inr_lpa"].apply(
            lambda x: x if isinstance(x, dict) else {"min": 25.0, "max": 25.0}
        )

    # 1. Experience Years Score (Group A)
    exp = df["profile_years_of_experience"].fillna(0.0).values
    exp_scores = np.zeros_like(exp, dtype=float)
    # 5-9 years is ideal (score 1.0)
    ideal_mask = (exp >= 5.0) & (exp <= 9.0)
    exp_scores[ideal_mask] = 1.0
    # Under 5 years: linear decay to 0
    under_mask = exp < 5.0
    exp_scores[under_mask] = exp[under_mask] / 5.0
    # Over 9 years: slow decay (decay to 0.5 at 19 years)
    over_mask = exp > 9.0
    exp_scores[over_mask] = np.maximum(0.3, 1.0 - (exp[over_mask] - 9.0) / 20.0)
    df["feat_experience_fit"] = exp_scores
    
    # 2. Fuzzy Title Match Score (Group A)
    titles = df["profile_current_title"].fillna("").values
    headlines = df["profile_headline"].fillna("").values
    title_scores = []
    for t, h in zip(titles, headlines):
        # Fuzzy match title and headline to target titles
        best_t_score = 0
        best_h_score = 0
        if t:
            best_t = process.extractOne(t, AI_TITLES, scorer=fuzz.token_set_ratio)
            best_t_score = best_t[1] if best_t else 0
        if h:
            best_h = process.extractOne(h, AI_TITLES, scorer=fuzz.token_set_ratio)
            best_h_score = best_h[1] if best_h else 0
        # Combine title and headline scores, weighting title higher
        score = max(best_t_score * 1.0, best_h_score * 0.8) / 100.0
        title_scores.append(min(1.0, score))
    df["feat_title_match"] = title_scores
    
    # 3. Product Trajectory Score (Group A)
    trajectory_scores = []
    for history in df["career_history"]:
        if not history:
            trajectory_scores.append(0.0)
            continue
        product_months = 0
        total_months = 0
        for job in history:
            company = job.get("company", "")
            dur = job.get("duration_months", 0)
            total_months += dur
            if company and company not in SERVICES_COMPANIES:
                product_months += dur
        # If total career was completely services, trajectory is 0.0
        # Otherwise, calculate product tenure ratio
        if total_months == 0:
            score = 0.5
        else:
            score = product_months / total_months
        trajectory_scores.append(score)
    df["feat_product_trajectory"] = trajectory_scores
    
    # 4. JD Skill Overlap Score (Group B)
    skill_overlaps = []
    skill_depths = []
    endorsement_trusts = []
    
    for idx, row in df.iterrows():
        skills = row.get("skills", [])
        if not skills:
            skill_overlaps.append(0.0)
            skill_depths.append(0.0)
            endorsement_trusts.append(0.0)
            continue
            
        matched_count = 0
        total_depth = 0.0
        total_endorsements = 0
        
        for s in skills:
            name = s.get("name", "").lower()
            if name in TARGET_SKILLS:
                matched_count += 1
                dur = s.get("duration_months", 0)
                prof = s.get("proficiency", "beginner")
                mult = PROFICIENCY_MULTIPLIERS.get(prof, 0.25)
                # Skill depth contribution: dur_months scaled (cap at 5 years / 60 months)
                total_depth += (min(60.0, dur) / 60.0) * mult
                total_endorsements += s.get("endorsements", 0)
                
        # Skill overlap: fraction of target skills matched
        overlap_score = matched_count / len(TARGET_SKILLS)
        skill_overlaps.append(overlap_score)
        
        # Skill depth: average depth of matched skills
        depth_score = (total_depth / matched_count) if matched_count > 0 else 0.0
        skill_depths.append(depth_score)
        
        # Endorsements trust: non-linear scale x / (x + 30)
        trust_score = total_endorsements / (total_endorsements + 30) if total_endorsements > 0 else 0.0
        endorsement_trusts.append(trust_score)
        
    df["feat_skill_overlap"] = skill_overlaps
    df["feat_skill_depth"] = skill_depths
    df["feat_endorsement_trust"] = endorsement_trusts
    
    # 5. Verified Assessment Score (Group B)
    assessment_scores = []
    for assessments in df["skill_assessment_scores"]:
        if not assessments:
            assessment_scores.append(0.0)
            continue
        # Average score of matching assessments
        relevant_scores = [score for skill, score in assessments.items() if skill.lower() in TARGET_SKILLS]
        if relevant_scores:
            assessment_scores.append(sum(relevant_scores) / (len(relevant_scores) * 100.0))
        else:
            assessment_scores.append(0.0)
    df["feat_assessment_verified"] = assessment_scores
    
    # 6. Engagement Recency Score (Group C)
    last_actives = df["signal_last_active_date"].fillna("2020-01-01").values
    recency_scores = []
    for active_str in last_actives:
        try:
            active_date = datetime.strptime(active_str, "%Y-%m-%d")
            delta_days = (TARGET_DATE - active_date).days
            if delta_days < 0:
                delta_days = 0
            # Half-life of 45 days
            score = np.exp(-np.log(2) * delta_days / 45.0)
            recency_scores.append(score)
        except:
            recency_scores.append(0.0)
    df["feat_engagement_recency"] = recency_scores
    
    # 7. Response Rate & Open To Work (Group C)
    df["feat_response_rate"] = df["signal_recruiter_response_rate"].fillna(0.0)
    df["feat_open_to_work"] = np.where(df["signal_open_to_work_flag"].fillna(False).values, 1.0, 0.5)
    
    # 8. Notice Period Penalty (Group C)
    notice_days = df["signal_notice_period_days"].fillna(90).values
    notice_scores = np.zeros_like(notice_days, dtype=float)
    notice_scores[notice_days <= 15] = 1.0
    notice_scores[(notice_days > 15) & (notice_days <= 30)] = 0.9
    notice_scores[(notice_days > 30) & (notice_days <= 60)] = 0.7
    notice_scores[(notice_days > 60) & (notice_days <= 90)] = 0.4
    notice_scores[notice_days > 90] = 0.1
    df["feat_notice_period"] = notice_scores
    
    # 9. GitHub Activity Score (Group C)
    gh_scores = df["signal_github_activity_score"].fillna(-1.0).values
    gh_feat = np.zeros_like(gh_scores, dtype=float)
    gh_feat[gh_scores == -1.0] = 0.3 # Neutral
    gh_feat[gh_scores >= 0.0] = gh_scores[gh_scores >= 0.0] / 100.0
    df["feat_github_activity"] = gh_feat
    
    # 10. Recruiter Demand (Group C)
    saved = df["signal_saved_by_recruiters_30d"].fillna(0).values
    df["feat_recruiter_demand"] = saved / (saved + 10.0)
    
    # 11. Location Fit (Group D)
    locations = df["profile_location"].fillna("").str.lower().values
    countries = df["profile_country"].fillna("").str.lower().values
    loc_scores = []
    for loc, country in zip(locations, countries):
        # Check if country is outside India
        if country and country != "india" and country != "in":
            loc_scores.append(0.3)
            continue
        # Primary target hubs
        if any(x in loc for x in ["noida", "pune", "delhi", "gurgaon", "ncr", "mumbai", "hyderabad", "bangalore", "bengaluru"]):
            loc_scores.append(1.0)
        else:
            loc_scores.append(0.7) # India other
    df["feat_location_fit"] = loc_scores
    
    # 12. Relocation Willingness (Group D)
    reloc = df["signal_willing_to_relocate"].values
    # If already in Pune or Noida, relocation is 1.0
    willing_scores = []
    for loc, r in zip(locations, reloc):
        if any(x in loc for x in ["pune", "noida", "delhi", "gurgaon", "ncr"]):
            willing_scores.append(1.0)
        else:
            willing_scores.append(1.0 if r else 0.5)
    df["feat_relocation_willingness"] = willing_scores
    
    # 13. Work Mode Match (Group D)
    mode = df["signal_preferred_work_mode"].fillna("flexible").values
    mode_scores = np.zeros_like(mode, dtype=float)
    mode_scores[mode == "hybrid"] = 1.0
    mode_scores[mode == "flexible"] = 1.0
    mode_scores[mode == "remote"] = 0.7
    mode_scores[mode == "onsite"] = 0.5
    df["feat_work_mode_match"] = mode_scores

    # 13. Salary Fit (Group D)
    sal_mins = []
    for val in df["signal_expected_salary_range_inr_lpa"].values:
        if isinstance(val, dict):
            sal_mins.append(val.get("min", 25.0))
        else:
            sal_mins.append(25.0)
    sal_mins = np.array(sal_mins, dtype=float)
    # Score: 1 - |sal_min - 25| / 25, clamped to [0, 1]
    df["feat_salary_fit"] = np.clip(1.0 - np.abs(sal_mins - 25.0) / 25.0, 0.0, 1.0)
    
    # 14. Anti-Stuffer Penalties (Group E)
    skill_counts = df["skills"].apply(len).values
    skill_count_penalties = np.zeros_like(skill_counts, dtype=float)
    # Penalty if skill count > 15
    skill_count_penalties[skill_counts > 15] = np.minimum(1.0, (skill_counts[skill_counts > 15] - 15) / 15.0)
    df["feat_skill_count_penalty"] = skill_count_penalties
    
    keyword_densities = []
    for idx, row in df.iterrows():
        summary = row.get("profile_summary", "")
        if not summary or not isinstance(summary, str):
            keyword_densities.append(0.0)
            continue
        word_count = len(summary.split())
        if word_count == 0:
            keyword_densities.append(0.0)
            continue
        # Use precompiled regex pattern to match keywords with word boundaries
        keyword_count = len(KEYWORD_PATTERN.findall(summary))
        ratio = keyword_count / word_count
        # Clamped penalty score
        keyword_densities.append(min(1.0, ratio / 0.15))
    df["feat_keyword_density_penalty"] = keyword_densities

    # 15. Jumpiness Penalty (Group E)
    # Ratio of number of roles to years of experience.
    # High number of roles in short time indicates job hopping.
    roles_count = df["career_history"].apply(len).values
    exp_years = df["profile_years_of_experience"].fillna(1.0).values
    exp_years = np.maximum(exp_years, 1.0) # avoid division by zero
    jumpy_ratio = roles_count / exp_years
    # Penalty: if ratio > 0.8 (e.g. 4 jobs in 3 years), scale penalty
    df["feat_jumpiness_penalty"] = np.clip((jumpy_ratio - 0.5) / 0.5, 0.0, 1.0)

    # 16. Proficiency Inflation Penalty (Group E)
    inflation_penalties = []
    for idx, row in df.iterrows():
        skills = row.get("skills", [])
        if not skills:
            inflation_penalties.append(0.0)
            continue
        prof_scores = []
        durations = []
        for s in skills:
            prof = s.get("proficiency", "beginner")
            prof_scores.append(PROFICIENCY_MULTIPLIERS.get(prof, 0.25))
            durations.append(s.get("duration_months", 0))
        avg_prof = sum(prof_scores) / len(prof_scores)
        avg_dur = sum(durations) / len(durations)
        # If avg prof is expert/advanced (> 0.7) and avg duration is under 12 months
        if avg_prof > 0.7 and avg_dur < 12.0:
            inflation_penalties.append(0.5)
        else:
            inflation_penalties.append(0.0)
    df["feat_proficiency_inflation_penalty"] = inflation_penalties
    
    return df
