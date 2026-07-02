import logging

logger = logging.getLogger(__name__)

def check_is_honeypot(candidate_row, check_salary_inversion=False):
    """
    Returns True if the candidate matches any of the logically impossible honeypot rules.
    """
    history = candidate_row.get("career_history", [])
    skills = candidate_row.get("skills", [])
    assessments = candidate_row.get("skill_assessment_scores", {})
    reported_exp = candidate_row.get("profile_years_of_experience", 0.0)
    
    # 1. Experience Mismatch Rule
    total_months = sum(job.get("duration_months", 0) for job in history)
    calculated_exp = total_months / 12.0
    if abs(calculated_exp - reported_exp) > 1.5:
        return True, f"experience_mismatch: reported={reported_exp}, calculated={calculated_exp:.2f}"
        
    # 2. Skill Zero Duration Rule
    for s in skills:
        dur = s.get("duration_months", 0)
        prof = s.get("proficiency")
        if dur == 0 and prof in ["intermediate", "advanced", "expert"]:
            return True, f"skill_zero_duration: skill={s.get('name')}, proficiency={prof}"
            
    # 3. Assessment Skill Mismatch Rule
    skill_names = {s.get("name") for s in skills}
    for assess_skill in assessments:
        if assess_skill not in skill_names:
            return True, f"assessment_mismatch: assessed_skill={assess_skill}"
            
    # 4. Salary Inversion Rule (Optional)
    if check_salary_inversion:
        expected_salary = candidate_row.get("signal_expected_salary_range_inr_lpa")
        if not expected_salary and "redrob_signals" in candidate_row:
            expected_salary = candidate_row["redrob_signals"].get("expected_salary_range_inr_lpa")
            
        if expected_salary and isinstance(expected_salary, dict):
            s_min = expected_salary.get("min")
            s_max = expected_salary.get("max")
            if s_min is not None and s_max is not None and s_min > s_max:
                return True, f"salary_inversion: min={s_min} > max={s_max}"
            
    return False, ""

def flag_honeypots(df, blacklist_ids=None, check_salary_inversion=False):
    """
    Adds is_blacklisted, is_rule_honeypot, is_honeypot, and honeypot_reason columns.
    
    Parameters:
    - df: pandas.DataFrame of candidates
    - blacklist_ids: set of candidate IDs from official blacklist_honeypots.json
    - check_salary_inversion: bool, whether to run the optional salary inversion check
    """
    df = df.copy()
    
    if blacklist_ids is None:
        blacklist_ids = set()
        
    is_blacklisted_list = []
    is_rule_list = []
    reason_list = []
    
    for idx, row in df.iterrows():
        cid = row["candidate_id"]
        is_bl = cid in blacklist_ids
        is_bl_list_val = True if is_bl else False
        is_blacklisted_list.append(is_bl_list_val)
        
        is_rule, reason = check_is_honeypot(row, check_salary_inversion=check_salary_inversion)
        is_rule_list.append(is_rule)
        
        if is_bl:
            bl_reason = f"blacklist_match"
            if reason:
                bl_reason += f" & {reason}"
            reason_list.append(bl_reason)
        else:
            reason_list.append(reason)
            
    df["is_blacklisted"] = is_blacklisted_list
    df["is_rule_honeypot"] = is_rule_list
    df["is_honeypot"] = df["is_blacklisted"] | df["is_rule_honeypot"]
    df["honeypot_reason"] = reason_list
    
    bl_count = df["is_blacklisted"].sum()
    rule_count = df["is_rule_honeypot"].sum()
    total_count = df["is_honeypot"].sum()
    
    logger.info(f"Honeypot flagging: {bl_count} blacklisted, {rule_count} heuristically flagged. Total unique flagged: {total_count}")
    return df
