import json
import re
import pandas as pd
import logging

logger = logging.getLogger(__name__)
CANDIDATE_ID_PATTERN = re.compile(r"^CAND_[0-9]{7}$")

def flatten_candidate(candidate):
    """
    Flattens nested candidate profile, career history, education, skills, and signals.
    """
    flat = {}
    cid = candidate.get("candidate_id", "").strip()
    if not cid or not CANDIDATE_ID_PATTERN.match(cid):
        raise ValueError(f"Invalid candidate_id format: '{cid}'")
        
    flat["candidate_id"] = cid
    
    # Flatten profile
    profile = candidate.get("profile", {})
    for k, v in profile.items():
        flat[f"profile_{k}"] = v
        
    # Flatten signals (excluding skill_assessment_scores which is a nested dict)
    signals = candidate.get("redrob_signals", {})
    for k, v in signals.items():
        if k != "skill_assessment_scores":
            flat[f"signal_{k}"] = v
            
    # Keep nested signals/assessments for specific checks
    flat["skill_assessment_scores"] = signals.get("skill_assessment_scores", {})
    
    # Store raw arrays for easy iteration in feature engineering
    flat["skills"] = candidate.get("skills", [])
    flat["career_history"] = candidate.get("career_history", [])
    flat["education"] = candidate.get("education", [])
    flat["certifications"] = candidate.get("certifications", [])
    flat["languages"] = candidate.get("languages", [])
    
    return flat

def load_candidates_stream(file_path):
    """
    Loads candidates from either a JSONL file (streamed line-by-line) or a standard JSON array file.
    """
    flat_candidates = []
    seen_ids = set()
    
    # Check first character to determine if it is a JSON array or JSONL
    is_json_array = False
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    if stripped.startswith("["):
                        is_json_array = True
                    break
    except Exception as e:
        logger.error(f"Error opening file {file_path} for format check: {e}")
        raise e
        
    if is_json_array:
        logger.info(f"Detected JSON array format for {file_path}. Parsing full file...")
        with open(file_path, "r", encoding="utf-8") as f:
            try:
                candidates = json.load(f)
                for candidate in candidates:
                    flat = flatten_candidate(candidate)
                    cid = flat["candidate_id"]
                    if cid in seen_ids:
                        raise ValueError(f"Duplicate candidate_id found: '{cid}'")
                    seen_ids.add(cid)
                    flat_candidates.append(flat)
            except Exception as e:
                logger.error(f"Error parsing JSON array in {file_path}: {e}")
                raise e
    else:
        logger.info(f"Detected JSONL format for {file_path}. Streaming line-by-line...")
        line_num = 0
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line_num += 1
                line_str = line.strip()
                if not line_str:
                    continue
                try:
                    candidate = json.loads(line_str)
                    flat = flatten_candidate(candidate)
                    cid = flat["candidate_id"]
                    if cid in seen_ids:
                        raise ValueError(f"Duplicate candidate_id found: '{cid}'")
                    seen_ids.add(cid)
                    flat_candidates.append(flat)
                except Exception as e:
                    logger.error(f"Error parsing line {line_num} in {file_path}: {e}")
                    raise e
                
    return pd.DataFrame(flat_candidates)

