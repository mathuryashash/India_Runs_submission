import os
import argparse
import time
import logging
import sys
import json
import pandas as pd

# Configure logging to stdout with timestamp and level
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("ranker")

from src.loader import load_candidates_stream
from src.honeypots import flag_honeypots
from src.features import extract_features
from src.scoring import populate_embedding_similarity, score_and_rank_candidates
from src.reasoning import generate_reasoning_for_all
from src.output import write_and_validate_csv

def find_file_in_workspace(filename, search_dirs=None):
    """
    Robustly searches for a file in the workspace or candidate path directory.
    """
    if search_dirs is None:
        search_dirs = []
        
    # Standard places
    search_dirs.append(os.getcwd())
    
    # Try searching recursively in current directory
    for s_dir in search_dirs:
        if not s_dir or not os.path.exists(s_dir):
            continue
        for root, dirs, files in os.walk(s_dir):
            if filename in files:
                return os.path.join(root, filename)
                
    # Fallback to searching the entire drive of workspace if possible
    # but limit to project root
    project_root = os.path.dirname(os.path.abspath(__file__))
    for root, dirs, files in os.walk(project_root):
        if filename in files:
            return os.path.join(root, filename)
            
    return None

def main():
    parser = argparse.ArgumentParser(description="Redrob Hackathon Candidate Ranking System")
    parser.add_argument(
        "--candidates",
        required=True,
        help="Path to candidates.jsonl file"
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output CSV path"
    )
    parser.add_argument(
        "--precompute-path",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "candidate_embeddings.json"),
        help="Path to candidate_embeddings.json precomputed map file"
    )
    parser.add_argument(
        "--embeddings",
        help="Path to candidate_embeddings.json map file (alias for --precompute-path)"
    )
    args = parser.parse_args()
    
    start_time = time.time()
    
    # 1. Resolve paths
    candidates_path = os.path.abspath(args.candidates)
    output_path = os.path.abspath(args.out)
    
    logger.info(f"Starting Intelligent Ranking Pipeline")
    logger.info(f"Candidates file: {candidates_path}")
    logger.info(f"Output destination: {output_path}")
    
    if not os.path.exists(candidates_path):
        logger.error(f"Candidates file not found at: {candidates_path}")
        sys.exit(1)
        
    # Find job_description.txt
    cand_dir = os.path.dirname(candidates_path)
    jd_path = find_file_in_workspace("job_description.txt", [cand_dir])
    if jd_path:
        logger.info(f"Auto-discovered Job Description at: {jd_path}")
    else:
        logger.warning("Could not auto-discover job_description.txt in workspace. Dynamic fallback embeddings might fail if needed.")
        
    # Find validate_submission.py
    validator_path = find_file_in_workspace("validate_submission.py")
    if validator_path:
        logger.info(f"Auto-discovered validator script at: {validator_path}")
    else:
        logger.warning("Could not auto-discover validate_submission.py. Skipping programmatic check.")

    # Find blacklist_honeypots.json
    blacklist_path = find_file_in_workspace("blacklist_honeypots.json", [cand_dir])
    blacklist_ids = set()
    if blacklist_path and os.path.exists(blacklist_path):
        logger.info(f"Auto-discovered Honeypot Blacklist at: {blacklist_path}")
        try:
            with open(blacklist_path, "r", encoding="utf-8") as f:
                bl_data = json.load(f)
                blacklist_ids = set(bl_data.keys())
            logger.info(f"Loaded {len(blacklist_ids)} ground-truth blacklisted honeypots.")
        except Exception as e:
            logger.error(f"Error loading blacklist file: {e}")
    else:
        logger.warning("Could not auto-discover blacklist_honeypots.json in workspace. Skipping blacklist checks.")

    # Resolve precomputed embeddings json file path
    pre_path = args.embeddings if args.embeddings else args.precompute_path
    precompute_path = os.path.abspath(pre_path)
    logger.info(f"Using precomputed embeddings map path: {precompute_path}")
    
    # 2. Stage 1: Load and flatten candidates
    t0 = time.time()
    logger.info("Stage 1: Streaming and flattening candidates...")
    try:
        df = load_candidates_stream(candidates_path)
        logger.info(f"Successfully loaded {len(df)} candidates in {time.time() - t0:.2f} seconds.")
    except Exception as e:
        logger.error(f"Stage 1 failed: {e}")
        sys.exit(1)
        
    # 3. Stage 2: Honeypot detection
    t0 = time.time()
    logger.info("Stage 2: Running honeypot check...")
    try:
        df = flag_honeypots(df, blacklist_ids)
        honeypot_count = df["is_honeypot"].sum()
        bl_count = df["is_blacklisted"].sum()
        rule_count = df["is_rule_honeypot"].sum()
        logger.info(f"Honeypot detection flagged {honeypot_count} profiles ({bl_count} blacklist, {rule_count} rules) in {time.time() - t0:.2f} seconds.")
    except Exception as e:
        logger.error(f"Stage 2 failed: {e}")
        sys.exit(1)
        
    # 4. Stage 3: Feature Engineering
    t0 = time.time()
    logger.info("Stage 3: Computing profile features...")
    try:
        df = extract_features(df)
        logger.info(f"Profile features calculated in {time.time() - t0:.2f} seconds.")
    except Exception as e:
        logger.error(f"Stage 3 failed: {e}")
        sys.exit(1)
        
    # 5. Stage 4: Embedding similarity mapping
    t0 = time.time()
    logger.info("Stage 4: Populating embedding similarities...")
    try:
        df = populate_embedding_similarity(df, precompute_path, jd_path)
        logger.info(f"Embedding similarities populated in {time.time() - t0:.2f} seconds.")
    except Exception as e:
        logger.error(f"Stage 4 failed: {e}")
        sys.exit(1)
        
    # 6. Stage 5: Scoring and Ranking
    t0 = time.time()
    logger.info("Stage 5: Scoring and sorting...")
    try:
        top_100 = score_and_rank_candidates(df)
        logger.info(f"Scored and extracted top 100 in {time.time() - t0:.2f} seconds.")
    except Exception as e:
        logger.error(f"Stage 5 failed: {e}")
        sys.exit(1)
        
    # 7. Stage 6: Reasoning Generation
    t0 = time.time()
    logger.info("Stage 6: Generating justifications...")
    try:
        top_100 = generate_reasoning_for_all(top_100)
        logger.info(f"Justifications generated in {time.time() - t0:.2f} seconds.")
    except Exception as e:
        logger.error(f"Stage 6 failed: {e}")
        sys.exit(1)
        
    # 8. Stage 7: Write output and run validator
    t0 = time.time()
    logger.info("Stage 7: Writing output CSV and verifying format...")
    try:
        success = write_and_validate_csv(top_100, output_path, validator_path)
        if success:
            logger.info("Pipeline completed successfully and submission is validated!")
        else:
            logger.error("Submission file failed format validation checks.")
            sys.exit(1)
    except Exception as e:
        logger.error(f"Stage 7 failed: {e}")
        sys.exit(1)
        
    total_elapsed = time.time() - start_time
    logger.info(f"Total pipeline runtime: {total_elapsed:.2f} seconds ({total_elapsed/60.0:.2f} minutes).")

if __name__ == "__main__":
    main()
