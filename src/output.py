import os
import csv
import logging
import subprocess
import sys

logger = logging.getLogger(__name__)

def write_and_validate_csv(top_100_df, output_path, validator_script_path=None):
    """
    Writes the top 100 dataframe to a CSV and runs the validation script.
    
    Parameters:
    - top_100_df: pandas.DataFrame containing columns: candidate_id, rank, score, reasoning
    - output_path: path to write the output CSV
    - validator_script_path: path to the validate_submission.py script
    """
    # 1. Format the score to 4 decimal places and keep required columns
    output_df = top_100_df[["candidate_id", "rank", "score", "reasoning"]].copy()
    output_df["score"] = output_df["score"].apply(lambda x: f"{float(x):.4f}")
    output_df["rank"] = output_df["rank"].astype(int)
    
    # 2. Write to CSV with proper quoting
    logger.info(f"Writing final ranking to {output_path}...")
    
    # Ensure directory exists
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        
    # Write using standard python csv module or pandas to ensure format
    output_df.to_csv(output_path, index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8")
    
    # 3. Verify format programmatically
    if validator_script_path and os.path.exists(validator_script_path):
        logger.info(f"Running validator: {validator_script_path} on {output_path}...")
        try:
            res = subprocess.run(
                [sys.executable, validator_script_path, output_path],
                capture_output=True,
                text=True,
                check=False
            )
            if res.returncode == 0:
                logger.info("Validation passed successfully: " + res.stdout.strip())
                return True
            else:
                logger.error("Validation failed:\n" + res.stdout.strip() + "\n" + res.stderr.strip())
                return False
        except Exception as e:
            logger.error(f"Error executing validator script: {e}")
            return False
    else:
        logger.warning("Validator script not found or not specified. Skipping programmatic verification.")
        # Perform basic checks ourselves
        if len(output_df) != 100:
            logger.error(f"DataFrame must have exactly 100 rows, got {len(output_df)}")
            return False
        return True
