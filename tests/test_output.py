import pytest
import pandas as pd
import tempfile
import os
from src.output import write_and_validate_csv

def test_write_and_validate_csv():
    # 1. Create a dummy dataframe with exactly 100 rows
    data = []
    for i in range(1, 101):
        data.append({
            "candidate_id": f"CAND_{i:07d}",
            "rank": i,
            "score": 1.0 - (i / 200.0),
            "reasoning": f"Candidate ranked at {i} with score {1.0 - (i/200.0):.4f}, with some, comma and \"quotes\" to test escaping."
        })
        
    df = pd.DataFrame(data)
    
    # 2. Use a temporary file for output
    with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".csv") as temp_csv:
        temp_csv_path = temp_csv.name
        
    # Get path of validator script
    workspace_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Locate the validator script
    validator_path = None
    for root, dirs, files in os.walk(workspace_dir):
        if "validate_submission.py" in files:
            validator_path = os.path.join(root, "validate_submission.py")
            break
            
    try:
        # Write and validate
        success = write_and_validate_csv(df, temp_csv_path, validator_path)
        assert success == True
        
        # Read it back and verify it matches
        df_back = pd.read_csv(temp_csv_path)
        assert len(df_back) == 100
        assert list(df_back.columns) == ["candidate_id", "rank", "score", "reasoning"]
        assert df_back.loc[0, "candidate_id"] == "CAND_0000001"
        assert df_back.loc[0, "rank"] == 1
        assert f"{df_back.loc[0, 'score']:.4f}" == "0.9950"
        assert 'some, comma and "quotes"' in df_back.loc[0, "reasoning"]
    finally:
        if os.path.exists(temp_csv_path):
            os.unlink(temp_csv_path)
