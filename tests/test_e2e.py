import os
import sys
import subprocess
import tempfile
import json
import pytest

def find_file(filename, start_dir):
    for root, dirs, files in os.walk(start_dir):
        if filename in files:
            return os.path.join(root, filename)
    return None

def test_e2e_ranking_pipeline():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 1. Locate candidates and validator files
    candidates_path = find_file("sample_candidates.json", project_root)
    validator_path = find_file("validate_submission.py", project_root)
    embeddings_path = find_file("candidate_embeddings.json", project_root)
    
    assert candidates_path is not None, "sample_candidates.json not found"
    assert validator_path is not None, "validate_submission.py not found"
    assert embeddings_path is not None, "candidate_embeddings.json not found"
    
    # 2. Load 50 sample candidates and duplicate to exactly 100 candidates with unique IDs
    with open(candidates_path, "r", encoding="utf-8") as f:
        samples = json.load(f)
    
    # Ensure we have exactly 100 candidates
    duplicated_candidates = []
    for i in range(100):
        # reuse index modulo len(samples)
        candidate = json.loads(json.dumps(samples[i % len(samples)]))
        # Assign a unique CAND_xxxxxxx ID
        candidate["candidate_id"] = f"CAND_9000{i:03d}"
        duplicated_candidates.append(candidate)
        
    with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".json", encoding="utf-8") as temp_candidates:
        json.dump(duplicated_candidates, temp_candidates)
        temp_candidates_path = temp_candidates.name
        
    with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".csv") as temp_out:
        temp_out_path = temp_out.name
        
    try:
        cmd = [
            sys.executable,
            "rank.py",
            "--candidates", temp_candidates_path,
            "--precompute-path", embeddings_path,
            "--out", temp_out_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=project_root)
        
        # Verify run succeeded
        assert result.returncode == 0, f"rank.py failed with stderr: {result.stderr}\nstdout: {result.stdout}"
        
        # 3. Import validator function and check
        validator_dir = os.path.dirname(validator_path)
        if validator_dir not in sys.path:
            sys.path.append(validator_dir)
            
        from validate_submission import validate_submission
        
        errors = validate_submission(temp_out_path)
        assert len(errors) == 0, f"Submission CSV validation failed with errors: {errors}"
        
    finally:
        if os.path.exists(temp_candidates_path):
            os.unlink(temp_candidates_path)
        if os.path.exists(temp_out_path):
            os.unlink(temp_out_path)
