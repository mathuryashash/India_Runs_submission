import os
import json
import argparse
import time
from sentence_transformers import SentenceTransformer
import numpy as np

def construct_candidate_text(candidate):
    """
    Constructs a descriptive profile text block to embed.
    """
    profile = candidate.get("profile", {})
    title = profile.get("current_title", "")
    summary = profile.get("summary", "")
    skills = ", ".join([s.get("name", "") for s in candidate.get("skills", [])])
    return f"Title: {title}. Summary: {summary[:512]}. Skills: {skills}."

def precompute_embeddings(candidates_path, jd_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. Load Job Description
    print(f"Reading JD from {jd_path}...")
    with open(jd_path, "r", encoding="utf-8") as f:
        jd_text = f.read()
    
    # 2. Load Model
    model_name = "all-MiniLM-L6-v2"
    print(f"Loading embedding model: {model_name}...")
    model = SentenceTransformer(model_name)
    
    # 3. Embed Job Description
    print("Embedding JD...")
    jd_embedding = model.encode(jd_text, convert_to_numpy=True)
    
    # 4. Read Candidates and build text blocks
    print(f"Loading candidates from {candidates_path}...")
    cids = []
    texts = []
    
    with open(candidates_path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if not line_str:
                continue
            c = json.loads(line_str)
            cids.append(c["candidate_id"])
            texts.append(construct_candidate_text(c))
            
    total = len(texts)
    print(f"Loaded {total} candidates. Starting batch encoding...")
    
    # 5. Embed Candidates in Batches
    start_time = time.time()
    embeddings = model.encode(texts, batch_size=128, show_progress_bar=True, convert_to_numpy=True)
    elapsed = time.time() - start_time
    print(f"Encoded {total} candidates in {elapsed:.2f}s ({total/elapsed:.2f} sentences/sec)")
    
    # 6. Compute Cosine Similarity
    print("Computing cosine similarities...")
    # Normalize embeddings
    jd_norm = jd_embedding / np.linalg.norm(jd_embedding)
    cand_norms = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    # Dot product since vectors are normalized
    similarities = np.dot(cand_norms, jd_norm)
    
    # Scale similarities to [0.0, 1.0] range based on actual min/max of this dataset
    sim_min, sim_max = similarities.min(), similarities.max()
    print(f"Raw similarity range: min={sim_min:.4f}, max={sim_max:.4f}")
    if sim_max > sim_min:
        normalized_sims = (similarities - sim_min) / (sim_max - sim_min)
    else:
        normalized_sims = np.zeros_like(similarities)
        
    # 7. Save Map
    out_map = {cid: float(sim) for cid, sim in zip(cids, normalized_sims)}
    out_path = os.path.join(out_dir, "candidate_embeddings.json")
    print(f"Saving lookup map to {out_path}...")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_map, f, indent=2)
    print("Pre-computation completed successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--jd", required=True, help="Path to job_description.txt")
    parser.add_argument("--out", required=True, help="Output directory")
    args = parser.parse_args()
    
    precompute_embeddings(args.candidates, args.jd, args.out)
