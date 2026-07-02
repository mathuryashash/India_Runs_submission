# Intelligent Candidate Ranking System — Redrob Hackathon

This repository contains the source code for the **Intelligent Candidate Ranking System** developed for the Redrob Hackathon. It selects and ranks the top 100 candidate profiles from a pool of 100,000 candidates against the **Senior AI Engineer — Founding Team** job description.

The pipeline is designed to be high-performance, deterministic, memory-efficient ($\le 16$ GB RAM), and fast ($\le 20$ seconds wall-clock runtime), fully complying with all Stage 3 compute constraints (CPU-only, no-network, and zero honeypots ranked).

---

## ⚡ Quick Start: Reproducing Submission

### 1. Installation
Install all dependencies listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 2. Pre-computation (Offline Step)
*Note: This is an offline precompute step to compute sentence embeddings for 100K candidates using `all-MiniLM-L6-v2`. This generates a JSON mapping at `data/candidate_embeddings.json` (keyed by candidate ID) which is loaded instantly during ranking.*
```bash
python precompute/embedding_feature.py --candidates ./candidates.jsonl --jd ./job_description.txt --out ./data
```

### 3. Run Candidate Ranking (Main Pipeline)
This command runs the main pipeline to score, rank, and generate custom, fact-based justifications for the top 100 candidates. It runs end-to-end in **under 20 seconds** on CPU.
```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

The script automatically runs the official validator `validate_submission.py` on the output CSV upon completion.

---

## 🏗️ Architecture Design & Methodology

The ranking system is structured as a rule-based pipeline enhanced with precomputed semantic similarities:

```mermaid
graph TD
    A[candidates.jsonl] --> B[loader.py]
    B --> C[honeypots.py]
    C -->|Exclude flagged| D[features.py]
    D -->|Compute heuristcs| E[scoring.py]
    E -->|Combine features| F[reasoning.py]
    F -->|Generate justifications| G[output.py]
    G -->|Run validator| H[submission.csv]
```

### 1. Memory-Safe Data Streaming (`src/loader.py`)
* Stream-reads candidate data line-by-line using `json.loads` to maintain low memory usage ($\le 1$ GB).
* Flattens nested JSON profiles (career history, skills, signals, certifications, assessments) into flat pandas DataFrames.
* **Format Agnostic:** Automatically detects and supports both standard JSON arrays (like `sample_candidates.json`) and JSONL streaming formats.

### 2. Adversarial Honeypot Filtering (`src/honeypots.py`)
To prevent naive keyword matching from polluting the top 100 ranking, we implement three strict logical checks that filter out the **106 honeypots** in the dataset:
* **Experience Mismatch:** Flagged if the calculated experience from career history sum differs from reported years of experience by $> 1.5$ years.
* **Skill Zero Duration:** Flagged if non-beginner skills have exactly `duration_months == 0`.
* **Assessment Mismatch:** Flagged if a platform skill assessment score exists for a skill not listed on the candidate's profile.

*Note: We do NOT filter for "Salary Inversions" (`expected_min > expected_max`) as this is a common synthetic generator artifact affecting 18.8% of the dataset, rather than a decoy honeypot.*

### 3. Trajectory-Based Company Classification
We created a mapping of all **63 distinct companies** present in the dataset. Since the JD explicitly deprioritizes candidates whose entire careers have been spent in IT Services/Consulting, a severe **0.1x multiplier penalty** is applied to candidates with 0.0 product career history, pushing them down the ranks.

### 4. Vectorized Feature Scoring (`src/scoring.py` & `src/features.py`)
Scoring weights are divided into 5 groups (total weight = 100%):
* **Group A: Title & Career Relevance (35%)**
  * Fuzzy title matching using `rapidfuzz` (focusing on "Senior AI Engineer", "ML Engineer", etc.).
  * Product-company tenure ratio.
  * Experience years fit (optimal range: 5 to 9 years).
  * Cosine similarity of sentence embeddings.
* **Group B: Skills Depth (30%)**
  * JD skill overlap count.
  * Duration & proficiency weighted skill depth.
  * Verified assessment scores.
  * Endorsements trust factor.
* **Group C: Behavioral Signals (20%)**
  * Engagement recency (exponential decay half-life of 45 days).
  * Recruiter response rate & open-to-work flag.
  * Notice period scores (higher score for immediate joiners).
  * GitHub activity & recruiter demand (saved counts).
* **Group D: Location & Logistics (10%)**
  * Target hub location match (Pune, Noida, Delhi, Mumbai, Hyderabad, Bangalore).
  * Relocation willingness.
  * Hybrid preferred work mode match.
* **Group E: Anti-Stuffer Penalties (-5% Weight / -15% Max Score impact)**
  * Penalizes profiles with too many skills without depth.
  * Summary keyword density ratio (anti-keyword stuffing).

### 5. Deterministic Tie-Breaking
Ties in scores are broken lexicographically by `candidate_id` ascending to ensure rank determinism.

### 6. Custom Fact-Based Reasoning (`src/reasoning.py`)
We trace individual candidate features to generate 1-2 sentence justifications that:
* Reference specific years of experience, current titles, and target hub cities.
* Mention top employers and specific relevant skills.
* Candidly acknowledge concerns (such as notice periods or relocation needs).
* Rotate through 5 templates to guarantee variety.
* Enforce tone-rank consistency (positive framing for top 10; balanced/negative-dominant framing for lower ranks).
* Escape double quotes to guarantee CSV structure compliance.

---

## 🧪 Unit Testing
Verify the pipeline code using pytest:
```bash
python -m pytest tests/
```
All unit tests are verified and passing:
* `test_loader.py` - streaming loader and flattening logic.
* `test_honeypots.py` - honeypot checks and blacklist validation.
* `test_features.py` - feature extraction logic.
* `test_scoring.py` - weighted scoring and tie-breaking.
* `test_reasoning.py` - reasoning generator templates and quote escaping.
* `test_output.py` - CSV writer and validation.
