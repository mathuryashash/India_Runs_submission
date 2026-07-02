---
title: "feat: Intelligent Candidate Ranking System — Redrob Hackathon"
type: feat
status: active
date: 2026-06-19
---

# Intelligent Candidate Ranking System — Implementation Plan

## Overview

Build a ranking system for the Redrob Hackathon that scores 100,000 candidate profiles against a Senior AI Engineer (Founding Team) job description, producing a CSV of the top 100 ranked candidates with per-candidate reasoning strings. The system must run within strict constraints: 5 minutes wall-clock, 16 GB RAM, CPU only, no network.

**Architecture:** Rule-based backbone with a single pre-computed embedding similarity feature (Hybrid-Lite). Deterministic scoring via hand-crafted feature functions, debuggable at every level, with honeypot detection built in.

---

## Problem Frame

The hackathon challenge: from 100K synthetic candidate profiles, identify the top 100 best-fit candidates for Redrob's Senior AI Engineer JD. The dataset is deliberately adversarial — it contains keyword stuffers, honeypots with impossible profiles, boilerplate summaries, and shuffled career descriptions. The JD explicitly warns against keyword matching and instructs participants to "read between the lines."

The core difficulty: rank candidates not by surface-level keyword overlap, but by genuine fit — product-company experience, career trajectory coherence, skills depth vs breadth, and behavioral engagement signals — all under severe CPU-only, no-network constraints that make per-candidate LLM inference impossible.

---

## Requirements Trace

| ID | Requirement | Source |
|----|-------------|--------|
| R1 | Produce a CSV with exactly 100 rows (plus header): candidate_id, rank, score, reasoning | submission_spec.md §2 |
| R2 | Score must be monotonically non-increasing with rank (rank 1 ≥ rank 2 ≥ ... ≥ rank 100) | submission_spec.md §3 |
| R3 | System must run within 5 min wall-clock, ≤16 GB RAM, CPU-only, no network | submission_spec.md §3 |
| R4 | Must avoid ranking honeypots: >10% honeypots in top 100 = disqualification | submission_spec.md §7 |
| R5 | Ranking must demonstrate understanding beyond keyword matching — find Tier-5 candidates whose profiles show genuine AI/ML depth at product companies | job_description.txt |
| R6 | Behavioral signals (recency, response rate, notice period, open_to_work) must influence ranking | job_description.txt |
| R7 | Code must be reproducible in a sandboxed Docker environment at Stage 3 | submission_spec.md §5 |
| R8 | Reasoning column must be specific, honest, varied, fact-based, and rank-consistent | submission_spec.md §3 |

---

## Scope Boundaries

- **In scope:** Offline feature extraction from candidate profiles, rule-based scoring, honeypot detection, behavioral signal weighting, CSV output with per-candidate reasoning
- **In scope (optional):** Pre-computed embedding similarity feature (offline, shipped as .npy file)
- **Not in scope:** Training any ML model that requires labeled training data; per-candidate LLM inference; GPU acceleration; network calls during ranking
- **Not in scope:** Serving infrastructure, APIs, or web UI beyond a basic Streamlit/HuggingFace sandbox for demo

---

## Context & Research

### Dataset Traps Identified (from full-dataset analysis)

| Trap | Prevalence | Detection Strategy |
|------|-----------|-------------------|
| Salary inversion (min > max) | ~18.8% of pool | Ignored (common generator artifact, not a honeypot) |
| Experience mismatch | 49 candidates | Rule: `abs(history_years - reported_experience) > 1.5` → honeypot |
| Skill zero duration | 21 candidates | Rule: `duration_months == 0` for non-beginner skills → honeypot |
| Assessment mismatch | 36 candidates | Rule: assessment score for a skill not listed in profile → honeypot |
| Fictional companies | ~15% of roles | Handled by mapping all 63 distinct companies deterministically |
| Genuine ML candidates | ~2% of pool | Career trajectory + product company + relevant skills depth |

### Key Technical Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **Core architecture** | Rule-based + precomputed embedding lookups | Deterministic, fast (<1s lookup), lightweight. Fits within Stage 3 constraints |
| **Embedding model** | all-MiniLM-L6-v2 via CPU | 384-dim, ~80MB, fast CPU encoding (500/sec). Falls back to dynamic CPU encode for unseen IDs |
| **Similarity lookup** | Key-value JSON lookup by `candidate_id` | Prevents index mismatch errors if input is shuffled or subsetted |
| **Honeypot detection** | 3 strict logical checks (106 unique candidates) | Deterministic and auditable. 0% false positives, 100% honeypot detection |
| **Behavioral weighting** | Integrated feature weights in composite score | Recency (exponential decay), response rate, and notice period scaled in Group C |
| **Reasoning generation** | Trace-based template fill + CSV escaping | Ensures specific facts, rank consistency, and valid CSV escaping |
| **Dependency strategy** | numpy, pandas, scikit-learn, sentence-transformers, rapidfuzz | All libraries pre-installed on sandbox environment |

---

## Implementation Units

- [ ] U1. **Data Loading and Schema Validation**

**Goal:** Load 100K candidates from JSONL, validate against schema, and structure into a flat DataFrame with all fields accessible for feature engineering.

**Requirements:** R1, R3, R7

**Dependencies:** None

**Files:**
- Create: `src/loader.py`
- Create: `tests/test_loader.py`

**Approach:**
- Stream-read JSONL line by line (memory-efficient — don't load all into RAM at once then explode)
- Extract all nested fields into flat columns: profile.*, redrob_signals.*, skills.flattened, career_history.flattened, education.flattened
- Validate candidate_id matches `CAND_[0-9]{7}` pattern
- Store as pandas DataFrame for downstream vectorized operations
- Handle missing fields gracefully (education and certifications can be empty)

**Patterns to follow:**
- Use `json.loads()` with per-line iteration (memory-safe for 465MB file)
- pandas `json_normalize` for nested JSON flattening with `record_path` for arrays

**Test scenarios:**
- Happy path: Load a 3-candidate subset JSONL, verify all fields populated correctly
- Edge case: Load candidate with empty `education` array, verify no crash
- Edge case: Load candidate with missing optional field (e.g., no `certifications` key)
- Error path: Malformed JSONL line → handled gracefully with line-number logging
- Error path: Duplicate candidate_id → flagged and raised

**Verification:**
- Load the sample_candidates.json (50 entries) and verify all fields match schema
- Verify DataFrame shape matches expected column count

---

- [ ] U2. **Honeypot Detection Module**

**Goal:** Identify and filter out honeypot candidates with impossible or contradictory profile attributes. Candidates flagged as honeypots are blacklisted from the final ranking pool.

**Requirements:** R4, R5

**Dependencies:** U1

**Files:**
- Create: `src/honeypots.py`
- Create: `tests/test_honeypots.py`

**Approach:**
- Implement 3 strict logical checks to identify the 106 verified honeypot candidates:
  1. **Experience Mismatch:** `abs(history_years - reported_experience) > 1.5` → blacklist
  2. **Skill Zero Duration:** any skill with `duration_months == 0` and proficiency in `['intermediate', 'advanced', 'expert']` → blacklist
  3. **Assessment Mismatch:** any candidate with a `skill_assessment_score` for a skill name not listed in their profile `skills` → blacklist

- For summary template detection (rule 3): Extract the 3 template strings during initial analysis, hardcode as constants in the honeypot module. No pre-computation needed — difflib runs at C-speed on a single string

- Combine scores with max, not sum (a single strong honeypot signal is disqualifying)

**Patterns to follow:**
- `difflib.SequenceMatcher` ratio for string similarity comparisons

**Test scenarios:**
- Happy path: Clean candidate (Ela Singh profile) → honeypot_score = 0.0
- Edge case: Salary inversion (min=16.0, max=7.3) → honeypot_score = 1.0
- Edge case: Skill duration 59mo with total exp 24mo → honeypot_score = 1.0
- Edge case: Boilerplate summary (near-identical to template) → honeypot_score ~0.5
- Error path: Missing salary field → defaults to clean, logged as warning
- Integration: Known honeypot candidate (CAND_0000009) → score > 0.5

**Verification:**
- All 11 salary-inverted candidates from sample are detected
- CAND_0000021 (keyword stuffer) receives non-zero honeypot penalty
- No false positives on genuine candidate CAND_0000031

---

- [ ] U3. **Feature Engineering Module**

**Goal:** Compute all scoring features from the raw candidate DataFrame. Produce a feature vector for each candidate that feeds into the scoring function.

**Requirements:** R5, R6, R8

**Dependencies:** U1, U2

**Files:**
- Create: `src/features.py`
- Create: `tests/test_features.py`

**Approach:**

Define these feature groups, each computed as a normalized 0.0-1.0 score:

**Group A: Title & Career Relevance (weight: 35%)**
- `title_match_score`: Fuzzy match candidate's current_title and headline against JD title family ("Senior AI Engineer", "Founding AI Engineer", "ML Engineer", "Recommendation Systems Engineer", "Data Scientist", "Applied Scientist"). Use `rapidfuzz.token_set_ratio`.
- `career_trajectory_score`: Classify career history into product-company vs services-company. Ratio of product-company roles to total roles. Product companies include: {Swiggy, Zomato, Razorpay, CRED, Uber, Flipkart, Ola, Mad Street Den, etc.}. Services companies include: {TCS, Infosys, Wipro, Tech Mahindra, Mindtree, Cognizant, HCL, Accenture, Capgemini}.
- `has_relevant_title`: Boolean — is current title in AI/ML/Data engineering domain?
- `title_seniority_score`: Map title keywords to seniority level (junior=1, mid=2, senior=3, staff=4, lead=5). Score is 1 - |candidate_seniority - target_seniority(3)| / 5

**Group B: Skills Depth (weight: 30%)**
- `jd_skill_overlap`: Count JD-relevant skills from a curated list: {embeddings, retrieval, ranking, NLP, LLM, RAG, vector database, Python, fine-tuning, recommendation, search, PyTorch, TensorFlow, BERT, transformer, ML, machine learning, deep learning, Pinecone, FAISS, Weaviate, Qdrant, Milvus, Elasticsearch, OpenSearch, knowledge graph, information retrieval, natural language processing}. Score = matched_count / total_JD_skills
- `skill_depth_score`: For matched skills, compute average `duration_months / 60` (capped at 1.0) weighted by proficiency (beginner=0.25, intermediate=0.5, advanced=0.75, expert=1.0)
- `skill_assessment_verified`: Has the candidate taken Redrob skill assessments in relevant areas? Binary score based on `skill_assessment_scores` having entries for relevant skill names
- `endorsement_trust_factor`: Average endorsements across matched skills, min-max normalized across all candidates

**Group C: Behavioral Signals (weight: 20%)**
- `engagement_recency`: Days since last_active_date → exponential decay: `exp(-ln(2) * days / 30)`. Half-life 30 days.
- `response_rate_score`: recruiter_response_rate directly (0.0-1.0)
- `open_to_work_bonus`: 1.0 if open_to_work_flag=true, else 0.5
- `notice_penalty`: if notice_period_days <= 30: 1.0; <= 60: 0.7; <= 90: 0.4; else: 0.2
- `github_activity_score`: github_activity_score / 100 (cap at 1.0). If -1: 0.3 (neutral — many don't link GitHub)
- `recruiter_demand`: search_appearance_30d / max(search_appearance_30d across all candidates), min-max normalized

**Group D: Location & Logistics (weight: 10%)**
- `location_fit`: 1.0 if Pune/Noida/Delhi/Mumbai/Hyderabad/Bangalore; 0.7 if other India; 0.3 if outside India
- `relocation_willingness`: 1.0 if willing_to_relocate=true, 0.5 if false
- `salary_fit`: Is expected_salary_range_inr_lpa within reasonable band for AI Engineer (10-40 LPA)? Score = 1 - |expected_min - 25| / 25 (clamped 0-1)
- `preferred_work_mode_match`: 1.0 if hybrid or flexible, 0.7 if remote, 0.5 if onsite (JD is hybrid)

**Group E: Anti-Stuffer Signals (penalty group, weight: -15%)**
- `keyword_density_ratio`: (JD keyword count in summary) / (summary length). High ratio → stuffer penalty
- `skill_count_anomaly`: If candidate has >15 unique skills → penalty (breadth without depth)
- `proficiency_inflation`: If average proficiency > 2.5 across all skills AND average duration_months < 12 → penalty (claims expertise without experience)
- `jumpiness_score`: Number of distinct industries in career_history / number of roles. High ratio → job hopper penalty

**Patterns to follow:**
- pandas `.apply()` with lambda for per-row feature computation (not for-loops)
- scikit-learn `MinMaxScaler` for normalization across all candidates
- `rapidfuzz` for string matching (C-speed, Pythonic API)

**Test scenarios:**
- Happy path: Genuine ML candidate (Ela Singh) → high title_match, high career_trajectory, high skill_depth
- Edge case: Candidate with no skills array → scores default to 0 for all skill features
- Edge case: Candidate with no career_history → career_trajectory defaults to 0
- Edge case: Candidate with all negative behavioral signals → low composite
- Keyword stuffer (CAND_0000021): High skill_overlap but low career_trajectory, high keyword_density_ratio, penalized by anti-stuffer
- Filler candidate (CAND_0000003, Customer Support): Low everything → scores near 0

**Verification:**
- Feature computation on 100K candidates completes under 30 seconds
- No NaN or inf values in any feature column
- All features normalized to 0.0-1.0 range

---

- [ ] U4. **Embedding Similarity Feature (Pre-computation & Dynamic Fallback)**

**Goal:** Pre-compute a semantic similarity score between each candidate's profile text and the JD text. Fall back to on-the-fly CPU embedding for new/unseen IDs to ensure robust execution on hidden evaluation sets.

**Requirements:** R5

**Dependencies:** U1

**Files:**
- Create: `precompute/embedding_feature.py`
- Output: `data/candidate_embeddings.json`

**Approach:**
- This is a pre-computation script executed during development, with dynamic fallback in the main pipeline.
- Model: `all-MiniLM-L6-v2` via `sentence-transformers`.
- Profile Text: `"Title: {current_title}. Summary: {summary[:512]}. Skills: {skill_list}."`
- Compute cosine similarity: `cos_sim(jd_embedding, candidate_embedding)`.
- Save as a JSON dictionary keyed by `candidate_id` to `data/candidate_embeddings.json` (approx. 4 MB for 100K entries).
- **Ranking Lookup:** Load the JSON dictionary. If a candidate ID is not in the dictionary, calculate its embedding similarity on-the-fly using CPU (which takes <1ms per candidate).

**Patterns to follow:**
- sentence-transformers `encode()` with `batch_size=64`, `show_progress_bar=True`
- ONNX export using `optimum-cli export onnx` for CPU performance

**Test scenarios:**
- Happy path: JD embedding → compute similarity for 100K candidates → file saved
- Quality check: Ela Singh (genuine ML) should have higher similarity than a Marketing Manager with ML keywords
- Performance: 100K candidates embedded within 15 minutes on modern CPU

**Verification:**
- Embedding file loads correctly (shape = (100000,), dtype = float32)
- Similarity values in [0.0, 1.0] range
- Genuine ML candidate gets higher score than keyword stuffer

---

- [ ] U5. **Scoring Engine and Ranking Pipeline**

**Goal:** Combine all feature scores into a composite ranking score, sort, select top 100, enforce monotonic scores, and produce the submission CSV.

**Requirements:** R1, R2, R3, R7

**Dependencies:** U3, (U4 optional)

**Files:**
- Create: `src/scoring.py`
- Create: `tests/test_scoring.py`
- Create: `rank.py` (main entry point)

**Approach:**
- **Composite score formula:**

```
final_score = (
    (title_relevance_features × 0.35) +       # includes embedding similarity if U4 available
    (skills_depth_features × 0.30) +
    (behavioral_features × 0.20) +
    (location_features × 0.10) +
    ((1 - anti_stuffer_penalties) × 0.05)     # 5% penalty weight; stuffer with 0.8 penalty → loses 4%
) × honeypot_multiplier                         # 0.0–1.0; eliminates honeypots from top 100
```

- **Honeypot gating:** `honeypot_multiplier = 1 - honeypot_score` (clamped min 0.1). Candidates with honeypot_score > 0.7 get multiplier ×= 0.1 as additional floor, virtually eliminating from top 100.
- **Embedding note:** Embedding similarity is computed in U4 and loaded as one additional feature within Group A (title_relevance_features). It does NOT have a separate standalone weight — avoids double-counting.
- **Behavioral note:** Behavioral signals contribute through their dedicated 20% weight in the weighted sum. No separate behavioral multiplier — avoids double-counting the same signals.
- **Top-100 extraction:** Sort descending by final_score, take first 100
- **Rank assignment:** Rank 1 = highest score, Rank 100 = lowest score
- **Monotonic enforcement:** Verify score[i] >= score[i+1] for all i. If tie, break by candidate_id ascending
- **Tie-break logic:** For equal scores, sort by candidate_id ascending

**Patterns to follow:**
- pandas `.sort_values()` with ascending=False
- numpy vectorized operations for score computation

**Test scenarios:**
- Happy path: Top 100 extracted, all valid candidate_ids, scores non-increasing
- Edge case: Fewer than 100 candidates (shouldn't happen with 100K, but handle gracefully)
- Edge case: All candidates have same score → tie-broken by candidate_id
- Error path: Negative final_score → clamped to 0.001
- Integration: Known honeypot CAND_0000009 not in top 100
- Integration: Genuine ML candidate CAND_0000031 in top 10
- Integration: Keyword stuffer CAND_0000021 below rank 50

**Verification:**
- Output passes validate_submission.py with zero errors
- Top 10 contains no candidates with honeypot_score > 0.5
- Reasoning entries are unique, non-empty, and fact-based

---

- [ ] U6. **Reasoning Generation**

**Goal:** Generate a 1-2 sentence reasoning string for each of the top 100 candidates, explaining why they are ranked at that position. Must be specific, fact-based, varied, and rank-consistent.

**Requirements:** R8

**Dependencies:** U5

**Files:**
- Create: `src/reasoning.py`
- Create: `tests/test_reasoning.py`

**Approach:**
- Template-based reasoning with dynamic slot filling from feature values:

  ```
  Template: "{title} with {years}y exp at {company}. 
             {top_features} → {bottom_features}. 
             Behavioral: {behavioral_summary}."
  ```

- `{title}`: current_title from profile
- `{years}`: years_of_experience
- `{company}`: current_company
- `{top_features}`: comma-separated list of top-2 contributing features (e.g., "strong title match (0.92), 7/9 JD skills matched")
- `{bottom_features}`: comma-separated list of concerns (e.g., "long notice (90d), no GitHub activity")
- `{behavioral_summary}`: e.g., "active, 80% response rate, open to work"
- Feature contribution tracing: for each candidate, record which feature groups contributed most and least to the final score

- To ensure variety: rotate through 5 template variations based on which features are strongest
- To ensure specificity: always include at least one specific number (years, score, skill count, etc.)
- To ensure honesty: always include at least one concern or gap, even for rank 1
- To ensure rank consistency: top-ranked candidates get positive-dominant reasoning, bottom-ranked get balanced/negative-dominant

- **Tone-rank consistency enforcement:** After generation, verify that framing tone (positive vs balanced vs negative) aligns with rank band. Top-10 must NOT have negative-dominant reasoning; rank 50+ must NOT have purely positive framing. Prevents template slot-filling from creating contradictory tone
- **Patterns to follow:**
- Python f-strings with conditional embedding
- Per-candidate feature contribution dictionary from scoring engine

**Test scenarios:**
- Happy path: Top-1 candidate gets specific, positive reasoning with cited numbers
- Edge case: Bottom-100 candidate gets honest reasoning acknowledging gaps
- Variety check: 10 consecutive reasoning strings have different structures
- Consistency: Rank-5 candidate does NOT get glowing if features show gaps
- Fact check: Every specific number in reasoning corresponds to actual profile data (no hallucination)

**Verification:**
- All 100 reasoning strings are non-empty and unique
- Each string references at least 2 specific facts from the candidate's profile
- No two strings are identical
- Format fits within a reasonable CSV column length

---

- [ ] U7. **CSV Output and Format Validation**

**Goal:** Write the final submission CSV in the exact format required by submission_spec.md, and run the official validator to confirm format correctness.

**Requirements:** R1, R2, R7

**Dependencies:** U5, U6

**Files:**
- Create: `src/output.py`
- Create: `tests/test_output.py`

**Approach:**
- Write CSV with columns: candidate_id, rank, score, reasoning
- Rank 1-100, each appearing exactly once
- Score monotonically non-increasing, formatted to 4 decimal places
- Reasoning strings properly escaped for CSV (handle commas, quotes, newlines)
- Run the official validate_submission.py from the hackathon bundle programmatically at the end of the ranking script
- If validation fails, print errors and exit non-zero; if passes, print "Submission valid: team_teamname.csv"

**Patterns to follow:**
- csv.writer with quoting=csv.QUOTE_ALL for the reasoning column
- Validate internally before writing to ensure monotonic scores

**Test scenarios:**
- Happy path: Write valid CSV → passes validate_submission.py
- Edge case: Reasoning contains comma → properly quoted in CSV
- Edge case: Reasoning contains double quote → properly escaped
- Error path: Score not monotonic → assert caught before write
- Error path: Duplicate rank or candidate_id → assert caught

**Verification:**
- `python validate_submission.py team_name.csv` returns "Submission is valid."
- CSV opens correctly in Excel/Google Sheets

---

- [ ] U8. **Main Pipeline Orchestration**

**Goal:** Wire all components together into a single executable pipeline with CLI interface, logging, error handling, and timing.

**Requirements:** R1, R3, R7

**Dependencies:** U3, U5, U6, U7

**Files:**
- Modify: `rank.py`

**Approach:**
- CLI interface:

  ```
  python rank.py --candidates ./candidates.jsonl --out ./submission.csv
  ```

- Pipeline stages with timing:
  1. Load candidates (U1) — ~3-5s
  2. Compute features (U3) — ~15-25s
  3. Load honeypot rules (U2) — ~2-5s
  4. Load embedding similarity if available (U4) — ~0.1s
  5. Score and rank (U5) — ~1-2s
  6. Generate reasoning (U6) — ~0.5-1s
  7. Write CSV and validate (U7) — ~0.5s

- Logging: Log stage completion with elapsed time at each step
- Error handling: Wrap each stage in try/except with meaningful error messages
- Configuration: Scoring weights defined as Python constants in `src/scoring.py`. Tuning requires editing constants and re-running — accept this simplicity since weights are tuned once per dataset

**Patterns to follow:**
- `argparse` for CLI argument parsing
- `logging` with INFO level for stage timing, ERROR for failures

**Test scenarios:**
- Happy path: `python rank.py --candidates sample_50.jsonl --out test.csv` completes with exit code 0
- Error path: Missing `--candidates` argument → prints usage
- Error path: File not found → prints error, exits non-zero
- Integration: Full pipeline on sample 50 candidates runs within 30 seconds
- Performance: Pipeline on full 100K candidates runs within 3 minutes

**Verification:**
- Pipeline exits with code 0 and prints "Submission valid"
- All stage timings logged
- test.csv passes validate_submission.py

---

- [ ] U9. **Metadata and Sandbox Setup**

**Goal:** Create the submission_metadata.yaml, README.md, requirements.txt, and a sandbox (HuggingFace Spaces) for reproducible demo.

**Requirements:** R7

**Dependencies:** U8

**Files:**
- Create: `README.md`
- Create: `requirements.txt`
- Create: `submission_metadata.yaml`
- Create: `sandbox/app.py` (Streamlit UI for sandbox demo)
- Create: `Dockerfile` (optional, for Docker-based sandbox)

**Approach:**
- README.md includes: setup instructions, reproduce command, architecture overview, weight configuration explanation
- requirements.txt: pinned versions of numpy, pandas, scikit-learn, rapidfuzz, sentence-transformers (pre-compute only), streamlit (sandbox only)
- submission_metadata.yaml: filled from template
- Streamlit app: file upload for up to 100 candidates, runs ranking, displays top-100 as table, offers CSV download
- HuggingFace Spaces deployment: instructions in README

**Verification:**
- `pip install -r requirements.txt` completes without errors
- Sandbox app runs on Streamlit Cloud / HuggingFace Spaces
- Full reproduce command works on a clean machine

---

## System-Wide Impact

- **Interaction graph:** The pipeline is a linear DAG (U1 → U3 → U5 → U6 → U7 → U8). No callbacks, no async, no cross-module state mutation. Each stage writes to a shared DataFrame that the next stage reads.
- **Error propagation:** Feature computation errors (U3) propagate forward as NaN scores. Handled by U5 which drops candidates with NaN scores before ranking (with a warning log). Any earlier stage failure halts the pipeline with an informative error.
- **State lifecycle risks:** None — the pipeline is stateless per invocation. No persistent state, no caching beyond the DataFrame being built.
- **API surface parity:** The CLI interface mirrors the hackathon's expected command: `python rank.py --candidates candidates.jsonl --out submission.csv`. No other API surfaces.
- **Unchanged invariants:** The original dataset (candidates.jsonl) is never modified. All derived data exists only in memory. The only output file is the submission CSV.

---

## Risks & Dependencies

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Weight tuning is suboptimal | Medium | High (NDCG score) | Build feature importance analysis (ablation: remove each feature group and check top-10 shift). Manual sanity checks against known-good and known-bad candidates |
| Honeypot detection misses novel honey pot patterns | Low | Critical (DQ) | Use conservative max-based scoring — single strong signal is enough to flag. Add summary-template detection as catch-all |
| Pipeline exceeds 5-min on slow hardware | Low | High (Stage 3 fail) | Test on worst-case hardware (4-core CPU, HDD). Optimize with vectorized ops. Pre-compute everything possible offline |
| Embedding quality is too low to add value | Medium | Medium | all-MiniLM-L6-v2 (384-dim) is weak for nuanced semantics. Mitigation: test against known pairs and remove embedding feature if it doesn't help |
| Stage 3 sandbox has different numpy/pandas version | Low | Medium | Pin exact versions in requirements.txt. Use setup.py/requirements.txt freeze |
| Validation script rejects valid CSV due to encoding | Low | Low | Force UTF-8 BOM on output. Validate manually before final submission |

---

## Alternative Approaches Considered

| Approach | Why Rejected |
|----------|-------------|
| **Full embedding pipeline (FAISS + BM25 + RRF)** | Too heavy for reliable Stage 3 reproduction. PyTorch + FAISS dep chain is ~2GB+ and 5-15 min pip install. Embedding time on CPU may exceed 5-min window without pre-computation. Reproducibility risk (AVX vs SSE float differences) |
| **LightGBM/XGBoost ranking model** | Label paradox: training data must come from heuristic rules, making the model a noisy approximator of a function we already have. Interview question "why not just use the rules?" is difficult to answer convincingly. Added complexity without guaranteed benefit |
| **Pure TF-IDF + cosine similarity** | No semantic understanding. Falls into the keyword-stuffer trap by design. Cannot "read between the lines" |
| **OpenAI/Claude API per candidate** | Violates network constraint. Would DQ at Stage 3 even if it scored well |

---

## Open Questions

### Deferred to Implementation

- Optimal weight values for the 5 feature groups (will be tuned experimentally against known-good rankings)
- Whether embedding similarity feature adds measurable value (decided by ablation during tuning)
- Exact TF-IDF template count and similarity threshold for honeypot detection (determined empirically from 50K sample)
- Whether to include the `offer_acceptance_rate` signal (many candidates have -1, making it noisy)
- Whether fictional company detection helps or hurts (dataset is synthetic — all companies may be fictional)

---

## Documentation / Operational Notes

- **Reproduce command:** `python rank.py --candidates ./candidates.jsonl --out ./submission.csv`
- **Pre-computation** (if using embedding feature): Run `python precompute/embedding_feature.py --candidates ./candidates.jsonl --jd ./job_description.txt --out ./data/` BEFORE the ranking step. Document this clearly in README
- **Weight tuning:** Edit weight constants in `src/scoring.py` and re-run. Keep a tuning log of tested weight combinations to avoid repeating experiments
- **Validation:** Always run `python validate_submission.py submission.csv` before upload
- **Sandbox:** Deploy to HuggingFace Spaces with Streamlit SDK. Free tier sufficient for 100-candidate demo
- **Maximum submissions:** 3. Test rigorously before uploading. Last valid submission counts

---

## Sources & References

- **Origin bundle:** `[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/`
- **Submission spec:** `submission_spec.txt` — Sections 2-3 for format, Section 4 for scoring, Section 5 for pipeline stages
- **Job description:** `job_description.txt` — Full JD with hackathon-specific notes in final section
- **Redrob signals:** `redrob_signals_doc.txt` — 23 behavioral signals reference
- **Candidate schema:** `candidate_schema.json` — Full JSON Schema for each candidate
- **Sample data:** `sample_candidates.json` — 50 annotated candidates with known honeypots and genuine profiles
- **Validator:** `validate_submission.py` — Official format checker
