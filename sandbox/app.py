import streamlit as st
import pandas as pd
import json
import os
import sys
import io
import time

# Add project root to sys.path so we can import src
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from src.loader import load_candidates_stream
from src.honeypots import flag_honeypots
from src.features import extract_features
from src.scoring import populate_embedding_similarity, score_and_rank_candidates
from src.reasoning import generate_reasoning_for_all

# Page configuration
st.set_page_config(
    page_title="Redrob Ranker Sandbox — Mathur Sahab",
    page_icon="🎯",
    layout="wide"
)

# Custom premium styling
st.markdown("""
    <style>
    .main {
        background-color: #0f172a;
        color: #f8fafc;
    }
    .stButton>button {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);
    }
    h1, h2, h3 {
        color: #e2e8f0 !important;
        font-family: 'Outfit', 'Inter', sans-serif;
    }
    .card {
        background-color: #1e293b;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 20px;
        border: 1px solid #334155;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #818cf8;
    }
    </style>
""", unsafe_allowed_html=True)

st.title("🎯 Redrob AI Candidate Ranker Sandbox")
st.markdown("Developed by **Team Mathur Sahab**. An interactive tool to stream, filter, feature-engineer, score, and justify candidate fits.")

# Helpers to find files
def find_jd_file():
    for root, dirs, files in os.walk(project_root):
        if "job_description.txt" in files:
            return os.path.join(root, "job_description.txt")
    return None

def find_blacklist_file(search_dirs=None):
    if search_dirs is None:
        search_dirs = []
    
    # Check search dirs
    for s_dir in search_dirs:
        if s_dir and os.path.exists(s_dir):
            for root, dirs, files in os.walk(s_dir):
                if "blacklist_honeypots.json" in files:
                    return os.path.join(root, "blacklist_honeypots.json")
                    
    # Standard walk project root
    for root, dirs, files in os.walk(project_root):
        if "blacklist_honeypots.json" in files:
            return os.path.join(root, "blacklist_honeypots.json")
            
    # Check current directory
    for root, dirs, files in os.walk(os.getcwd()):
        if "blacklist_honeypots.json" in files:
            return os.path.join(root, "blacklist_honeypots.json")
            
    return None

jd_path = find_jd_file()
default_jd = ""
if jd_path and os.path.exists(jd_path):
    with open(jd_path, "r", encoding="utf-8") as f:
        default_jd = f.read()

blacklist_path = find_blacklist_file()
blacklist_ids = set()
if blacklist_path and os.path.exists(blacklist_path):
    try:
        with open(blacklist_path, "r", encoding="utf-8") as f:
            bl_data = json.load(f)
            blacklist_ids = set(bl_data.keys())
    except:
        pass

# Sidebar: Configuration
st.sidebar.header("🔧 Pipeline Settings")
precompute_embeddings_file = os.path.join(project_root, "data", "candidate_embeddings.json")
has_precompute = os.path.exists(precompute_embeddings_file)

if has_precompute:
    st.sidebar.success("✅ Precomputed embeddings file found.")
else:
    st.sidebar.warning("⚠️ Precomputed embeddings file not found. Embedding similarity will default to neutral (0.5).")

st.sidebar.markdown("""
### Scoring Weights
* **Title Relevance:** 35%
* **Skills Depth:** 30%
* **Behavioral:** 20%
* **Logistics/Location:** 10%
* **Anti-Stuffer:** 5%
""")

# Main Layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📝 Job Description")
    jd_text = st.text_area("Edit Job Description for semantic matching:", default_jd, height=350)
    
with col2:
    st.subheader("📤 Candidate Input")
    uploaded_file = st.file_uploader("Upload candidates file (JSON array or JSONL format):", type=["json", "jsonl"])
    
    st.markdown("---")
    st.markdown("##### Or use a sample file from the challenge:")
    sample_file_path = None
    for root, dirs, files in os.walk(project_root):
        if "sample_candidates.json" in files:
            sample_file_path = os.path.join(root, "sample_candidates.json")
            break
            
    use_sample = False
    if sample_file_path:
        if st.button("Load 50 Sample Candidates"):
            use_sample = True
    else:
        st.info("Sample candidates file not found in workspace.")

# Execute Pipeline
candidates_data_path = None
if uploaded_file is not None:
    # Save uploaded file to a temporary location
    temp_dir = os.path.join(project_root, "data", "temp")
    os.makedirs(temp_dir, exist_ok=True)
    temp_file_path = os.path.join(temp_dir, uploaded_file.name)
    with open(temp_file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    candidates_data_path = temp_file_path
elif use_sample and sample_file_path:
    candidates_data_path = sample_file_path

if candidates_data_path:
    st.markdown("### ⚡ Pipeline Execution Logs")
    log_area = st.empty()
    
    progress_bar = st.progress(0)
    
    # Run pipeline steps with visual feedback
    with st.spinner("Executing ranking pipeline..."):
        t_start = time.time()
        
        # Write temp JD if changed
        temp_jd_path = os.path.join(project_root, "data", "temp_jd.txt")
        os.makedirs(os.path.dirname(temp_jd_path), exist_ok=True)
        with open(temp_jd_path, "w", encoding="utf-8") as f:
            f.write(jd_text)
            
        # Step 1: Load
        log_area.text("Stage 1: Streaming and loading candidates...")
        df = load_candidates_stream(candidates_data_path)
        progress_bar.progress(15)
        
        # Step 2: Honeypot check
        log_area.text("Stage 2: Flagging honeypot profiles...")
        cand_dir = os.path.dirname(candidates_data_path) if candidates_data_path else None
        bl_path = find_blacklist_file([cand_dir])
        bl_ids = set()
        if bl_path and os.path.exists(bl_path):
            try:
                with open(bl_path, "r", encoding="utf-8") as f:
                    bl_data = json.load(f)
                    bl_ids = set(bl_data.keys())
            except:
                pass
        df = flag_honeypots(df, bl_ids)
        honeypots_found = df["is_honeypot"].sum()
        progress_bar.progress(35)
        
        # Step 3: Features
        log_area.text("Stage 3: Computing vectorized profile features...")
        df = extract_features(df)
        progress_bar.progress(55)
        
        # Step 4: Embeddings
        log_area.text("Stage 4: Populating embedding similarity...")
        df = populate_embedding_similarity(df, precompute_embeddings_file, temp_jd_path)
        progress_bar.progress(75)
        
        # Step 5: Scoring and sorting
        log_area.text("Stage 5: Calculating final scores...")
        top_ranked = score_and_rank_candidates(df)
        progress_bar.progress(90)
        
        # Step 6: Reasoning
        log_area.text("Stage 6: Generating custom justifications...")
        top_ranked = generate_reasoning_for_all(top_ranked)
        progress_bar.progress(100)
        
        t_end = time.time()
        log_area.success(f"Pipeline completed successfully in {t_end - t_start:.2f} seconds!")
        
    # Metrics row
    st.markdown("### 📊 Pipeline Summary")
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.markdown(f"<div class='card'><div class='metric-value'>{len(df)}</div><div>Total Candidates Loaded</div></div>", unsafe_allowed_html=True)
    with m_col2:
        st.markdown(f"<div class='card'><div class='metric-value'>{honeypots_found}</div><div>Honeypots Blocked</div></div>", unsafe_allowed_html=True)
    with m_col3:
        st.markdown(f"<div class='card'><div class='metric-value'>{len(top_ranked)}</div><div>Candidates Ranked</div></div>", unsafe_allowed_html=True)
    with m_col4:
        st.markdown(f"<div class='card'><div class='metric-value'>{t_end - t_start:.2f}s</div><div>Pipeline Runtime</div></div>", unsafe_allowed_html=True)
        
    # Display Results
    st.markdown("### 🏆 Top Ranked Candidates")
    
    display_df = top_ranked[["rank", "candidate_id", "score", "profile_current_title", "profile_years_of_experience", "profile_current_company", "reasoning"]].copy()
    display_df.columns = ["Rank", "Candidate ID", "Score", "Current Title", "Years Exp", "Current Company", "Reasoning Justification"]
    
    st.dataframe(display_df, use_container_width=True)
    
    # Download Submission CSV
    csv_data = top_ranked[["candidate_id", "rank", "score", "reasoning"]].copy()
    csv_data["score"] = csv_data["score"].apply(lambda x: f"{float(x):.4f}")
    
    csv_buffer = io.StringIO()
    csv_data.to_csv(csv_buffer, index=False)
    
    st.download_button(
        label="📥 Download Submission CSV",
        data=csv_buffer.getvalue(),
        file_name="submission_sample.csv",
        mime="text/csv"
    )
    
    # Cleanup temp upload file if created
    if uploaded_file is not None and os.path.exists(candidates_data_path):
        try:
            os.unlink(candidates_data_path)
            os.unlink(temp_jd_path)
        except:
            pass
