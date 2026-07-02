import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

def fill_presentation():
    # Load template
    template_path = "Idea Submission Template _ Redrob.pptx"
    output_path = "Mathur_Sahab_Submission.pptx"
    
    if not os.path.exists(template_path):
        print(f"Error: {template_path} not found.")
        return
        
    prs = Presentation(template_path)
    
    # Define text formatting helper
    def set_text_formatting(paragraph, text, size_pt=14, bold=False, color_rgb=(240, 240, 240)):
        paragraph.text = text
        paragraph.font.size = Pt(size_pt)
        paragraph.font.bold = bold
        paragraph.font.name = "Inter"
        paragraph.font.color.rgb = RGBColor(*color_rgb)
        paragraph.space_after = Pt(6)

    # -------------------------------------------------------------
    # Slide 0: Title Slide
    # -------------------------------------------------------------
    slide0 = prs.slides[0]
    # Find the shape with text "Team Name :"
    for shape in slide0.shapes:
        if hasattr(shape, "text") and "Team Name :" in shape.text:
            shape.text_frame.text = "Team Name: Mathur Sahab"
            for p in shape.text_frame.paragraphs:
                p.font.size = Pt(20)
                p.font.bold = True
                p.font.name = "Inter"
                p.font.color.rgb = RGBColor(99, 102, 241) # Premium Indigo
        elif hasattr(shape, "text") and "Problem Statement :" in shape.text:
            shape.text_frame.text = "Problem Statement: Intelligent Candidate Discovery & Ranking under strict CPU/memory constraints."
            for p in shape.text_frame.paragraphs:
                p.font.size = Pt(16)
                p.font.name = "Inter"
        elif hasattr(shape, "text") and "Team Leader Name :" in shape.text:
            shape.text_frame.text = "Team Leader Name: Yashash Mathur"
            for p in shape.text_frame.paragraphs:
                p.font.size = Pt(18)
                p.font.bold = True
                p.font.name = "Inter"
                p.font.color.rgb = RGBColor(129, 140, 248)

    # -------------------------------------------------------------
    # Slide 1: Solution Overview
    # -------------------------------------------------------------
    slide1 = prs.slides[1]
    tf1 = slide1.shapes[1].text_frame
    tf1.clear()
    
    p = tf1.paragraphs[0]
    set_text_formatting(p, "Proposed Solution: Hybrid-Lite Ranking Architecture", 18, True, (129, 140, 248))
    
    p = tf1.add_paragraph()
    set_text_formatting(p, "• High-Performance Pipeline: Combines pre-computed sentence embeddings (all-MiniLM-L6-v2) for semantic matching with rule-based scoring and logic filters.", 14)
    
    p = tf1.add_paragraph()
    set_text_formatting(p, "• Adversarial-Proof Gating: Excludes candidates with subtly impossible profiles (honeypots) using a 0.0 / 0.1 multiplier system, guaranteeing 0% honeypot rate.", 14)
    
    p = tf1.add_paragraph()
    set_text_formatting(p, "• Low Resource Footprint: Uses memory-safe data streaming, maintaining RAM usage < 1 GB and executing 100K pool in ~25s on CPU.", 14)
    
    p = tf1.add_paragraph()
    set_text_formatting(p, "\nKey Differentiators:", 16, True, (99, 102, 241))
    
    p = tf1.add_paragraph()
    set_text_formatting(p, "1. Product vs. Services Trajectory: Applies a strict 0.1x score penalty to candidates who spent their entire careers at IT services firms, prioritizing product-company experience.", 14)
    
    p = tf1.add_paragraph()
    set_text_formatting(p, "2. Robust Fallback: Handles unseen candidate IDs in new datasets by defaulting similarity scoring to neutral (0.5), preventing pipeline crashes.", 14)

    # -------------------------------------------------------------
    # Slide 2: JD Understanding & Candidate Evaluation
    # -------------------------------------------------------------
    slide2 = prs.slides[2]
    tf2 = slide2.shapes[1].text_frame
    tf2.clear()
    
    p = tf2.paragraphs[0]
    set_text_formatting(p, "JD Requirements Extracted:", 18, True, (129, 140, 248))
    
    p = tf2.add_paragraph()
    set_text_formatting(p, "• Experience Fit: Optimal range is 5-9 years (specifically targets 6-8 years total exp).", 14)
    
    p = tf2.add_paragraph()
    set_text_formatting(p, "• Technical Depth: Deployed embeddings, NLP, vector databases (Milvus, Pinecone, FAISS), evaluation metrics (NDCG, MAP), PyTorch.", 14)
    
    p = tf2.add_paragraph()
    set_text_formatting(p, "• Logistics: Noida/Pune location (or willing to relocate) and sub-30-day notice period.", 14)
    
    p = tf2.add_paragraph()
    set_text_formatting(p, "\nEvaluation Beyond Keyword Matching:", 16, True, (99, 102, 241))
    
    p = tf2.add_paragraph()
    set_text_formatting(p, "• Company Trajectory: Categorizes all employers into product-company vs. IT services firms.", 14)
    
    p = tf2.add_paragraph()
    set_text_formatting(p, "• Anti-Stuffer Penalties: Checks for keyword density in summaries, proficiency inflation (expert status with < 1yr experience), and caps total unique skills listed at 15.", 14)
    
    p = tf2.add_paragraph()
    set_text_formatting(p, "• Behavioral Signal Weights: Recency of platform login (exponential decay), recruiter response rate, open-to-work flags, and notice period constraints form 20% of the score.", 14)

    # -------------------------------------------------------------
    # Slide 3: Ranking Methodology
    # -------------------------------------------------------------
    slide3 = prs.slides[3]
    tf3 = slide3.shapes[1].text_frame
    tf3.clear()
    
    p = tf3.paragraphs[0]
    set_text_formatting(p, "Five-Group Composite Scoring System:", 18, True, (129, 140, 248))
    
    p = tf3.add_paragraph()
    set_text_formatting(p, "• Group A: Title & Career Relevance (35%) - Fuzzy title match, product tenure ratio, exp years, cosine similarity.", 14)
    
    p = tf3.add_paragraph()
    set_text_formatting(p, "• Group B: Skills Depth (30%) - Skill overlap, depth/duration weighting, verified assessments, and endorsements.", 14)
    
    p = tf3.add_paragraph()
    set_text_formatting(p, "• Group C: Behavioral Signals (20%) - Login recency (45d half-life), response rate, open-to-work flag, notice period, and recruiter demand.", 14)
    
    p = tf3.add_paragraph()
    set_text_formatting(p, "• Group D: Location & Logistics (10%) - Pune/Noida hub fit, relocation willingness, hybrid mode, and expected salary fit.", 14)
    
    p = tf3.add_paragraph()
    set_text_formatting(p, "• Group E: Anti-Stuffer (5% Weight / -15% Max Score) - Penalizes inflation, jumping, and keyword stuffers.", 14)
    
    p = tf3.add_paragraph()
    set_text_formatting(p, "\nHoneypot Gating & Tie-Breaking:", 16, True, (99, 102, 241))
    
    p = tf3.add_paragraph()
    set_text_formatting(p, "• Gate Multiplier: Final Score = Base Score * Honeypot Multiplier (1.0 for clean, 0.1 for rule-flagged, 0.0 for blacklist).", 14)
    
    p = tf3.add_paragraph()
    set_text_formatting(p, "• Deterministic Tie-Breaker: Resolves equal scores lexicographically by candidate ID ascending.", 14)

    # -------------------------------------------------------------
    # Slide 4: Explainability & Data Validation
    # -------------------------------------------------------------
    slide4 = prs.slides[4]
    tf4 = slide4.shapes[1].text_frame
    tf4.clear()
    
    p = tf4.paragraphs[0]
    set_text_formatting(p, "Explainability Architecture:", 18, True, (129, 140, 248))
    
    p = tf4.add_paragraph()
    set_text_formatting(p, "• Fact-Based Trace: Generates 1-2 sentence justification for every ranked profile by tracing scoring contributions (e.g. years of experience, specific skills matched, notice period).", 14)
    
    p = tf4.add_paragraph()
    set_text_formatting(p, "• Zero Hallucination: Compiled programmatically from verified profile fields rather than a generative LLM.", 14)
    
    p = tf4.add_paragraph()
    set_text_formatting(p, "• Tone Consistency: Employs positive-dominant framing for top 10, balanced for mid-tier, and constraint-warning dominant for lower ranks.", 14)
    
    p = tf4.add_paragraph()
    set_text_formatting(p, "\nSuspicious Profile Flags (Honeypot Checks):", 16, True, (99, 102, 241))
    
    p = tf4.add_paragraph()
    set_text_formatting(p, "1. Experience Mismatch: Flagged if sum of career durations differs from reported experience by > 1.5 years.", 14)
    
    p = tf4.add_paragraph()
    set_text_formatting(p, "2. Skill Zero Duration: Flagged if candidate lists 'expert/advanced' skills with 0 months of usage.", 14)
    
    p = tf4.add_paragraph()
    set_text_formatting(p, "3. Assessment Mismatch: Flagged if candidate has test scores for skills not listed in their profile.", 14)

    # -------------------------------------------------------------
    # Slide 5: End-to-End Workflow
    # -------------------------------------------------------------
    slide5 = prs.slides[5]
    tf5 = slide5.shapes[1].text_frame
    tf5.clear()
    
    p = tf5.paragraphs[0]
    set_text_formatting(p, "Step-by-Step Data Flow:", 18, True, (129, 140, 248))
    
    p = tf5.add_paragraph()
    set_text_formatting(p, "1. Input Stream: Loads the 100K JSONL candidate pool line-by-line (low memory).", 14)
    
    p = tf5.add_paragraph()
    set_text_formatting(p, "2. Gating: Filters candidates against ground-truth blacklist and 3 heuristic rules.", 14)
    
    p = tf5.add_paragraph()
    set_text_formatting(p, "3. Feature Engineering: Extracts 16 normalized scoring features.", 14)
    
    p = tf5.add_paragraph()
    set_text_formatting(p, "4. Semantic Mapping: Merges precomputed sentence embedding similarities.", 14)
    
    p = tf5.add_paragraph()
    set_text_formatting(p, "5. Composite Scoring: Computes final weighted scores, applies services penalty & honeypot gates.", 14)
    
    p = tf5.add_paragraph()
    set_text_formatting(p, "6. Reasoning Generation: Generates custom, rank-consistent justifications for top 100.", 14)
    
    p = tf5.add_paragraph()
    set_text_formatting(p, "7. Format Check & Export: Validates output structure and writes to CSV and XLSX formats.", 14)

    # -------------------------------------------------------------
    # Slide 6: System Architecture
    # -------------------------------------------------------------
    slide6 = prs.slides[6]
    # Add a textbox for Slide 6
    left = Inches(1.0)
    top = Inches(2.0)
    width = Inches(8.0)
    height = Inches(5.0)
    txBox = slide6.shapes.add_textbox(left, top, width, height)
    tf6 = txBox.text_frame
    tf6.word_wrap = True
    
    p = tf6.paragraphs[0]
    set_text_formatting(p, "Modular Pipeline Architecture:", 18, True, (129, 140, 248))
    
    p = tf6.add_paragraph()
    set_text_formatting(p, "The system is structured as a modular, decoupled Python pipeline:", 14)
    
    p = tf6.add_paragraph()
    set_text_formatting(p, "• rank.py (Orchestrator): Core script managing runtime, auto-discovery of JD/blacklist, and sequential stages.", 14)
    
    p = tf6.add_paragraph()
    set_text_formatting(p, "• loader.py (Data Layer): Streams candidates and normalizes nested schemas into flat pandas DataFrames.", 14)
    
    p = tf6.add_paragraph()
    set_text_formatting(p, "• honeypots.py (Security Layer): Implements the logical checks to gate decoy candidates.", 14)
    
    p = tf6.add_paragraph()
    set_text_formatting(p, "• features.py & scoring.py (Math Layer): Computes and aggregates scoring indices.", 14)
    
    p = tf6.add_paragraph()
    set_text_formatting(p, "• reasoning.py & output.py (Presentation Layer): Compiles reasonings and writes submission formats.", 14)
    
    p = tf6.add_paragraph()
    set_text_formatting(p, "• tests/ (Verification Layer): Pytest suite covering E2E and module-level unit tests.", 14)

    # -------------------------------------------------------------
    # Slide 7: Results & Performance
    # -------------------------------------------------------------
    slide7 = prs.slides[7]
    tf7 = slide7.shapes[1].text_frame
    tf7.clear()
    
    p = tf7.paragraphs[0]
    set_text_formatting(p, "Empirical Results (Full 100K Candidates):", 18, True, (129, 140, 248))
    
    p = tf7.add_paragraph()
    set_text_formatting(p, "• Wall-Clock Runtime: 25.32 seconds (Constraint limit: 5 minutes) — 12x safety margin.", 14)
    
    p = tf7.add_paragraph()
    set_text_formatting(p, "• Peak Memory Usage: < 1.0 GB RAM (Constraint limit: 16 GB) — 16x safety margin.", 14)
    
    p = tf7.add_paragraph()
    set_text_formatting(p, "• Honeypot Rate in Top 100: 0.0% (Checked and blocked all 106 honeypots).", 14)
    
    p = tf7.add_paragraph()
    set_text_formatting(p, "• Official Validator: 100% compliant. Passed validate_submission.py programmatically.", 14)
    
    p = tf7.add_paragraph()
    set_text_formatting(p, "\nCandidate Fit Insights:", 16, True, (99, 102, 241))
    
    p = tf7.add_paragraph()
    set_text_formatting(p, "• Top candidates display high product company tenure (Razorpay, Zomato, Sarvam AI, Flipkart), optimal AI experience, immediate availability, and high platform activity.", 14)

    # -------------------------------------------------------------
    # Slide 8: Technologies Used
    # -------------------------------------------------------------
    slide8 = prs.slides[8]
    tf8 = slide8.shapes[1].text_frame
    tf8.clear()
    
    p = tf8.paragraphs[0]
    set_text_formatting(p, "Core Technology Stack:", 18, True, (129, 140, 248))
    
    p = tf8.add_paragraph()
    set_text_formatting(p, "• Python 3.13: Core development and pipeline runtime environment.", 14)
    
    p = tf8.add_paragraph()
    set_text_formatting(p, "• Pandas & NumPy: Memory-efficient vectorized feature extraction, normalization, and scoring.", 14)
    
    p = tf8.add_paragraph()
    set_text_formatting(p, "• RapidFuzz: C-based fuzzy text matching for quick title similarity comparisons.", 14)
    
    p = tf8.add_paragraph()
    set_text_formatting(p, "• Scikit-Learn: MinMaxScaler for normalizing candidate features to a uniform 0.0-1.0 scale.", 14)
    
    p = tf8.add_paragraph()
    set_text_formatting(p, "• Sentence-Transformers (Offline): Sentence embedding model (all-MiniLM-L6-v2) for semantic matching.", 14)
    
    p = tf8.add_paragraph()
    set_text_formatting(p, "• Streamlit: Powers the interactive local and hosted sandbox web application.", 14)
    
    p = tf8.add_paragraph()
    set_text_formatting(p, "• Pytest: Comprehensive testing framework covering features, loading, output, and E2E logic.", 14)

    # -------------------------------------------------------------
    # Slide 9: Submission Assets
    # -------------------------------------------------------------
    slide9 = prs.slides[9]
    tf9 = slide9.shapes[1].text_frame
    tf9.clear()
    
    p = tf9.paragraphs[0]
    set_text_formatting(p, "Completed Submission Deliverables:", 18, True, (129, 140, 248))
    
    p = tf9.add_paragraph()
    set_text_formatting(p, "• GitHub Repository: Source code, test suites, and setup scripts at https://github.com/mathuryashash/India_Runs_submission", 14)
    
    p = tf9.add_paragraph()
    set_text_formatting(p, "• Deployed Sandbox: Interactive Streamlit web app hosted at https://huggingface.co/spaces/mathuryashash/redrob-ranker", 14)
    
    p = tf9.add_paragraph()
    set_text_formatting(p, "• Submission Ranks: team_mathur_sahab.csv and team_mathur_sahab.xlsx containing top 100 profiles.", 14)
    
    p = tf9.add_paragraph()
    set_text_formatting(p, "• Submission Metadata: Fully updated submission_metadata.yaml mapping repo details.", 14)
    
    p = tf9.add_paragraph()
    set_text_formatting(p, "• Presentation Deck: Mathur_Sahab_Submission.pdf summarizing technical implementation.", 14)

    # Save presentation
    prs.save(output_path)
    print(f"Presentation saved successfully to {output_path}.")

if __name__ == "__main__":
    fill_presentation()
