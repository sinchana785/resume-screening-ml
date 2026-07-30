import streamlit as st

# -------------------------------------------------------------
# 1. MUST BE THE VERY FIRST STREAMLIT COMMAND
# -------------------------------------------------------------
st.set_page_config(
    page_title="AI Resume Screener & Candidate Ranker",
    page_icon="💼",
    layout="wide"
)

# -------------------------------------------------------------
# 2. IMPORTS & DEPENDENCIES
# -------------------------------------------------------------
import sys
import subprocess

try:
    import spacy
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "spacy"])
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    import spacy

import pandas as pd
import re
from spacy.matcher import PhraseMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load spaCy NLP model
@st.cache_resource
def load_spacy():
    return spacy.load("en_core_web_sm")

nlp = load_spacy()

# -------------------------------------------------------------
# 3. HEADER & DESCRIPTION
# -------------------------------------------------------------
st.title("💼 AI-Powered Resume Screening Engine")
st.markdown("""
This system uses **Natural Language Processing (NLP)** and **TF-IDF Vectorization** 
to extract candidate skills, compare resumes against job descriptions, calculate match percentages, 
and highlight missing core skills.
""")

st.divider()

# -------------------------------------------------------------
# 4. SIDEBAR: SKILL TAXONOMY
# -------------------------------------------------------------
st.sidebar.header("⚙️ Configuration")
default_skills = "python, sql, java, c++, r, spacy, nltk, scikit-learn, tensorflow, pytorch, nlp, machine learning, git, docker, aws, kubernetes, azure, tableau, excel, pandas, communication, leadership"
user_skills_input = st.sidebar.text_area("Skill Taxonomy (Comma Separated)", value=default_skills)
SKILL_DATABASE = [s.strip().lower() for s in user_skills_input.split(",") if s.strip()]

# -------------------------------------------------------------
# 5. HELPER FUNCTIONS
# -------------------------------------------------------------
def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'http\S+\s*', ' ', text)
    text = re.sub(r'[^\w\s\+\#]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def extract_skills(text: str, skill_db: list) -> set:
    doc = nlp(text)
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    patterns = [nlp.make_doc(skill) for skill in skill_db]
    matcher.add("SkillDatabase", patterns)
    matches = matcher(doc)
    return {doc[start:end].text.lower() for _, start, end in matches}

# -------------------------------------------------------------
# 6. UI LAYOUT: INPUT SECTION
# -------------------------------------------------------------
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1️⃣ Job Description")
    job_description = st.text_area(
        "Paste the Job Description here:",
        height=250,
        value="""Role: Machine Learning Engineer
Requirements:
- Strong proficiency in Python and SQL.
- Experience with NLP libraries like spaCy, NLTK, and scikit-learn.
- Hands-on experience with version control using Git.
- Exposure to containerization tools like Docker and cloud infrastructure like AWS.
- Excellent communication skills."""
    )

with col2:
    st.subheader("2️⃣ Candidate Resumes")
    resume_input_type = st.radio("Choose Input Type:", ["Use Sample Profiles", "Paste Custom Text"])
    
    resumes_dataset = {}
    if resume_input_type == "Use Sample Profiles":
        resumes_dataset = {
            "Sarah Jenkins (Strong Fit)": "Senior Data Scientist with experience in Machine Learning, NLP, Python, SQL, Git, spaCy, scikit-learn, Docker, and AWS. Strong communication skills.",
            "Alex Rivera (Partial Fit)": "Software Engineer skilled in Python, SQL, Git, Docker, and AWS. Good communication.",
            "David Chen (Weak Fit)": "Digital Marketing Specialist skilled in Tableau, Excel, and basic SQL."
        }
        st.info("Using 3 pre-loaded sample candidate profiles.")
    else:
        num_candidates = st.number_input("Number of Candidates to Screen", min_value=1, max_value=5, value=2)
        for i in range(int(num_candidates)):
            c_name = st.text_input(f"Candidate {i+1} Name:", value=f"Candidate {i+1}")
            c_text = st.text_area(f"Candidate {i+1} Resume Text:", height=100, key=f"res_{i}")
            if c_text.strip():
                resumes_dataset[c_name] = c_text

# -------------------------------------------------------------
# 7. SCREENING EXECUTION & LEADERBOARD
# -------------------------------------------------------------
if st.button("🚀 Screen & Rank Candidates", type="primary", use_container_width=True):
    if not job_description.strip():
        st.error("Please provide a Job Description!")
    elif not resumes_dataset:
        st.error("Please provide at least one candidate resume!")
    else:
        st.divider()
        st.subheader("📊 Candidate Ranking Leaderboard")
        
        clean_jd = preprocess_text(job_description)
        jd_skills = extract_skills(clean_jd, SKILL_DATABASE)
        
        vectorizer = TfidfVectorizer()
        vectorizer.fit([clean_jd])
        jd_vec = vectorizer.transform([clean_jd])
        
        results = []
        for name, raw_text in resumes_dataset.items():
            clean_res = preprocess_text(str(raw_text))
            res_skills = extract_skills(clean_res, SKILL_DATABASE)
            
            res_vec = vectorizer.transform([clean_res])
            similarity = float(cosine_similarity(jd_vec, res_vec)[0][0])
            
            matched = jd_skills.intersection(res_skills)
            missing = jd_skills.difference(res_skills)
            
            skill_ratio = len(matched) / len(jd_skills) if jd_skills else 0
            final_score = round(((similarity * 0.6) + (skill_ratio * 0.4)) * 100, 2)
            
            results.append({
                "Candidate": name,
                "Overall Score (%)": final_score,
                "Matched Skills": ", ".join(matched) if matched else "None",
                "Missing Skills": ", ".join(missing) if missing else "None"
            })
            
        results_df = pd.DataFrame(results).sort_values(by="Overall Score (%)", ascending=False).reset_index(drop=True)
        results_df.index += 1
        
        st.dataframe(results_df, use_container_width=True)
        
        st.markdown("### 🔍 Detailed Candidate Gap Breakdown")
        for rank, row in results_df.iterrows():
            with st.expander(f"Rank {rank}: {row['Candidate']} - Fit Score: {row['Overall Score (%)']}%"):
                c1, c2 = st.columns(2)
                with c1:
                    st.success(f"**Matched Skills:** {row['Matched Skills']}")
                with c2:
                    st.error(f"**Missing Critical Skills:** {row['Missing Skills']}")