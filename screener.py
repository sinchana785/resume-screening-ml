job_description = """
Role: Machine Learning Engineer

Responsibilities:
- Build and deploy Natural Language Processing (NLP) models in production.
- Clean and preprocess unstructured text datasets.
- Collaborate with engineering teams to integrate ML models into cloud microservices.

Requirements:
- Strong proficiency in Python and SQL.
- Extensive experience with NLP libraries like spaCy, NLTK, and scikit-learn.
- Hands-on experience with version control using Git.
- Exposure to containerization tools like Docker and cloud infrastructure like AWS.
- Excellent written and verbal communication skills.
"""
# A list of technical and soft skills to look for
SKILL_DATABASE = [
    # Programming & Databases
    "python", "sql", "java", "c++", "r",
    # ML & NLP Libraries
    "spacy", "nltk", "scikit-learn", "tensorflow", "pytorch", "nlp", "machine learning",
    # DevOps & Tools
    "git", "docker", "aws", "kubernetes", "azure",
    # Soft Skills
    "communication", "leadership", "problem solving"
]

resumes_dataset = {
    "Candidate 1 - Sarah Jenkins (Strong Match)": """
    Senior Data Scientist with 4+ years of experience in Machine Learning and NLP.
    Proficient in Python, SQL, and Git. Extensive experience using spaCy and scikit-learn 
    to build document processing pipelines. Deployed ML models using Docker on AWS. 
    Strong technical leadership and communication skills.
    """,
    
    "Candidate 2 - Alex Rivera (Partial Match)": """
    Software Engineer with 3 years of experience in web development and backend API construction.
    Expert in Python, SQL, Git, and Docker. Have worked with basic machine learning and AWS. 
    Looking to transition into a full-time NLP role. Great communication and team collaboration.
    """,
    
    "Candidate 3 - David Chen (Weak Match)": """
    Digital Marketing Specialist skilled in social media management and Google Analytics.
    Proficient in Tableau, Excel, and basic SQL querying. Strong communication and presentation skills. 
    Completed a beginner python scripting workshop.
    """
}
import re
import spacy
from spacy.matcher import PhraseMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load spaCy NLP model
nlp = spacy.load("en_core_web_sm")

# 1. SKILL DATABASE
SKILL_DATABASE = [
    "python", "sql", "java", "c++", "r",
    "spacy", "nltk", "scikit-learn", "tensorflow", "pytorch", "nlp", "machine learning",
    "git", "docker", "aws", "kubernetes", "azure",
    "tableau", "power bi", "excel", "pandas", "numpy",
    "communication", "leadership", "problem solving", "teamwork"
]

# 2. JOB DESCRIPTION & CANDIDATE DATASET
job_description = """
Role: Machine Learning Engineer
Requirements:
- Strong proficiency in Python and SQL.
- Experience with NLP libraries like spaCy, NLTK, and scikit-learn.
- Hands-on experience with version control using Git.
- Exposure to containerization tools like Docker and cloud infrastructure like AWS.
- Excellent communication skills.
"""

resumes_dataset = {
    "Candidate 1 - Sarah Jenkins (Strong Match)": """
    Senior Data Scientist with 4+ years experience in Machine Learning and NLP.
    Proficient in Python, SQL, and Git. Extensive experience using spaCy and scikit-learn
    to build document processing pipelines. Deployed ML models using Docker on AWS.
    Strong technical leadership and communication skills.
    """,
    
    "Candidate 2 - Alex Rivera (Partial Match)": """
    Software Engineer with 3 years experience in web development.
    Expert in Python, SQL, Git, and Docker. Have worked with basic machine learning and AWS.
    Looking to transition into a full-time NLP role. Great communication and team collaboration.
    """,
    
    "Candidate 3 - David Chen (Weak Match)": """
    Digital Marketing Specialist skilled in social media management and Google Analytics.
    Proficient in Tableau, Excel, and basic SQL querying. Strong communication skills.
    Completed a beginner python scripting workshop.
    """
}

# 3. HELPER FUNCTIONS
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

# 4. SCREENING ENGINE
class ResumeScreeningEngine:
    def __init__(self, jd_text: str, skill_db: list):
        self.clean_jd = preprocess_text(jd_text)
        self.skill_db = skill_db
        self.jd_skills = extract_skills(self.clean_jd, self.skill_db)
        
        self.vectorizer = TfidfVectorizer()
        self.vectorizer.fit([self.clean_jd])

    def rank_candidates(self, resumes: dict) -> list:
        results = []
        jd_vec = self.vectorizer.transform([self.clean_jd])
        
        for name, raw_text in resumes.items():
            clean_res = preprocess_text(raw_text)
            res_skills = extract_skills(clean_res, self.skill_db)
            
            # Similarity score
            res_vec = self.vectorizer.transform([clean_res])
            similarity = float(cosine_similarity(jd_vec, res_vec)[0][0])
            
            # Skill matches
            matched = self.jd_skills.intersection(res_skills)
            missing = self.jd_skills.difference(res_skills)
            
            skill_ratio = len(matched) / len(self.jd_skills) if self.jd_skills else 0
            final_score = round(((similarity * 0.6) + (skill_ratio * 0.4)) * 100, 2)
            
            results.append({
                "name": name,
                "score": final_score,
                "matched": list(matched),
                "missing": list(missing)
            })
            
        return sorted(results, key=lambda x: x['score'], reverse=True)


if __name__ == "__main__":
    import pandas as pd
    import os

    # Load Kaggle CSV if present, otherwise fallback to sample resumes
    csv_path = "Resume.csv"

    if os.path.exists(csv_path):
        print("📁 Loading real resumes from Resume.csv...")
        df = pd.read_csv(csv_path)
        
        # Take the first 10 resumes for testing
        resumes_dataset = {}
        for idx, row in df.head(10).iterrows():
            candidate_label = f"Candidate {row.get('ID', idx)} ({row.get('Category', 'Applicant')})"
            resumes_dataset[candidate_label] = str(row['Resume_str'])
    else:
        print("⚠️ Resume.csv not found. Using sample mock resumes...")
        # (your existing sample resumes_dataset dict goes here)

    # Initialize Engine & Rank Candidates
    engine = ResumeScreeningEngine(job_description, SKILL_DATABASE)
    leaderboard = engine.rank_candidates(resumes_dataset)
    
    print("\n" + "="*50)
    print("📋 HR RECRUITMENT SCREENING LEADERBOARD")
    print("="*50 + "\n")
    
    for rank, candidate in enumerate(leaderboard, 1):
        print(f"🥇 Rank {rank}: {candidate['name']}")
        print(f"   📊 Overall Score: {candidate['score']}%")
        print(f"   ✅ Matched Skills: {', '.join(candidate['matched']) if candidate['matched'] else 'None'}")
        print(f"   ❌ Missing Skills: {', '.join(candidate['missing']) if candidate['missing'] else 'None'}")
        print("-" * 50)