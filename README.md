# 💼 AI-Powered Resume Screening Engine

An end-to-end Machine Learning & NLP application built to extract skills from candidate resumes, compare them against job descriptions, calculate contextual match percentages, and highlight skill gaps.

## 🌟 Features
- **Skill Extraction**: Uses `spaCy` PhraseMatcher to extract domain-specific technical & soft skills.
- **Contextual Matching**: Calculates similarity using `TF-IDF` Vectorization and Cosine Similarity.
- **Scoring Engine**: Evaluates overall candidate fit using a weighted 60/40 blend of textual similarity and skill ratio coverage.
- **Interactive Web App**: Built with `Streamlit` for real-time candidate ranking and leaderboard analysis.

## 🛠️ Tech Stack
- **Python 3.13**
- **Streamlit** (UI Framework)
- **spaCy & Scikit-learn** (NLP & Vectorization)
- **Pandas** (Data Handling)

## 🚀 How to Run Locally

1. Clone the repository:
   ```bash
   git clone [https://github.com/YOUR_GITHUB_USERNAME/resume-screening-ml.git](https://github.com/YOUR_GITHUB_USERNAME/resume-screening-ml.git)
   cd resume-screening-ml