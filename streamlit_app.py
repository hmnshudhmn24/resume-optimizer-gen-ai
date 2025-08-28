# streamlit_app.py
import os
import time
import tempfile
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

from src.utils import (
    extract_text_from_pdf,
    split_into_sections,
    extract_skills,
    get_job_description_from_url,
    cosine_similarity,
)
from src.llm import get_embeddings, ask_chat_system, OPENAI_EMBEDDING_MODEL

load_dotenv()

st.set_page_config(page_title="Resume/CV Optimizer (gen-ai)", page_icon="🧾", layout="wide")
st.title("🧾 AI-Powered Resume/CV Optimizer — Match to a Job & Get Auto Suggestions")
st.markdown("Upload your resume (PDF) and paste a job description (or a job URL). The app will parse your resume, compute match score, and ask an LLM to suggest improvements, bullet rewrites, and weaknesses.")

# Sidebar config
st.sidebar.header("Settings")
model_embed = st.sidebar.text_input("Embedding model", value=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))
chat_model = st.sidebar.text_input("Chat model", value=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"))
temperature = st.sidebar.slider("LLM temperature", 0.0, 1.0, 0.2)

# Upload resume
st.subheader("1) Upload your resume (PDF)")
uploaded_file = st.file_uploader("Upload a PDF resume", type=["pdf"])

# Input job description
st.subheader("2) Provide job description")
job_text = st.text_area("Paste job description text (preferred) — OR provide a public job URL below", height=200)
job_url = st.text_input("Job posting URL (optional)")

if st.button("🔍 Analyze Resume & Job"):
    if not uploaded_file:
        st.error("Please upload your resume PDF.")
    else:
        with st.spinner("Parsing resume..."):
            # Save temp pdf bytes to a temp file for pdfplumber
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            tmp.write(uploaded_file.read())
            tmp.flush()
            tmp_path = tmp.name

            resume_text = extract_text_from_pdf(tmp_path)
            sections = split_into_sections(resume_text)
            skills = extract_skills(resume_text)

        # Get job description (either pasted or scraped)
        if not job_text and job_url:
            with st.spinner("Fetching job description from URL..."):
                try:
                    job_text = get_job_description_from_url(job_url)
                except Exception as e:
                    st.error(f"Failed to fetch job description: {e}")
                    job_text = ""

        if not job_text:
            st.warning("No job description provided — the optimizer will only parse your resume.")
        # Show parsed resume summary
        st.markdown("### ✅ Parsed Resume")
        col1, col2 = st.columns([2,1])
        with col1:
            st.write("**Detected sections:**")
            for k, v in sections.items():
                st.markdown(f"**{k.title()}**")
                st.write(v[:500] + ("…" if len(v) > 500 else ""))
            st.write("---")
            st.write("**Top skills (heuristic):**")
            st.write(", ".join(skills[:50]) if skills else "No explicit skills found.")
        with col2:
            st.write("**Quick stats**")
            st.write(f"- Resume length (chars): {len(resume_text)}")
            st.write(f"- # sections detected: {len(sections)}")
            st.write(f"- # heuristic skills: {len(skills)}")

        # If job_text present, compute embedding match
        if job_text:
            with st.spinner("Computing match and calling LLM..."):
                try:
                    # Compute embeddings for resume blocks and job text
                    # For resume, embed entire resume and the skills list as two items
                    texts_to_embed = [resume_text[:20000], job_text[:20000], " ".join(skills[:200])]
                    embs = get_embeddings(texts_to_embed)
                    resume_emb, job_emb, skills_emb = embs[0], embs[1], embs[2]
                    match_score = cosine_similarity(resume_emb, job_emb)
                    skill_overlap_score = cosine_similarity(skills_emb, job_emb)
                except Exception as e:
                    st.error(f"Embedding/Similarity error: {e}")
                    match_score = None
                    skill_overlap_score = None

                # Prepare a prompt for the LLM to give actionable suggestions
                prompt = f"""You are an expert career coach and resume writer.
User's resume extracted text (truncated):\n{resume_text[:8000]}

Job description (truncated):\n{job_text[:8000]}

Heuristic skills extracted:\n{', '.join(skills[:120])}

Please:
1) Provide a concise match summary (2-4 sentences) explaining overall fit.
2) List the top 5 weaknesses or gaps (bullet points) relative to the job description and explain why.
3) Provide 8 suggested resume edits (each a single-line change or an add) — e.g., 'Change bullet X under Experience -> ...' or 'Add a line to Summary -> ...'. Make them actionable.
4) Rewrite the resume summary/profile into a 2-3 line targeted summary for this job.
5) Provide a short, prioritized action plan (3 steps) the candidate should take to improve match (e.g., learn X, add a measurable metric, obtain Y certification).
Be concise and use bullet points for lists."""

                # call LLM
                try:
                    sys_prompt = "You are a helpful, concise expert resume writer. Always provide practical, actionable bullets. If information is missing, say so and suggest what to add."
                    llm_resp = ask_chat_system(prompt, system_prompt=sys_prompt, temperature=temperature)
                    llm_text = llm_resp["text"]
                except Exception as e:
                    st.error(f"LLM call failed: {e}")
                    llm_text = ""

        # Display scores & LLM suggestions
        st.markdown("### 🔎 Match Scores")
        if job_text:
            st.write(f"- **Semantic match (resume ↔ job):** `{match_score:.3f}` (higher is better; typical good: >0.70)")
            st.write(f"- **Skill overlap score:** `{skill_overlap_score:.3f}`")
        else:
            st.write("No job description provided.")

        st.markdown("### ✍️ LLM Suggestions")
        if job_text:
            st.markdown(llm_text or "No suggestions available.")
        else:
            st.info("Provide a job description (text or URL) to receive targeted suggestions.")

        # Offer to download a 'suggestions.txt'
        if job_text and llm_text:
            btn = st.download_button("📥 Download suggestions (.txt)", data=llm_text, file_name="resume_suggestions.txt", mime="text/plain")
