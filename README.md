# 🧾 AI-Powered Resume/CV Optimizer (gen-ai)

An AI assistant that **parses your PDF resume**, **matches it against a job description**, and automatically **suggests targeted edits** to increase your chance of getting noticed.  
Built using **OpenAI for embeddings & LLM**, lightweight **pdfplumber** parsing, and a Streamlit interface for one-click experiments.

---

## ✨ Features

- 📄 Upload a **PDF resume** — we extract and split the text into detected sections
- 🔎 Provide a job description (paste text or give a job posting URL) — we scrape & extract job text
- 🧠 Compute **semantic match** between resume and JD using embeddings
- 📝 Use LLM to generate **actionable suggestions**: rewrite summary, highlight weaknesses, propose bullet edits, and give a prioritized action plan
- 🌐 Simple Streamlit UI — no heavy infra required

---

## 🧰 Tech stack

- **OpenAI** — embeddings (text-embedding-3-small) and chat (gpt-4o-mini by default)
- **Streamlit** — frontend
- **pdfplumber** — robust PDF text extraction
- **BeautifulSoup / requests** — job posting scraping
- **numpy / scikit-learn** — similarity calculations
- **python-dotenv** — manage secrets locally

---

## ⚙️ Setup

1. Clone the repo:
```bash
git clone https://github.com/yourname/resume-optimizer-gen-ai.git
cd resume-optimizer-gen-ai
```

2. Create a virtual environment & install:
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

3. Create `.env` from the example and add your OpenAI key:
```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY
```

4. Run the app:
```bash
streamlit run streamlit_app.py
```

Open the Streamlit URL (usually `http://localhost:8501`).

---

## 🧠 How it works

1. **PDF parsing** — pdfplumber extracts text; a small heuristic looks for common section headers (Experience, Education, Skills, Summary) and splits the text.
2. **Skill extraction** — a combination of a curated skill list and parsing of the "Skills" section to get explicit skills.
3. **Job scraping** — if you provide a public job URL we try to pull the page and heuristically extract the main text (works for many job sites but not guaranteed).
4. **Embedding & similarity** — we embed the resume and job text with OpenAI embeddings and compute cosine similarity to produce a match score.
5. **LLM suggestions** — we prompt the Chat model with the resume + job description and ask for:
   - match summary
   - weaknesses/gaps
   - 8 actionable resume edits
   - 2–3 line rewritten summary
   - 3-step prioritized action plan

---

## 🔒 Privacy & safety
- The app sends resume & job text to OpenAI to compute embeddings and solicit suggestions. **Do not** paste sensitive PII you do not want processed by OpenAI.
- For local-only workflows: you could swap OpenAI calls for a locally hosted model (advanced — not included here).

---

## ✅ Tips for better results

- Provide a **detailed job description** (full responsibilities + required skills) — the better the JD, the better the suggestions.
- If your resume is a scanned image PDF, run OCR first (not included in this prototype).
- For best skill extraction, extend `COMMON_SKILLS` in `src/utils.py` with domain-specific keywords.

---

## ✨ Next steps / improvements you can add

- Add a **diff-style resume editor** (highlight suggested edits inline)
- Allow the user to **accept/reject** suggestions and regenerate a polished resume PDF
- Add **ATS keyword checker** that compares title/requirements vs. resume
- Improve job scraping with site-specific parsers (LinkedIn, Indeed, Glassdoor)
- Integrate with GitHub Actions to auto-run checks on resume updates

---

## 🧾 License
MIT — use freely and remix for your portfolio or recruiting projects.

Happy optimizing! 🚀
