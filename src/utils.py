# src/utils.py
import re
import os
import io
import math
import requests
import pdfplumber
import numpy as np
from bs4 import BeautifulSoup
from typing import Dict, Tuple, List
from dotenv import load_dotenv

load_dotenv()

# --------- PDF parsing utils ---------
SECTION_HEADERS = [
    "summary", "professional summary", "profile", "experience", "work experience", "employment",
    "education", "academic", "skills", "technical skills", "projects", "certifications",
    "publications", "achievements", "contact", "objective"
]

def extract_text_from_pdf(file_path_or_buffer) -> str:
    """
    Extracts text from a PDF file path or file-like buffer using pdfplumber.
    Returns full text as single string.
    """
    text_parts = []
    # pdfplumber accepts file paths or file-like objects
    with pdfplumber.open(file_path_or_buffer) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text(x_tolerance=2) or ""
            text_parts.append(page_text)
    return "\n\n".join(text_parts)


def split_into_sections(text: str) -> Dict[str, str]:
    """
    Very-lightweight heuristic to split resume text into sections using headers.
    Returns a dict mapping normalized header -> section text.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # Build indices of lines which are likely headers
    header_indices = []
    for i, line in enumerate(lines):
        low = line.lower()
        # exact header match or line like 'Experience' or 'Skills'
        for h in SECTION_HEADERS:
            if low == h:
                header_indices.append((i, h))
                break
        else:
            # also match lines that end with ':' or are all-caps short words
            if line.endswith(":") and len(line) < 60:
                header_indices.append((i, line.rstrip(":").lower()))
            elif line.isupper() and len(line.split()) <= 4:
                header_indices.append((i, line.lower()))
    # If no headers found, return whole text as 'full'
    if not header_indices:
        return {"full": text}

    sections = {}
    # Append an artificial end index
    header_indices_sorted = sorted(header_indices, key=lambda x: x[0])
    for idx, (line_index, header_name) in enumerate(header_indices_sorted):
        start = line_index + 1
        end = header_indices_sorted[idx + 1][0] if idx + 1 < len(header_indices_sorted) else len(lines)
        section_text = "\n".join(lines[start:end]).strip()
        key = header_name.strip().lower()
        sections[key] = section_text
    return sections


# Simple skill extraction by pattern matching:
COMMON_SKILLS = [
    # Programming / tools: extend as needed
    "python", "java", "c++", "c#", "javascript", "react", "node.js", "node", "django", "flask",
    "sql", "postgresql", "mysql", "mongodb", "aws", "azure", "gcp", "docker", "kubernetes",
    "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy", "git", "linux", "html", "css",
    "bash", "rest api", "graphql", "spa", "fastapi", "spring", "hibernate", "spark", "hadoop",
    "nlp", "computer vision", "opencv", "keras", "matlab", "r", "excel"
]
COMMON_SKILLS_LOWER = [s.lower() for s in COMMON_SKILLS]

def extract_skills(text: str) -> List[str]:
    """
    Heuristic skill extraction: look for matches against a predefined skill list.
    Also extract comma-separated tokens in 'skills' section.
    """
    skills_set = set()
    low = text.lower()
    # match from list
    for sk in COMMON_SKILLS_LOWER:
        # match word boundaries
        if re.search(rf"\b{re.escape(sk)}\b", low):
            skills_set.add(sk)
    # also try to parse 'skills' section list
    # find 'skills' occurrences and grab following line(s)
    m = re.search(r"(skills|technical skills|skill set)[:\s\n]*(.*)", text, flags=re.I | re.S)
    if m:
        tail = m.group(2)
        # take first ~200 chars
        tail = tail[:2000]
        # split by common separators
        tokens = re.split(r"[,;|\n•\-\/]", tail)
        for t in tokens:
            t = t.strip().lower()
            if 2 <= len(t) <= 60:
                # keep tokens with alphanumeric (skip short words)
                if re.search(r"[a-z0-9]", t):
                    # normalize tokens
                    t = re.sub(r"\s+", " ", t)
                    skills_set.add(t)
    return sorted(skills_set)


# --------- Job description scraping ---------
def get_job_description_from_url(url: str) -> str:
    """
    Minimal job description scraper: fetches the URL and heuristically extracts the main textual content.
    Works for many job boards but not guaranteed for all sites (requires enhancement for production).
    """
    headers = {"User-Agent": "Mozilla/5.0 (compatible; ResumeOptimizer/1.0)"}
    resp = requests.get(url, headers=headers, timeout=10)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    # Remove script/style
    for s in soup(["script", "style", "noscript", "header", "footer", "nav", "form"]):
        s.decompose()
    # Heuristic: take the largest <div> or <article> by text length
    candidates = soup.find_all(["div", "article", "section"], recursive=True)
    best = ""
    for c in candidates:
        txt = c.get_text(separator=" ", strip=True)
        if len(txt) > len(best):
            best = txt
    # fallback: entire page text
    if not best:
        best = soup.get_text(separator=" ", strip=True)
    return best


# --------- Embedding & similarity util (uses OpenAI embeddings via llm wrapper) ---------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None:
        return 0.0
    # guard shapes
    if len(a.shape) == 1:
        a = a.reshape(1, -1)
    if len(b.shape) == 1:
        b = b.reshape(1, -1)
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return float((a_norm @ b_norm.T).squeeze())

def embed_texts_with_openai(openai_client, texts: List[str], model_name: str):
    """
    openai_client: the openai module imported and configured (see llm.py)
    returns numpy array of shape (len(texts), dim)
    """
    # OpenAI allows batching; split into chunks of 10 to be safe
    vectors = []
    for i in range(0, len(texts), 10):
        batch = texts[i : i + 10]
        resp = openai_client.Embedding.create(input=batch, model=model_name)
        for item in resp["data"]:
            vectors.append(np.array(item["embedding"], dtype=np.float32))
    return np.vstack(vectors)
