# 🩺 Industrial Medical RAG Agent — Autonomous AI for Clinical Literature Synthesis


## 🧩 Overview

This project implements a **production-grade Retrieval-Augmented Generation (RAG) pipeline** specifically designed for **medical and healthcare research workflows**.  
It autonomously **plans, searches, retrieves, analyzes, and writes** literature-based clinical summaries — without providing medical advice.

---

## 🧠 Core Workflow

| Step | Function | Description |
|------|-----------|-------------|
| 🩺 **Plan** | Converts a clinical topic into a **PICO** (Population, Intervention, Comparator, Outcome) framework. |
| 🔍 **Search** | Generates structured clinical queries (PubMed, WHO, CDC, NIH) with MeSH-like expansions. |
| 🌐 **Browse** | Fetches de-identified, domain-filtered content (PHI scrubbed). |
| 🧱 **Index (RAG)** | Converts all sources into embeddings, chunks, and stores them in a local **vector store**. |
| 📚 **Retrieve** | Finds top-K relevant chunks based on semantic similarity. |
| 🧩 **Analyze** | Synthesizes retrieved medical evidence, flags conflicts, and structures findings. |
| ✍️ **Write** | Generates a literature-style medical summary (Executive Summary, Methods, Findings, Limitations). |
| 🩻 **Critique & Improve** | Iteratively reviews and improves the summary until a “High” quality gate is reached. |
| ✅ **Finalize** | Produces a polished report with disclaimers and PHI safeguards. |

---

## ⚙️ Architecture & Design

### 🔧 Engineering Highlights
- Dependency Injection (swappable components)
- Structured JSON logging (ELK-ready)
- Retry with exponential backoff
- Deterministic quality loop
- Stdlib-only, platform-agnostic design

### 🧩 Medical Intelligence Highlights
- **PICO Shaping** — automatic extraction of Population, Intervention, Comparator, Outcome  
- **MeSH Expansion** — expands biomedical keywords for richer search coverage  
- **Clinical Source Allowlist** — limits search to WHO, NIH, CDC, PubMed, etc.  
- **Evidence Grading** — ranks retrieved evidence (RCT > Cohort > Case Series)  
- **Conflict Detection** — flags contradictory outcomes  
- **PHI Scrubbing** — removes MRNs, emails, and names  
- **Built-in Disclaimer** — ensures all results include a medical safety notice  

---

## 🧬 Example Use Case

**Clinical Question:**  
> “Adults with hypertension treated with ACE inhibitors vs ARBs — impact on blood pressure and hospital readmission.”

**Run Command:**
```bash
python industrial_medical_rag_agent.py "Adults with hypertension treated with ACE inhibitors vs ARBs, outcomes include blood pressure and readmission" --docs-dir ./medical_notes



📦 File Structure
📂 industrial_medical_rag_agent/
 ├── industrial_medical_rag_agent.py     # Main AI pipeline
 ├── README.md                           # Documentation (this file)
 ├── ./medical_notes/                    # (Optional) Local .txt/.md files for retrieval
 └── output.json                         # Generated report




 🩹 Sample Output (JSON)
{
  "rid": "1758995260789",
  "output": {
    "plan": "Define PICO for hypertension and ACE vs ARB comparison...",
    "analysis": "Key Findings: Multiple RCTs indicate comparable BP control...",
    "final": "Executive Summary: This synthesis reviews evidence comparing ACE inhibitors and ARBs...",
    "quality": "HIGH",
    "disclaimer": "This synthesis is for informational purposes only and is NOT medical advice."
  }
}