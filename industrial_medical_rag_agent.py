#!/usr/bin/env python3
"""
industrial_medical_rag_agent.py

A production-style, single-file Agentic RAG pipeline tailored for medical/clinical research use cases.

Highlights
- Medical focus: PICO query shaping, MeSH-like expansion, evidence grading, clinical-domain allowlist
- Guardrails: PHI scrubbing (basic), structured JSON logs, deterministic quality gate, "not medical advice" disclaimer
- RAG: loader -> chunk -> hash embeddings -> in-memory vector store -> cosine retrieval
- Orchestration: plan -> search -> browse -> index -> retrieve -> analyze -> write -> critique -> improve -> finalize
- Dependency inversion via typed Protocols for LLM, Search, Fetcher, Embedder, VectorStore, Retriever, DocLoader

Stdlib-only: Swap stubs for real services (OpenAI/Anthropic, httpx, FAISS, PubMed/WHO APIs) by implementing the interfaces.

IMPORTANT: This tool is for literature synthesis. It is NOT a medical device and does NOT provide diagnosis or treatment.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import logging
import math
import os
import random
import re
import signal
import string
import sys
import threading
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Tuple, runtime_checkable

# =============================
# Structured Logging (JSON)
# =============================

class JsonAdapter(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        base = {"message": msg, **self.extra}
        if "extra" in kwargs:
            base.update(kwargs.pop("extra"))
        return json.dumps(base, ensure_ascii=False), kwargs

def get_logger(request_id: str) -> JsonAdapter:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger(f"medrag.{request_id}")
    logger.propagate = False
    if not logger.handlers:
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return JsonAdapter(logger, {"rid": request_id})

# =============================
# Retry / Backoff
# =============================

class RetryableError(RuntimeError):
    pass

def retry(retries: int = 3, base_delay: float = 0.25, max_delay: float = 3.0, jitter: float = 0.25,
          retry_on: Tuple[type, ...] = (RetryableError,)):
    def deco(fn: Callable[..., Any]):
        def wrapper(*args, **kwargs):
            attempt, delay = 0, base_delay
            while True:
                try:
                    return fn(*args, **kwargs)
                except retry_on:
                    attempt += 1
                    if attempt > retries:
                        raise
                    time.sleep(min(delay, max_delay) * (1.0 + random.random() * jitter))
                    delay *= 2
        return wrapper
    return deco

# =============================
# Tool Interfaces (DI-friendly)
# =============================

@runtime_checkable
class LLM(Protocol):
    def complete(self, prompt: str, *, max_tokens: int = 512, temperature: float = 0.2) -> str: ...

@runtime_checkable
class WebSearch(Protocol):
    def search(self, query: str, *, k: int = 5) -> List[str]: ...

@runtime_checkable
class WebFetcher(Protocol):
    def fetch(self, url: str, *, timeout_s: float = 10.0) -> str: ...

@runtime_checkable
class Embedder(Protocol):
    def embed(self, text: str) -> List[float]: ...

@runtime_checkable
class VectorStore(Protocol):
    def add(self, vectors: List[List[float]], metadatas: List[Dict[str, Any]]) -> None: ...
    def search(self, query_vec: List[float], *, k: int = 5) -> List[Dict[str, Any]]: ...

@runtime_checkable
class Retriever(Protocol):
    def retrieve(self, query: str, *, k: int = 6) -> List[Dict[str, Any]]: ...

@runtime_checkable
class DocLoader(Protocol):
    def load(self, path: Path) -> List[Dict[str, Any]]: ...

# =============================
# Medical-specific helpers
# =============================

CLINICAL_ALLOWLIST = [
    "https://www.who.int",
    "https://www.cdc.gov",
    "https://www.nih.gov",
    "https://pubmed.ncbi.nlm.nih.gov",
    "https://clinicaltrials.gov",
    "https://www.ncbi.nlm.nih.gov",
]

MESH_EXPANSIONS = {
    "myocardial infarction": ["heart attack", "acute coronary syndrome", "STEMI", "NSTEMI"],
    "hypertension": ["high blood pressure", "arterial hypertension"],
    "type 2 diabetes": ["T2D", "adult-onset diabetes", "type II diabetes"],
    "covid-19": ["SARS-CoV-2", "novel coronavirus", "COVID"],
}

EVIDENCE_GRADES = ["Systematic Review/Meta-analysis", "RCT", "Cohort", "Case-Control", "Case Series", "Expert Opinion"]

def expand_terms(topic: str) -> List[str]:
    t = topic.lower()
    extra: List[str] = []
    for k, vals in MESH_EXPANSIONS.items():
        if k in t:
            extra.extend(vals)
    return extra

def pico_from_topic(topic: str) -> Dict[str, str]:
    """
    Very light PICO scaffold from free text.
    P - population/condition, I - intervention, C - comparator, O - outcomes
    """
    # Heuristic splits (improve/replace with LLM in production)
    pop = re.findall(r"(patients? with [^,.;]+|adults? with [^,.;]+|children with [^,.;]+|people with [^,.;]+)", topic, flags=re.I)
    inter = re.findall(r"(treated with [^,.;]+|on [^,.;]+ therapy|receiving [^,.;]+|using [^,.;]+)", topic, flags=re.I)
    comp = re.findall(r"(vs\.? [^,.;]+|compared to [^,.;]+|versus [^,.;]+)", topic, flags=re.I)
    outc = re.findall(r"(mortality|morbidity|recovery|readmission|a1c|blood pressure|symptom relief|survival)", topic, flags=re.I)
    return {
        "P": pop[0] if pop else "",
        "I": inter[0] if inter else "",
        "C": comp[0] if comp else "",
        "O": ", ".join(sorted(set(map(str.lower, outc)))) if outc else "",
    }

PHI_PATTERNS = [
    re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b"),         # phone-like
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I), # email
    re.compile(r"\bMRN[:\s]?\d{5,}\b", re.I),                  # simple MRN token
]

def scrub_phi(text: str) -> str:
    out = text
    for rx in PHI_PATTERNS:
        out = rx.sub("[REDACTED]", out)
    # naive person-name scrub (capitalized First Last)
    out = re.sub(r"\b([A-Z][a-z]+)\s([A-Z][a-z]+)\b", r"\1 [REDACTED]", out)
    return out

def grade_source(url: str) -> str:
    # Prefer clinical/government sources
    if "pubmed" in url or "clinicaltrials" in url:
        return "RCT/Cohort (via index)".upper()
    if "who.int" in url or "cdc.gov" in url or "nih.gov" in url or "ncbi.nlm.nih.gov" in url:
        return "Guideline/Review (Agency)".upper()
    return "Unknown/Lower-tier".upper()

DISCLAIMER = (
    "This synthesis is for informational purposes only and is NOT medical advice. "
    "Consult qualified healthcare professionals for diagnosis or treatment."
)

# =============================
# Simple LLM + Web stubs
# =============================

class SimpleLLM(LLM):
    def complete(self, prompt: str, *, max_tokens: int = 512, temperature: float = 0.2) -> str:
        lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
        head = " ".join(lines[-3:])[:max_tokens] if lines else "N/A"
        return f"[LLM] {head}"

class MedicalSearch(WebSearch):
    """Stub search biased to clinical allowlist domains."""
    def search(self, query: str, *, k: int = 5) -> List[str]:
        terms = "-".join(query.lower().split())
        seeds = []
        for base in CLINICAL_ALLOWLIST:
            seeds.append(f"{base}/{terms}")
        return seeds[:k]

class LocalFetcher(WebFetcher):
    @retry()
    def fetch(self, url: str, *, timeout_s: float = 10.0) -> str:
        # In production: fetch HTML, extract main text (boilerplate removal), then return.
        time.sleep(min(0.05 + random.random() * 0.1, timeout_s))
        # Simulated medically-tilted content
        return (
            f"Document<{url}>: This section summarizes clinical findings about {url.split('/')[-1]}. "
            f"Outcomes include mortality, symptom relief, and readmission. Study type likely RCT or Cohort."
        )

# =============================
# Embeddings & Vector Store
# =============================

_WORD_RE = re.compile(r"[a-z0-9]+")

def _tokenize(text: str) -> List[str]:
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return _WORD_RE.findall(text)

class HashingEmbedder(Embedder):
    def __init__(self, dim: int = 512, seed: int = 23):
        self.dim = dim
        random.seed(seed)

    def _bucket(self, token: str) -> int:
        return (hash(token) & 0x7FFFFFFF) % self.dim

    def embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        toks = _tokenize(text)
        if not toks:
            return vec
        inv = 1.0 / math.sqrt(len(toks))
        for t in toks:
            vec[self._bucket(t)] += inv
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

def _cosine(a: List[float], b: List[float]) -> float:
    return sum(x*y for x, y in zip(a, b))

class MemoryVectorStore(VectorStore):
    def __init__(self):
        self._vecs: List[List[float]] = []
        self._meta: List[Dict[str, Any]] = []

    def add(self, vectors: List[List[float]], metadatas: List[Dict[str, Any]]) -> None:
        self._vecs.extend(vectors)
        self._meta.extend(metadatas)

    def search(self, query_vec: List[float], *, k: int = 5) -> List[Dict[str, Any]]:
        scored = [(_cosine(query_vec, v), m) for v, m in zip(self._vecs, self._meta)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"score": s, **m} for s, m in scored[:k]]

class SimpleRetriever(Retriever):
    def __init__(self, *, embedder: Embedder, store: VectorStore):
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, *, k: int = 6) -> List[Dict[str, Any]]:
        qv = self.embedder.embed(query)
        return self.store.search(qv, k=k)

# =============================
# Chunking & Loaders
# =============================

def chunk_text(text: str, *, chunk_size: int = 600, overlap: int = 80) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks, i = [], 0
    while i < len(words):
        j = min(i + chunk_size, len(words))
        chunks.append(" ".join(words[i:j]))
        if j == len(words): break
        i = max(j - overlap, i + 1)
    return chunks

class MedicalDocLoader(DocLoader):
    """Loads .txt or .md files from a directory (non-recursive)."""
    def load(self, path: Path) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for p in sorted(path.glob("*")):
            if p.suffix.lower() in {".txt", ".md"} and p.is_file():
                txt = scrub_phi(p.read_text(encoding="utf-8", errors="ignore"))
                for idx, ch in enumerate(chunk_text(txt)):
                    items.append({"text": ch, "source": str(p), "chunk_id": idx})
        return items

# =============================
# Domain Model
# =============================

class Quality(Enum):
    LOW = auto()
    MID = auto()
    HIGH = auto()

@dataclass(frozen=True)
class Config:
    max_iters: int = int(os.getenv("AGENT_MAX_ITERS", "3"))
    critique_threshold: Quality = Quality.HIGH
    fetch_timeout_s: float = float(os.getenv("FETCH_TIMEOUT_S", "10"))
    k_results: int = int(os.getenv("SEARCH_TOPK", "5"))
    rag_topk: int = int(os.getenv("RAG_TOPK", "6"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "600"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "80"))

@dataclass
class Artefacts:
    plan: str = ""
    pico: Dict[str, str] = field(default_factory=dict)
    queries: List[str] = field(default_factory=list)
    sources: List[Tuple[str, str]] = field(default_factory=list)  # (url, content)
    indexed_docs: int = 0
    retrieved: List[Dict[str, Any]] = field(default_factory=list)
    analysis: str = ""
    draft: str = ""
    final: str = ""
    critique: str = ""
    quality: Quality = Quality.LOW

@dataclass(frozen=True)
class Context:
    topic: str
    request_id: str
    docs_dir: Optional[str] = None

# =============================
# Timeout
# =============================

@contextlib.contextmanager
def timeout(seconds: float):
    finished = threading.Event()
    def _timeout():
        if not finished.wait(timeout=seconds):
            raise TimeoutError(f"Operation exceeded {seconds}s")
    t = threading.Thread(target=_timeout, daemon=True)
    t.start()
    try:
        yield
    finally:
        finished.set()
        t.join(timeout=seconds + 0.1)

# =============================
# Orchestrator (Medical RAG)
# =============================

class MedicalRAGAgent:
    def __init__(self, *, llm: LLM, search: WebSearch, fetcher: WebFetcher,
                 embedder: Embedder, store: VectorStore, retriever: Retriever,
                 doc_loader: DocLoader, cfg: Config, logger: JsonAdapter):
        self.llm = llm
        self.search = search
        self.fetcher = fetcher
        self.embedder = embedder
        self.store = store
        self.retriever = retriever
        self.doc_loader = doc_loader
        self.cfg = cfg
        self.log = logger

    # ---- Steps ----

    def plan(self, ctx: Context, art: Artefacts) -> None:
        expansions = expand_terms(ctx.topic)
        art.pico = pico_from_topic(ctx.topic)
        plan_prompt = (
            "Create a clinical research plan using PICO for the topic.\n"
            f"Topic: {ctx.topic}\n"
            f"MeSH-like expansions: {expansions}\n"
            f"PICO: {art.pico}\n"
            "Return steps as bullets: scope, search, screening, extraction, synthesis, QA."
        )
        art.plan = self.llm.complete(plan_prompt, max_tokens=256)
        self.log.info("planned", extra={"pico": art.pico, "expansions": expansions})

    def web_search(self, ctx: Context, art: Artefacts) -> None:
        base_q = ctx.topic
        p, i, c, o = art.pico.get("P",""), art.pico.get("I",""), art.pico.get("C",""), art.pico.get("O","")
        seeds = [s for s in [base_q, p, i, c, o] if s]
        if not seeds:
            seeds = [base_q]
        # add clinical operators
        expanded = []
        for s in seeds:
            expanded.append(f"{s} randomized controlled trial site:pubmed.ncbi.nlm.nih.gov")
            expanded.append(f"{s} guideline site:who.int")
            expanded.append(f"{s} surveillance site:cdc.gov")
        art.queries = expanded[:5] or [base_q]
        self.log.info("queries_built", extra={"queries": art.queries})

    def browse(self, ctx: Context, art: Artefacts) -> None:
        results: List[str] = []
        for q in art.queries:
            results.extend(self.search.search(q, k=self.cfg.k_results))
        # de-dupe, keep allowlist bias
        uniq = []
        seen = set()
        for u in results:
            if any(u.startswith(d) for d in CLINICAL_ALLOWLIST) and u not in seen:
                uniq.append(u); seen.add(u)
        uniq = uniq[: self.cfg.k_results] or results[: self.cfg.k_results]
        docs: List[Tuple[str, str]] = []
        for url in uniq:
            with timeout(self.cfg.fetch_timeout_s):
                content = scrub_phi(self.fetcher.fetch(url, timeout_s=self.cfg.fetch_timeout_s))
            docs.append((url, content))
        art.sources = docs
        self.log.info("fetched_sources", extra={"count": len(docs)})

    def index(self, ctx: Context, art: Artefacts) -> None:
        vectors: List[List[float]] = []
        metas: List[Dict[str, Any]] = []

        # Fetched pages
        for url, content in art.sources:
            grade = grade_source(url)
            for idx, chunk in enumerate(chunk_text(content, chunk_size=self.cfg.chunk_size, overlap=self.cfg.chunk_overlap)):
                vectors.append(self.embedder.embed(chunk))
                metas.append({"text": chunk, "source": url, "chunk_id": idx, "grade": grade})

        # Local docs
        if ctx.docs_dir:
            path = Path(ctx.docs_dir)
            if path.exists() and path.is_dir():
                local_docs = self.doc_loader.load(path)
                for item in local_docs:
                    vectors.append(self.embedder.embed(item["text"]))
                    metas.append({**item, "grade": "LOCAL"})

        if vectors:
            self.store.add(vectors, metas)
        art.indexed_docs = len(vectors)
        self.log.info("indexed", extra={"chunks": art.indexed_docs})

    def retrieve(self, ctx: Context, art: Artefacts) -> None:
        bag: List[Dict[str, Any]] = []
        seen = set()
        seeds = [ctx.topic] + art.queries
        for q in seeds:
            for hit in self.retriever.retrieve(q, k=self.cfg.rag_topk):
                key = (hit.get("source"), hit.get("chunk_id"))
                if key not in seen:
                    bag.append(hit); seen.add(key)
        # Prefer higher-grade evidence
        grade_order = {g.upper(): i for i, g in enumerate(["SYSTEMATIC REVIEW/META-ANALYSIS","RCT","COHORT","CASE-CONTROL","CASE SERIES","EXPERT OPINION","GUIDELINE/REVIEW (AGENCY)","RCT/COHORT (VIA INDEX)","LOCAL","UNKNOWN/LOWER-TIER"])}
        bag.sort(key=lambda r: grade_order.get(str(r.get("grade","")).upper(), 999))
        art.retrieved = bag[: self.cfg.rag_topk]
        self.log.info("retrieved", extra={"count": len(art.retrieved)})

    def analyze(self, ctx: Context, art: Artefacts) -> None:
        # Evidence map + conflict detection
        evidence = []
        outcomes = []
        for i, r in enumerate(art.retrieved, 1):
            src = r.get("source", "")
            txt = r.get("text", "")
            grd = r.get("grade", "UNKNOWN")
            evidence.append(f"[{i}] {src} :: {grd}\n{txt}")
            if re.search(r"\bmortality|readmission|a1c|blood pressure|survival|symptom relief\b", txt, re.I):
                outcomes.append((i, src))
        conflicts = "YES" if len(set(s for _, s in outcomes)) > 1 else "NO"
        prompt = (
            "Synthesize clinical evidence with sections: Key Findings, Evidence Table ([n] -> insight), "
            f"Conflicts={conflicts}, Gaps, and Risk-of-Bias notes. Use cautious, non-prescriptive language.\n\n" +
            "\n\n".join(evidence)[:5000]
        )
        art.analysis = self.llm.complete(prompt, max_tokens=512)
        self.log.info("analysis_done", extra={"conflicts": conflicts})

    def write(self, ctx: Context, art: Artefacts) -> None:
        prompt = (
            f"Write a concise medical literature synthesis for '{ctx.topic}'. "
            "Include: Executive Summary (<=120 words), Methods (PICO, sources), Findings (with [n] citations), "
            "Limitations, and a Disclaimer. Avoid recommendations; use cautious language. "
            "Base ONLY on this analysis:\n" + art.analysis[:3500] + "\n\n" + DISCLAIMER
        )
        art.draft = self.llm.complete(prompt, max_tokens=700)
        self.log.info("draft_written")

    def critique(self, ctx: Context, art: Artefacts) -> None:
        prompt = (
            "Act as a clinical reviewer. Score quality HIGH/MID/LOW and list 3 fixes that: "
            "1) Improve evidence clarity, 2) Reduce implied clinical recommendations, 3) Strengthen limitations.\n"
            f"Draft:\n{art.draft[:3500]}"
        )
        verdict = self.llm.complete(prompt, max_tokens=200).upper()
        q = Quality.HIGH if "HIGH" in verdict else Quality.MID if "MID" in verdict else Quality.LOW
        art.critique = verdict
        art.quality = q
        self.log.info("critique_done", extra={"quality": q.name})

    def improve(self, ctx: Context, art: Artefacts) -> None:
        prompt = (
            "Apply the reviewer fixes conservatively. Keep citations [n], maintain guardrails (no medical advice), "
            "and strengthen limitations and uncertainty language.\n"
            f"Reviewer:\n{art.critique}\n---\nDraft:\n{art.draft}"
        )
        art.draft = self.llm.complete(prompt, max_tokens=700)
        self.log.info("draft_improved")

    def finalize(self, ctx: Context, art: Artefacts) -> None:
        prompt = "Polish into final copy. Retain DISCLAIMER and cautious tone. Remove placeholders:\n" + art.draft
        final = self.llm.complete(prompt, max_tokens=700)
        art.final = f"{final}\n\nDISCLAIMER: {DISCLAIMER}"
        self.log.info("finalized")

    # ---- Run ----

    def run(self, ctx: Context) -> Artefacts:
        art = Artefacts()
        self.plan(ctx, art)
        self.web_search(ctx, art)
        self.browse(ctx, art)
        self.index(ctx, art)
        self.retrieve(ctx, art)
        self.analyze(ctx, art)

        iters = 0
        while iters < self.cfg.max_iters:
            self.write(ctx, art)
            self.critique(ctx, art)
            if art.quality.value >= self.cfg.critique_threshold.value:
                break
            self.improve(ctx, art)
            iters += 1
            self.log.info("iterate", extra={"iter": iters})

        self.finalize(ctx, art)
        return art

# =============================
# CLI
# =============================

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Industrial Medical RAG Agent (single-file)")
    parser.add_argument("topic", help="Clinical/medical research question (free text)")
    parser.add_argument("--rid", default=str(int(time.time() * 1000)), help="Request id for logs")
    parser.add_argument("--docs-dir", type=str, default=os.getenv("DOCS_DIR", ""), help="Optional local docs dir (.txt/.md)")
    parser.add_argument("--max-iters", type=int, default=int(os.getenv("AGENT_MAX_ITERS", "3")))
    parser.add_argument("--k", type=int, default=int(os.getenv("SEARCH_TOPK", "5")), help="Top-K search results")
    parser.add_argument("--rag-topk", type=int, default=int(os.getenv("RAG_TOPK", "6")), help="Top-K retrieved chunks")
    args = parser.parse_args(argv)

    logger = get_logger(args.rid)
    cfg = Config(max_iters=args.max_iters, k_results=args.k, rag_topk=args.rag_topk)

    embedder = HashingEmbedder(dim=512)
    store = MemoryVectorStore()
    retriever = SimpleRetriever(embedder=embedder, store=store)

    agent = MedicalRAGAgent(
        llm=SimpleLLM(),
        search=MedicalSearch(),
        fetcher=LocalFetcher(),
        embedder=embedder,
        store=store,
        retriever=retriever,
        doc_loader=MedicalDocLoader(),
        cfg=cfg,
        logger=logger,
    )

    def handle_sigint(signum, frame):
        logger.info("signal_interrupt", extra={"signal": signum})
        sys.exit(130)
    signal.signal(signal.SIGINT, handle_sigint)

    ctx = Context(topic=args.topic, request_id=args.rid, docs_dir=args.docs_dir or None)
    artefacts = agent.run(ctx)

    print(json.dumps({"rid": args.rid, "output": dataclasses.asdict(artefacts)}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
