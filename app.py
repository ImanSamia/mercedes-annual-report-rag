"""Mercedes-Benz Annual Report 2025 assistant: a small RAG chatbot.

R - Retrieve: hybrid search (meaning + keywords) over chunks labelled with their
    chapter titles, then a cross-encoder re-ranks the top 30 down to the best 8.
A - Augment:  put those chunks, with page numbers and sections, into the prompt.
G - Generate: Gemini writes an answer that uses only those chunks and cites pages.

Retrieval evaluation on 16 test questions (hit rate @8 / MRR):
  vector only 81% / 0.51  ->  this pipeline 94% / 0.63
"""
import json
import re

import numpy as np
import streamlit as st
from google import genai
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

DEFAULT_MODEL = "gemini-3.8-flash"  # fallback if it errors: "gemini-3.5-flash"
TOP_K = 8
IDK = "I don't know - the 2025 Annual Report excerpts I found don't cover that."
REPORT_URL = (
    "https://group.mercedes-benz.com/documents/investors/reports/annual-report/"
    "mercedes-benz/mercedes-benz-annual-report-2025-incl-combined-management-report-mbg-ag.pdf"
)

st.set_page_config(page_title="Mercedes-Benz Annual Report 2025 Assistant", page_icon="📊")


POOL = 30  # how many candidates the re-ranker looks at


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def search_text(chunk):
    """The version of a chunk used for SEARCHING: its chapter path + its text."""
    return f"Section: {chunk.get('section', '')}. {chunk['text']}"


@st.cache_resource
def load_index():
    """Load chunks, their embeddings, the keyword index and both models once."""
    with open("chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load("embeddings.npy")  # embeddings of search_text(chunk)
    bm25 = BM25Okapi([tokenize(search_text(c)) for c in chunks])
    model = SentenceTransformer("all-MiniLM-L6-v2")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return chunks, embeddings, bm25, model, reranker


@st.cache_resource
def get_client():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


def retrieve(question, chunks, embeddings, bm25, model, reranker, k=TOP_K, pool=POOL):
    """R: hybrid search for `pool` candidates, then re-rank them and keep the best k."""
    # 1. meaning search (vectors)
    q = model.encode([question], normalize_embeddings=True)[0]
    vector_rank = np.argsort(embeddings @ q)[::-1][:50]
    # 2. keyword search (BM25)
    keyword_rank = np.argsort(bm25.get_scores(tokenize(question)))[::-1][:50]
    # 3. merge both rankings with Reciprocal Rank Fusion
    fused = {}
    for ranking in (vector_rank, keyword_rank):
        for r, i in enumerate(ranking):
            fused[int(i)] = fused.get(int(i), 0) + 1 / (60 + r + 1)
    candidates = sorted(fused, key=fused.get, reverse=True)[:pool]
    # 4. the cross-encoder reads question + chunk together and re-scores each candidate
    scores = reranker.predict([(question, search_text(chunks[i])) for i in candidates])
    order = np.argsort(scores)[::-1][:k]
    # keep the re-ranker score with each chunk so we can inspect retrieval quality
    return [dict(chunks[candidates[j]], score=float(scores[j])) for j in order]


def build_prompt(question, hits):
    """A: put the retrieved chunks, labelled with page numbers, into the prompt."""
    context = "\n\n".join(
        f"[page {h['page']} | {h.get('section', '')}] {h['text']}" for h in hits
    )
    return f"""You answer questions about the Mercedes-Benz Group Annual Report 2025.
Use ONLY the excerpts below. Cite the page for every fact, like (p. 47).
If the excerpts do not contain the answer, say exactly:
"{IDK}"

Excerpts:
{context}

Question: {question}"""


FALLBACK_MODEL = "gemini-3.5-flash"


def ask(question):
    """Run the full RAG pipeline and return (answer, retrieved chunks).
    If Gemini is busy (e.g. 503 high demand), try a fallback model; the retrieved
    chunks are always returned so the debug view still works."""
    hits = retrieve(question, *load_index())
    prompt = build_prompt(question, hits)
    primary = st.secrets.get("GEMINI_MODEL", DEFAULT_MODEL)
    error = None
    for model_name in dict.fromkeys([primary, FALLBACK_MODEL]):  # no duplicates
        try:
            response = get_client().models.generate_content(  # G: generate
                model=model_name, contents=prompt
            )
            return response.text, hits
        except Exception as e:  # busy, quota or other API error: try the next model
            error = e
    return f"Sorry, Gemini is unavailable right now, please try again in a minute. ({error})", hits


def cited_pages(answer, hits):
    """Find the page numbers the answer cites, e.g. "(p. 48, p. 75)" or "(pp. 48, 49)".
    Keep only pages that were really retrieved, so a made-up page number is never shown."""
    retrieved = {h["page"] for h in hits}
    cited = set()
    for group in re.findall(r"\bpp?\.\s*([\d,\s–-]+)", answer):
        cited.update(int(n) for n in re.findall(r"\d+", group))
    return sorted(cited & retrieved)


def show_retrieved(hits):
    """Debug view: every chunk that was sent to Gemini, in ranked order, with its score.
    Lets us tell a RETRIEVAL problem (right page missing here) from a GENERATION problem
    (right page is here but the answer still misses it)."""
    with st.expander(f"🔍 Retrieved chunks (debug): top {len(hits)}"):
        for rank, h in enumerate(hits, start=1):
            st.markdown(
                f"**#{rank} · page {h['page']} · re-rank score {h.get('score', 0):.2f}**  \n"
                f"*{h.get('section', '')}*"
            )
            st.text(h["text"])


def show_sources(answer, hits):
    if IDK in answer:  # no sources for a refusal
        return
    pages = cited_pages(answer, hits)
    if not pages:
        return
    with st.expander("Sources cited in this answer"):
        for page in pages:
            snippet = next(h["text"] for h in hits if h["page"] == page)[:300]
            st.markdown(f"**[Page {page}]({REPORT_URL}#page={page})**: {snippet}...")


# ---------------- Page layout ----------------
st.title("📊 Mercedes-Benz Annual Report 2025 Assistant")
st.caption(
    "Ask questions about the Mercedes-Benz Group Annual Report 2025. Answers cite report pages. "
    "Student project, not affiliated with or endorsed by Mercedes-Benz Group AG."
)

with st.sidebar:
    st.header("Try asking")
    st.markdown(
        "- How many cars did Mercedes-Benz sell in 2025?\n"
        "- What was the Group's revenue and EBIT?\n"
        "- What are the CO₂ reduction targets?\n"
        "- How many employees does the Group have?\n"
        "- What is the price of a C-Class? *(should say I don't know)*"
    )
    st.markdown(f"[Read the full report (PDF)]({REPORT_URL})")
    debug = st.toggle("Show retrieved chunks (debug)")
    if st.button("Clear chat"):
        st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("hits"):
            show_sources(msg["content"], msg["hits"])
            if debug:
                show_retrieved(msg["hits"])

question = st.chat_input("Ask about the 2025 Annual Report...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the report..."):
                answer, hits = ask(question)
        except Exception as e:  # show API or quota errors instead of crashing
            answer, hits = f"Sorry, something went wrong: {e}", []
        st.markdown(answer)
        if hits:
            show_sources(answer, hits)
            if debug:
                show_retrieved(hits)
    st.session_state.messages.append({"role": "assistant", "content": answer, "hits": hits})
