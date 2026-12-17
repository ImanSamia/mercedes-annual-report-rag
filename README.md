# 📊 Mercedes-Benz Annual Report 2025 Assistant

**A RAG (Retrieval-Augmented Generation) chatbot that answers questions about the 409-page Mercedes-Benz Group Annual Report 2025, cites the report pages behind every answer, and says "I don't know" when the report doesn't cover the question.**

**Retrieval quality, measured on a 16-question test set: hit rate 81% → 94%, MRR 0.51 → 0.63** after adding hybrid search, chapter-aware chunks and a re-ranker ([details](#improving-retrieval-a-measured-experiment)).

🔗 **Live demo:** [https://cej4g4ame8zcpkfxfu3w6s.streamlit.app](https://mercedes-report-rag.streamlit.app/)

> ⚠️ Independent student project. Not affiliated with or endorsed by Mercedes-Benz Group AG.
> Data source: the publicly available [Mercedes-Benz Group Annual Report 2025](https://group.mercedes-benz.com/investors/reports-news/annual-reports/2025/), which includes the CSRD Sustainability Statement.

---

## Table of contents
- [Why I built this](#why-i-built-this)
- [Demo](#demo)
- [How it works](#how-it-works)
- [Key design decisions](#key-design-decisions)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Run it locally](#run-it-locally)
- [Rebuild the index](#rebuild-the-index)
- [Deploy](#deploy)
- [Improving retrieval: a measured experiment](#improving-retrieval-a-measured-experiment)
- [Testing so far](#testing-so-far)
- [Limitations](#limitations)
- [Next steps](#next-steps)
- [What I learned](#what-i-learned)
- [License and acknowledgements](#license-and-acknowledgements)

---

## Why I built this

Large language models are fluent, but on their own they can't be trusted with company-specific facts: they don't know the latest figures and they may make numbers up. **RAG** fixes this by first *retrieving* the relevant passages from a trusted document and then asking the model to answer *only* from those passages.

I wanted hands-on experience building a complete RAG system on a large, real-world corporate document where accuracy and traceable sources matter, such as financial results and sustainability reporting. An annual report is a good test: it's long (409 pages), dense, full of numbers, and every answer can be checked against a page.

---

## Demo

<img width="959" height="438" alt="Screenshot 2026-12-17 155056" src="https://github.com/user-attachments/assets/ddd6f244-cf8a-465b-8928-cdf0146e8373" />


| Question | Answer (summarised) |
|---|---|
| *How many vehicles did Mercedes-Benz Cars sell in 2025?* | **1,801,291 vehicles**, with page citations. ✅ Verified against the report (−9% vs. 1,983,403 in 2024). |
| *What is the price of a C-Class in Singapore?* | *"I don't know - the 2025 Annual Report excerpts I found don't cover that."* ✅ Correctly refuses instead of making up a number. |

More questions to try:
- What was the Group's revenue and EBIT in 2025?
- How many employees does the Mercedes-Benz Group have?
- What are the CO₂ reduction targets?
- What share of vehicles sold were electrified?

---

## How it works

The system has two parts: **indexing**, done once offline in Google Colab, and **question answering**, done live in the Streamlit app.

```mermaid
flowchart TD
    subgraph OFFLINE["1 · Offline indexing (Google Colab, done once)"]
        A[Annual Report 2025 PDF<br/>409 pages] --> B[Extract text page by page<br/>pypdf]
        B --> C[Clean repeated header lines]
        C --> D[Split into chunks<br/>1,000 chars, 200 overlap<br/>each tagged with its page number]
        D --> H[Label each chunk with its chapter path<br/>from the PDF's bookmarks, e.g.<br/>Corporate Profile > Business model]
        H --> E[Embed labelled chunks<br/>all-MiniLM-L6-v2, 384 dims]
        E --> F[(chunks.json<br/>embeddings.npy<br/>1,613 chunks)]
    end

    subgraph ONLINE["2 · Question answering (Streamlit app)"]
        Q[User question] --> V[Vector search<br/>meaning]
        Q --> K[BM25 keyword search<br/>exact words and numbers]
        F --> V
        F --> K
        V --> RRF[Reciprocal Rank Fusion<br/>top 30 candidates]
        K --> RRF
        RRF --> RR[Cross-encoder re-ranker<br/>reads question + chunk together]
        RR --> T[Top 8 chunks<br/>with page and chapter]
        T --> P[Prompt: use ONLY these excerpts,<br/>cite pages, else say I don't know]
        P --> G[Google Gemini<br/>gemini-3.8-flash, falls back<br/>to gemini-3.5-flash on errors]
        G --> R[Answer + clickable source pages]
    end
```

### R · A · G in plain language

| Step | What happens | Where in `app.py` |
|---|---|---|
| **R**etrieve | Two searches run side by side: **vector search** (the question becomes 384 numbers capturing its meaning, compared with every chunk) and **BM25 keyword search** (strong on exact terms like "EBIT" or "1,801,291"). Their rankings are merged with Reciprocal Rank Fusion into 30 candidates, then a **cross-encoder re-ranker** reads the question and each candidate together and keeps the best 8. Every chunk is labelled with its chapter (e.g. *Corporate Profile > Business model*), which helps both searches find the right section. | `retrieve()` |
| **A**ugment | Those 8 chunks are pasted into the prompt, each labelled `[page N | chapter]`, together with strict rules: use only these excerpts, cite pages, and say "I don't know" if the answer isn't there. | `build_prompt()` |
| **G**enerate | Gemini writes the answer from the excerpts. The app shows it with expandable sources that link to the exact page of the official PDF. | `ask()` |

---

## Key design decisions

- **Chunks of 1,000 characters with 200 characters of overlap.** Small chunks make retrieval precise, and the overlap means a sentence cut at a chunk boundary still appears whole in the neighbouring chunk.
- **A page number on every chunk.** This makes citations possible, so every answer can be checked against the original report.
- **`all-MiniLM-L6-v2` embedding model.** It's free and fast, runs on a normal CPU, and needs no API key. Vectors are normalised, so a dot product equals cosine similarity.
- **Hybrid search + re-ranking** (added after measuring, see below): vectors catch meaning, keywords catch exact numbers and names, and the re-ranker fixes the ordering.
- **Chapter-aware chunks:** the PDF's own bookmarks give every page a chapter path, which is prepended to each chunk for searching. A chunk about the business model now *says* it is about the business model.
- **NumPy instead of a vector database.** 1,613 vectors fit easily in memory, and a single matrix multiplication searches all of them in milliseconds. That keeps the system simple and easy to explain. A vector database (FAISS, Chroma, pgvector) is the upgrade path for many documents.
- **A precomputed index.** Embedding the whole report takes about 3 minutes on a CPU, so it's done once in Colab and saved. The app only embeds the user's question.
- **Grounded prompt with a fixed "I don't know" sentence.** This reduces hallucinations. Because the refusal sentence is fixed, the app can detect it and hide the source list.
- **Model fallback:** if Gemini returns an error (e.g. 503 "high demand"), the app retries with a second model, so a demo doesn't fail.
- **Debug view:** a sidebar switch shows every retrieved chunk with its page, chapter and score, to tell retrieval problems from generation problems.
- **Google Gemini free tier.** It costs nothing for a prototype. The model name can be changed without touching code through the `GEMINI_MODEL` secret.
- **Secrets never in code.** The API key is read from `st.secrets` (Streamlit secrets) and never committed.

---

## Tech stack

| Purpose | Tool |
|---|---|
| PDF text extraction | `pypdf` |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector search | `NumPy` |
| Keyword search | `rank_bm25` |
| Re-ranking | `sentence-transformers` CrossEncoder (`ms-marco-MiniLM-L-6-v2`) |
| LLM | Google Gemini API (`google-genai`) |
| Web app | `Streamlit` |
| Hosting | Streamlit Community Cloud |
| Experimentation | Google Colab |

---

## Project structure

```
.
├── app.py              # Streamlit chatbot: retrieve → augment → generate
├── build_index.ipynb   # Colab notebook: PDF → chunks → embeddings
├── evaluate_retrieval.ipynb  # Colab notebook: test set + retrieval experiments
├── chunks.json         # 1,613 text chunks, each with its page number and chapter path
├── embeddings.npy      # 1,613 × 384 embedding matrix (one row per chunk)
├── requirements.txt    # Python dependencies
├── .gitignore          # keeps secrets and the PDF out of git
└── README.md
```

---

## Run it locally

1. **Clone the repo**
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>
   ```
2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Add your Gemini API key.** Get a free key at [Google AI Studio](https://aistudio.google.com/apikey), then create `.streamlit/secrets.toml`:
   ```toml
   GEMINI_API_KEY = "your-key-here"
   # optional: GEMINI_MODEL = "gemini-3.5-flash"
   ```
4. **Run**
   ```bash
   streamlit run app.py
   ```

---

## Rebuild the index

`chunks.json` and `embeddings.npy` are already included. To rebuild them, for example for a newer report:

1. Download the official PDF from the [Mercedes-Benz investor site](https://group.mercedes-benz.com/investors/reports-news/annual-reports/2025/).
2. Open `build_index.ipynb` in Google Colab and upload the PDF.
3. Run all cells. They extract the text, chunk it, embed it, and download the two files.
4. Replace the files in the repo.

---

## Deploy

On [Streamlit Community Cloud](https://share.streamlit.io):
1. Sign in with GitHub and click **Create app**.
2. Choose this repository and set the main file to `app.py`.
3. Under **Advanced settings**, choose Python 3.12 and add the secret `GEMINI_API_KEY = "your-key-here"`.
4. Click **Deploy**.

---

## Improving retrieval: a measured experiment

**The problem.** Asked *"what is Mercedes-benz core business?"*, the first version answered "I don't know", although the answer is in the report (p. 22, *Business model*: "one of the largest providers of high-end cars and premium vans").

**Step 1: diagnose.** I added a debug view showing the 8 retrieved chunks. Page 22 was not among them, so this was a **retrieval** problem, not a generation problem. Three causes were visible:
- All similarity scores were bunched between 0.66 and 0.68, so there was no confident match.
- Lists of subsidiary companies ranked highly just because they repeat "Mercedes-Benz".
- The report uses **"Core" as a product category** (Top-End / Core / Entry), and the CEO letter even says *"The 'Core' segment remains the backbone of our business"*, so "core business" is genuinely ambiguous.

**Step 2: measure.** I built a test set of 16 questions, each paired with an exact phrase from the report that answers it. For each question I check whether a retrieved chunk contains that phrase:
- **Hit rate @8:** share of questions whose answer is in the top 8 chunks.
- **MRR (Mean Reciprocal Rank):** rewards ranking the answer high (rank 1 = 1.0, rank 2 = 0.5, missed = 0).

**Step 3: try one change at a time.**

| Setup | Hit rate @8 | MRR | Notes |
|---|---|---|---|
| Vector search (original) | 13/16 (81%) | 0.51 | misses exact numbers (EBIT, "40 new models") and the core-business question |
| Keyword search (BM25) only | 11/16 (69%) | 0.41 | good on numbers, but floods results with common words like "employees" |
| Hybrid (vector + BM25, RRF) | 13/16 (81%) | 0.52 | fixed the number questions but lost two others: a trade-off, not a free win |
| Vector + chapter titles | 14/16 (88%) | 0.54 | chapter labels from the PDF bookmarks help find the right section |
| Hybrid + chapter titles | 13/16 (81%) | 0.59 | correct chunks ranked much higher |
| **Hybrid + chapter titles + re-ranker (final)** | **15/16 (94%)** | **0.63** | **the coach's question: missed → rank 2** |

**Result.** The same question now returns a grounded answer citing p. 22 (business model), p. 35 (segments) and p. 26, and it even explains the ambiguity of the "Core" product category.

**Honest caveats.**
- 16 questions is a small test set, and some were written while investigating these failures, so the numbers are indicative, not definitive.
- One question ("What are Scope 3 emissions?", answered in a footnote) dropped out of the top 8 with the final setup.
- The re-ranker adds about a second per question and about 90 MB of model download on first start.

---

## Testing so far

Manual testing so far:
- ✅ **Factual question:** "How many vehicles did Mercedes-Benz Cars sell in 2025?" returned **1,801,291**, which I checked against the report.
- ✅ **Out-of-scope question:** "What is the price of a C-Class in Singapore?" returned "I don't know" instead of a made-up price.
- ✅ **The coach's question** ("what is Mercedes-benz core business?") now answers correctly with page citations. See the experiment above.

---

## Limitations

- Covers **one document** (the 2025 report). Figures change in later reports.
- PDF **tables become flattened text**, so questions about complex tables may be less reliable.
- Uses a small, general-purpose embedding model.
- The retrieval test set is small (16 questions), and answer quality (generation) is not yet scored automatically.
- **No conversation memory**: each question is answered on its own.
- Subject to Gemini **free-tier rate limits**.

---

## Next steps

- [x] ~~Hybrid search (BM25 + vectors) and a re-ranker~~ (done, see the experiment above)
- [x] ~~Retrieval evaluation set~~ (16 questions; next: grow it to 50+ and keep a held-out set)
- [ ] **Answer-quality evaluation:** check the generated answers too, not just retrieval.
- [ ] **Query expansion:** rewrite vague questions into several searches.
- [ ] **Stronger embedding model**, such as the bge or e5 families.
- [ ] **Table-aware PDF parsing** for financial tables.
- [ ] **Multiple reports** (2024 vs. 2025) for year-over-year comparison questions.
- [ ] **Conversation memory** for follow-up questions.
- [ ] **Vector database** (FAISS, Chroma or pgvector) to scale to many documents.

---

## What I learned

- **Chunking is a trade-off:** chunks that are too big blur the search, and chunks that are too small lose context. Overlap helps keep sentences whole.
- **Embeddings enable search by meaning, not keywords.** They are also weaker on exact numbers, which is why hybrid search exists.
- **Measure before and after every change.** Hybrid search looked like an obvious win but traded some questions for others. Only the test set showed that.
- **Debug before fixing:** looking at the retrieved chunks showed the real causes (ambiguous wording, noisy pages) instead of guessing.
- **Prompt design controls hallucination:** clear rules, labelled sources and a fixed refusal sentence make answers grounded and checkable.
- **Precomputing the index** separates slow offline work from fast online answers.
- **Deploying an LLM app safely** means keeping API keys in secrets, never in code.

---

## License and acknowledgements

- Code: MIT License (see `LICENSE`).
- Report content © Mercedes-Benz Group AG, used here for educational, non-commercial purposes only. The report PDF itself is not included in this repository.
