# 📊 Mercedes-Benz Annual Report 2025 Assistant

**A RAG (Retrieval-Augmented Generation) chatbot that answers questions about the 409-page Mercedes-Benz Group Annual Report 2025, cites the report pages behind every answer, and says "I don't know" when the report doesn't cover the question.**

🔗 **Live demo:** https://mercedes-report-rag.streamlit.app/ 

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
<img width="959" height="440" alt="image" src="https://github.com/user-attachments/assets/d9533e69-8409-45c6-a2c6-6f077499259d" />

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
        D --> E[Embed each chunk<br/>all-MiniLM-L6-v2, 384 dims]
        E --> F[(chunks.json<br/>embeddings.npy<br/>1,613 chunks)]
    end

    subgraph ONLINE["2 · Question answering (Streamlit app)"]
        Q[User question] --> QE[Embed question<br/>same model]
        QE --> S[Similarity search<br/>dot product vs. 1,613 vectors]
        F --> S
        S --> T[Top 8 chunks<br/>labelled with page numbers]
        T --> P[Prompt: use ONLY these excerpts,<br/>cite pages, else say I don't know]
        P --> G[Google Gemini<br/>gemini-3.8-flash]
        G --> R[Answer + clickable source pages]
    end
```

### R · A · G in plain language

| Step | What happens | Where in `app.py` |
|---|---|---|
| **R**etrieve | The question is turned into a vector (a list of 384 numbers that captures its meaning). We compare it with the vectors of all 1,613 report chunks and keep the 8 most similar, even if they use different words than the question. | `retrieve()` |
| **A**ugment | Those 8 chunks are pasted into the prompt, each labelled `[page N]`, together with strict rules: use only these excerpts, cite pages, and say "I don't know" if the answer isn't there. | `build_prompt()` |
| **G**enerate | Gemini writes the answer from the excerpts. The app shows it with expandable sources that link to the exact page of the official PDF. | `ask()` |

---

## Key design decisions

- **Chunks of 1,000 characters with 200 characters of overlap.** Small chunks make retrieval precise, and the overlap means a sentence cut at a chunk boundary still appears whole in the neighbouring chunk.
- **A page number on every chunk.** This makes citations possible, so every answer can be checked against the original report.
- **`all-MiniLM-L6-v2` embedding model.** It's free and fast, runs on a normal CPU, and needs no API key. Vectors are normalised, so a dot product equals cosine similarity.
- **NumPy instead of a vector database.** 1,613 vectors fit easily in memory, and a single matrix multiplication searches all of them in milliseconds. That keeps the system simple and easy to explain. A vector database (FAISS, Chroma, pgvector) is the upgrade path for many documents.
- **A precomputed index.** Embedding the whole report takes about 3 minutes on a CPU, so it's done once in Colab and saved. The app only embeds the user's question.
- **Grounded prompt with a fixed "I don't know" sentence.** This reduces hallucinations. Because the refusal sentence is fixed, the app can detect it and hide the source list.
- **Google Gemini free tier.** It costs nothing for a prototype. The model name can be changed without touching code through the `GEMINI_MODEL` secret.
- **Secrets never in code.** The API key is read from `st.secrets` (Streamlit secrets) and never committed.

---

## Tech stack

| Purpose | Tool |
|---|---|
| PDF text extraction | `pypdf` |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector search | `NumPy` |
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
├── chunks.json         # 1,613 text chunks, each with its page number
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

## Testing so far

Manual testing so far:
- ✅ **Factual question:** "How many vehicles did Mercedes-Benz Cars sell in 2025?" returned **1,801,291**, which I checked against the report.
- ✅ **Out-of-scope question:** "What is the price of a C-Class in Singapore?" returned "I don't know" instead of a made-up price.
- 🔍 **Retrieval observation:** for the sales question, vector search ranked the business-results pages highly, but the exact sentence was just outside the top 5. That's why the app passes the **top 8** chunks to the LLM. It also shows a known weakness of pure vector search on number-heavy text (see Next steps).

---

## Limitations

- Covers **one document** (the 2025 report). Figures change in later reports.
- PDF **tables become flattened text**, so questions about complex tables may be less reliable.
- Uses a small, general-purpose embedding model, with **no keyword search and no re-ranking**.
- **No automated evaluation** yet; testing has been manual.
- **No conversation memory**: each question is answered on its own.
- Subject to Gemini **free-tier rate limits**.

---

## Next steps

- [ ] **Evaluation set:** about 30 questions with known answers and pages, measuring retrieval hit rate (is the right page in the top k?) and answer accuracy.
- [ ] **Hybrid search:** combine BM25 keyword search with vector search, which helps with exact numbers and names, and add a re-ranker.
- [ ] **Stronger embedding model**, such as the bge or e5 families.
- [ ] **Table-aware PDF parsing** for financial tables.
- [ ] **Multiple reports** (2024 vs. 2025) for year-over-year comparison questions.
- [ ] **Conversation memory** for follow-up questions.
- [ ] **Vector database** (FAISS, Chroma or pgvector) to scale to many documents.

---

## What I learned

- **Chunking is a trade-off:** chunks that are too big blur the search, and chunks that are too small lose context. Overlap helps keep sentences whole.
- **Embeddings enable search by meaning, not keywords.** They are also weaker on exact numbers, which is why hybrid search exists.
- **Prompt design controls hallucination:** clear rules, labelled sources and a fixed refusal sentence make answers grounded and checkable.
- **Precomputing the index** separates slow offline work from fast online answers.
- **Deploying an LLM app safely** means keeping API keys in secrets, never in code.

---

## License and acknowledgements

- Code: MIT License (see `LICENSE`).
- Report content © Mercedes-Benz Group AG, used here for educational, non-commercial purposes only. The report PDF itself is not included in this repository.
