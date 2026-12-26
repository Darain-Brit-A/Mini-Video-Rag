# Mini Video RAG

> Ask a video a question, see the evidence, and jump to the moment it was said.

Mini Video RAG turns a recording with speech into a searchable, timestamped knowledge base. It runs on your own CPU. An LLM is optional.

- **Answers with receipts**: every answer links to its timestamp, and one click plays the video from there.
- **Refuses off-topic questions**: if no passage is relevant enough, it says so. Questions close to the topic can still slip through (see Evaluation).
- **Index once**: videos are stored in a local library, identified by content.
- **Measured**: retrieval and refusal quality are scored on labeled questions.

## Quickstart

Needs Python 3.10 or newer. FFmpeg on PATH is used if present, otherwise a bundled copy.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux, activate with `source .venv/bin/activate`.

Open <http://localhost:8501>, upload a video and press **Build index**. The first run downloads the models.

No video handy? On Windows, `python generate_sample_video.py` creates a narrated one in `data/videos/`.

## How it works

```mermaid
flowchart TD
    V[Video] -->|FFmpeg| A[16 kHz mono audio]
    A -->|faster-whisper + VAD| S[Timestamped segments]
    S -->|whole segments, ~60 words, 1 overlap| C[Chunks]
    C -->|all-MiniLM-L6-v2| F[(FAISS)]
    C --> K[(BM25)]
    Q[Question] --> F
    Q --> K
    F -->|reciprocal rank fusion| R[Top 10 candidates]
    K --> R
    R -->|cross-encoder reranker| T[Top-k evidence]
    T --> G{Best score >= threshold?}
    G -- No --> N[Refuse]
    G -- Yes --> W[Quote the best sentence, or ask an LLM]
```

| Stage | File | Why |
|---|---|---|
| Transcription | `src/transcription.py` | Whisper with voice activity detection gives text with start and end times. |
| Chunking | `src/chunking.py` | Never splits a segment, so timestamps stay exact. Short chunks keep one topic each. |
| Retrieval | `src/retrieval.py` | FAISS finds meaning, BM25 finds exact words and names, fusion merges their rankings. British spellings and misheard names are respelled to match the transcript. |
| Reranking | `src/embeddings.py` | A cross-encoder reads question and passage together. Its score also drives refusal. |
| Answering | `src/generation.py` | Without a key, the most relevant sentence is quoted verbatim. "What is this video about?" style questions skip search: the LLM summarises the transcript, or without one the opening is quoted and labelled as such. |
| Storage | `src/pipeline.py` | One folder per video under `data/library/`, keyed by a content hash. |

## Evaluation

```powershell
python eval/run_eval.py
```

Three narrated lectures (3 to 4 minutes each, synthetic voice, transcribed with Whisper `small`) with labeled answerable and unanswerable questions: 19 + 10 on **dev** and **test**, 20 + 10 on **holdout**. The refusal threshold was picked on dev. The holdout lecture was added after the threshold and chunk size were fixed, and neither was changed in response to it.

| Metric | Dev | Test | Holdout |
|---|---|---|---|
| Recall@1 | 89% | 95% | 95% |
| Recall@3 | 89% | 100% | 95% |
| Mean reciprocal rank | 90% | 97% | 95% |
| Answerable questions answered | 100% | 100% | 100% |
| Quoted text contains the answer | 68% | 89% | 90% |
| Unanswerable questions refused | 90% | 80% | **60%** |

Refusal is the weak part. Off-topic questions are reliably refused, but "How long does baked bread stay fresh?" asked of a baking video is not: the reranker measures whether a passage is on the topic, not whether it answers. On holdout, 4 of 10 unanswerable questions were accepted. Accepted answers scoring below 0 are labeled **Weak match** in the app; across the three lectures that flags 5 of the 7 wrongly accepted questions, and also 11 of 58 good ones.

Read all of this as indicative, not as a benchmark: the sets are small (one question moves a score by 5 to 10 points), the lectures and questions were written for this project, the speech is clean synthetic audio, and the chunk size was compared with the test lecture visible. Real recordings with noise or accents have not been measured.

### Known limits

- Near-topic questions the video does not answer are often accepted (above). With an LLM, the prompt tells it to refuse; this has not been measured against a real model.
- Short or indirect wording can be refused although the video covers it, such as "How often should I lubricate?" for a video that says "oil the chain".
- Misheard words are only respelled when they are capitalised names or known British spellings.
- The quoted sentence is sometimes next to the answer rather than containing it. The evidence list shows the whole passage.
- Only speech is searched. Slides and on-screen text are not read.
- Browsers may not play `.mkv` or `.avi`; search and transcript still work.

## Configuration

Copy `.env.example` to `.env`. Everything is optional.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | empty | Enables LLM-phrased answers. |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model name. |
| `OPENAI_BASE_URL` | OpenAI | Any compatible server, such as Ollama at `http://localhost:11434/v1`. |
| `WHISPER_MODEL` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3`. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Semantic search model. |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranking and refusal model. |

For non-English videos, set both search models to multilingual ones:

```env
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
RERANKER_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
```

The refusal threshold depends on the reranker, so adjust the sidebar slider if you change it. Multilingual quality has not been measured here.

## Privacy and security

- Videos, transcripts and indexes stay in `data/`, which git ignores.
- With an LLM enabled, your question and the retrieved passages are sent to that API. Asking what the video is about, or for a summary, sends the transcript (thinned if very long). The video file is never sent.
- The app has no login and listens only on `127.0.0.1`. Do not expose it without adding authentication.

## Development

```powershell
pip install -r requirements-dev.txt
pytest
ruff check .
```

Tests use small fake models, so they run in seconds and download nothing.

## Viva / presentation guide

| Question | Answer |
|---|---|
| What is RAG? | Retrieve relevant evidence first, then answer from that evidence only. |
| Why both embeddings and BM25? | Embeddings match paraphrases; BM25 matches exact names and numbers. |
| What is reciprocal rank fusion? | Each ranking gives a passage `1/(60 + rank)`; the sums are sorted, so the two score scales never need comparing. |
| Why add a cross-encoder? | An embedding compresses question and passage separately. A cross-encoder reads them together, which is more accurate but too slow for every passage, so it only reorders the top candidates. |
| Why normalise vectors for `IndexFlatIP`? | The inner product of unit vectors is their cosine similarity. |
| Why can it still answer a question the video does not cover? | The reranker was trained to rank relevant passages, not to decide whether they contain the answer. No single threshold separates the two. |
| How is hallucination limited? | A relevance threshold, verbatim quoting by default, and a strict prompt when an LLM is used. It reduces the risk and does not remove it. |

## License

This project is intended for academic, research and demonstration purposes.
