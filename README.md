# Mini Video RAG

> Ask a video a question, see the evidence, and jump to the moment it was said.

Mini Video RAG turns a recording with speech into a searchable, timestamped knowledge base. It runs on your own CPU. An LLM is optional.

- **Answers with receipts**: every answer links to its timestamp, and one click plays the video from there.
- **Refuses instead of guessing**: if no passage is relevant enough, it says so.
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
| Retrieval | `src/retrieval.py` | FAISS finds meaning, BM25 finds exact words and names, fusion merges their rankings. |
| Reranking | `src/embeddings.py` | A cross-encoder reads question and passage together. Its score also drives refusal. |
| Answering | `src/generation.py` | Without a key, the most relevant sentence is quoted verbatim. |
| Storage | `src/pipeline.py` | One folder per video under `data/library/`, keyed by a content hash. |

## Evaluation

```powershell
python eval/run_eval.py
```

Two narrated lectures (about 4 minutes each, synthetic voice, transcribed with Whisper `small`) with 19 answerable and 10 unanswerable questions each. The refusal threshold was picked on **dev**; **test** was not used to pick it.

| Metric | Dev | Test | Previous version (dev / test) |
|---|---|---|---|
| Recall@1 | 89% | 95% | 84% / 74% |
| Recall@3 | 89% | 100% | 89% / 100% |
| Mean reciprocal rank | 90% | 97% | 88% / 87% |
| Answerable questions answered | 100% | 100% | 95% / 63% |
| Quoted text contains the answer | 68% | 89% | 79% / 58% |
| Unanswerable questions refused | 90% | 80% | 50% / 60% |

The previous version quoted a whole chunk of up to 150 words; this one quotes a single sentence.

Read these as indicative, not as a benchmark: the set is small (one question moves a score by 5 to 10 points), the speech is clean synthetic audio, and the chunk size was compared with the test lecture visible. Real recordings with noise or accents will do worse.

### Known limits

- A question that is close to the topic but not covered ("What is the world speed record on a bicycle?") can still pass the threshold. Without an LLM you then get a related but non-answering quote. With an LLM, the prompt tells it to refuse.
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
- With an LLM enabled, your question and the retrieved passages are sent to that API. The video is not.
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
| How is hallucination limited? | A relevance threshold, verbatim quoting by default, and a strict prompt when an LLM is used. It reduces the risk and does not remove it. |

## License

This project is intended for academic, research and demonstration purposes.
