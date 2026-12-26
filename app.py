"""Streamlit dashboard: ask a video a question and jump to the moment that answers it."""

import html
import os
import re
from contextlib import nullcontext

import streamlit as st
from dotenv import load_dotenv

from src.embeddings import EmbeddingModel, Reranker
from src.generation import (
    DEFAULT_THRESHOLD,
    WEAK_MATCH,
    generate_answer,
    is_overview,
    overview_answer,
)
from src.pipeline import VIDEO_SUFFIXES, delete_video, index_video, list_videos, open_video
from src.utils import format_timestamp, to_srt

load_dotenv()
st.set_page_config(page_title="Mini Video RAG", page_icon="◈", layout="wide")

st.markdown(
    """
    <style>
    .stButton button[kind="tertiary"] p { text-align: left; }
    .block-container { max-width: 1400px; padding-top: 3.2rem; }
    .card { border: 1px solid #dce3db; border-left: 4px solid #1c6b5e; background: #fff;
            padding: .9rem 1.1rem; margin-bottom: .4rem; line-height: 1.6; white-space: pre-wrap; }
    .answer { background: #17221f; color: #f4f6f1; border-left-color: #c9f17c; font-size: 1.08rem; }
    .refused { border-left-color: #e8755f; }
    .meta { font-size: .76rem; color: #5d6963; font-family: monospace; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_models() -> tuple[EmbeddingModel, Reranker]:
    return EmbeddingModel(), Reranker()


@st.cache_resource(show_spinner="Opening video…", max_entries=4)
def load_video(video_id: str):
    return open_video(video_id, *load_models())


def card(text: str, style: str = "") -> None:
    # Transcript and model output are untrusted. st.markdown is unsafe for them even when
    # escaped: a blank line ends the HTML block and the rest is parsed as Markdown,
    # including images that call other servers. st.html has no Markdown step.
    st.html(f'<div class="card {style}">{html.escape(text)}</div>')


def seek(seconds: float) -> None:
    clicks = st.session_state.get("seek", (0, 0))[1]
    st.session_state.seek = (int(seconds), clicks + 1)


def move_player(seconds: int, click: int) -> None:
    # st.video only seeks when start_time changes, so choosing the same moment twice
    # did nothing. This drives the player directly; `click` makes each request unique.
    st.html(
        f"""<script>
        (() => {{  // click {click}
          const video = document.querySelector("video");
          if (!video) return;
          const go = () => {{ video.currentTime = {seconds}; video.play().catch(() => {{}}); }};
          video.readyState ? go() : video.addEventListener("loadedmetadata", go, {{ once: true }});
          video.scrollIntoView({{ block: "nearest" }});
        }})();
        </script>""",
        unsafe_allow_javascript=True,
    )


def clock(seconds: float) -> str:
    """MM:SS, with hours only when the video is that long."""
    return format_timestamp(seconds).removeprefix("00:")


def escape_markdown(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|~$:])", r"\\\1", text)


def play_button(seconds: float, key: str, label: str = "") -> None:
    st.button(f"▶ {label or clock(seconds)}", key=key, on_click=seek, args=(seconds,))


def video_changed() -> None:
    st.session_state.pop("seek", None)


state = st.session_state
state.setdefault("history", {})

# ---------- sidebar: library, upload, settings ----------
with st.sidebar:
    st.title("◈ Mini Video RAG")
    st.caption("Ask a video. See the evidence. Jump to the moment.")

    uploaded = st.file_uploader("Add a video", type=[suffix.lstrip(".") for suffix in VIDEO_SUFFIXES])
    whisper_models = ["tiny", "base", "small", "medium", "large-v3"]
    configured = os.getenv("WHISPER_MODEL", "small")
    if configured not in whisper_models:
        whisper_models.append(configured)
    whisper_model = st.selectbox(
        "Transcription model",
        whisper_models,
        index=whisper_models.index(configured),
        help="Larger models are more accurate and slower.",
    )
    if uploaded and st.button("Build index", type="primary", width="stretch"):
        progress = st.progress(0.0, "Starting")
        try:
            state.selected = index_video(
                uploaded.getvalue(),
                uploaded.name,
                load_models()[0],
                whisper_model,
                lambda stage, fraction: progress.progress(fraction, stage),
            )
            # The same file may just have been transcribed again with another model.
            load_video.clear()
            state.history.pop(state.selected, None)
            video_changed()
        except Exception as error:
            st.error(f"Processing failed: {error}")
        progress.empty()

    library = {meta["id"]: meta for meta in list_videos()}
    video_id = None
    if library:
        if state.get("selected") not in library:
            state.selected = next(iter(library))
        video_id = st.selectbox(
            "Library",
            list(library),
            key="selected",
            format_func=lambda item: library[item]["name"],
            on_change=video_changed,
        )
        with st.popover("Delete this video"):
            st.write("Removes the stored copy, transcript and index.")
            if st.button("Delete permanently"):
                delete_video(video_id)
                load_video.clear()
                state.history.pop(video_id, None)
                video_changed()
                st.rerun()

    st.divider()
    top_k = st.slider("Passages to retrieve", 1, 5, 3)
    threshold = st.slider(
        "Refusal threshold",
        -11.0,
        3.0,
        DEFAULT_THRESHOLD,
        0.5,
        help="Minimum reranker score. Raise it to refuse more often, lower it to answer more often.",
    )
    has_key = bool(os.getenv("OPENAI_API_KEY", "").strip())
    use_llm = st.toggle(
        "Phrase answers with an LLM",
        value=has_key,
        disabled=not has_key,
        help="Sends your question and the retrieved passages to the configured API. "
        "Asking for a summary sends the transcript, thinned if very long. "
        "Off: the answer is a sentence quoted from the video, computed locally."
        if has_key
        else "Set OPENAI_API_KEY in .env to enable.",
    )

# ---------- main ----------
if video_id is None:
    st.header("Add a video to begin")
    st.write(
        "Upload a recording with clear speech in the sidebar, then press **Build index**. "
        "It is transcribed and indexed on this computer, and stays in your library for next time."
    )
    st.caption("The first run downloads the speech and search models.")
    st.stop()

try:
    video = load_video(video_id)
except Exception as error:
    st.error(f"Could not open this video: {error}. Delete it and add it again.")
    st.stop()

if not video.language.lower().startswith("en") and "multilingual" not in video.store.embedder.model_name:
    st.warning(
        f"Detected language: {video.language}. The default search models are English-only; "
        "see the README for multilingual settings."
    )

watch, ask = st.columns([1.2, 1], gap="large")

with watch:
    st.video(str(video.video_path))
    if video.video_path.suffix in (".mkv", ".avi"):
        st.caption("Your browser may not play this format. Search and transcript still work.")

    transcript_tab, export_tab = st.tabs(["Transcript", "Export"])
    with transcript_tab:
        query = st.text_input("Filter transcript", placeholder="Type a word to filter").strip().lower()
        matches = [(i, s) for i, s in enumerate(video.transcript) if query in s["text"].lower()]
        with st.container(height=360):
            if not matches:
                st.caption("No lines match.")
            for number, segment in matches:
                # Button labels are Markdown, so the spoken text is escaped first.
                st.button(
                    f"**{clock(segment['start'])}** · {escape_markdown(segment['text'])}",
                    key=f"line-{video_id}-{number}",
                    on_click=seek,
                    args=(segment["start"],),
                    type="tertiary",
                )
    with export_tab:
        st.download_button("Subtitles (.srt)", to_srt(video.transcript), f"{video.name}.srt")
        st.download_button(
            "Transcript (.txt)",
            "\n".join(f"[{format_timestamp(s['start'])}] {s['text']}" for s in video.transcript),
            f"{video.name}.txt",
        )

with ask:
    with st.form("question_form", clear_on_submit=True):
        question = st.text_input("Question", placeholder="Ask about something said in the video")
        submitted = st.form_submit_button("Ask", type="primary")

    history = state.history.setdefault(video_id, [])
    if submitted and question.strip():
        try:
            with st.spinner("Searching the video…"):
                if is_overview(question):
                    evidence = []
                    answer = overview_answer(question.strip(), video.transcript, use_llm)
                else:
                    evidence = video.store.search(question.strip(), top_k)
                    answer = generate_answer(
                        question.strip(), evidence, video.store.reranker, threshold, use_llm
                    )
            history.insert(0, (question.strip(), answer, evidence))
        except Exception as error:
            st.error(f"Search failed: {error}")

    if not history:
        st.caption(f"{len(video.store.chunks)} passages indexed. Answers come only from this video.")
    else:
        question, answer, evidence = history[0]
        st.markdown(f"**{escape_markdown(question)}**")
        card(answer.text, "answer refused" if answer.refused else "answer")
        if answer.note:
            st.warning(answer.note)
        if answer.mode == "extractive" and not answer.refused and evidence and answer.confidence < WEAK_MATCH:
            st.caption("⚠ Weak match. This may be on the same topic without answering your question.")
        if answer.start is not None:
            play_button(answer.start, "answer-play", f"Watch at {clock(answer.start)}")
        if answer.refused:
            st.caption("The closest passages are below, in case you want to check for yourself.")

        if evidence and evidence[0]["query"] != question:
            st.caption(f"Matched to the transcript's spelling: {escape_markdown(evidence[0]['query'])}")

        with st.expander("Retrieved evidence", expanded=not answer.refused) if evidence else nullcontext():
            for rank, item in enumerate(evidence, start=1):
                st.markdown(
                    f'<div class="meta">#{rank} · {format_timestamp(item["start"])} – '
                    f'{format_timestamp(item["end"])} · relevance {item["score"]:.1f} · '
                    f'similarity {item["similarity"]:.2f}</div>',
                    unsafe_allow_html=True,
                )
                card(item["text"])
                play_button(item["start"], f"evidence-{rank}")

        if len(history) > 1:
            with st.expander(f"Earlier questions ({len(history) - 1})"):
                for past_question, past_answer, _ in history[1:]:
                    st.html(f'<div class="meta">{html.escape(past_question)}</div>')
                    card(past_answer.text)

# Last on the page, so the invisible element it adds cannot push anything down.
if "seek" in state:
    move_player(*state.seek)
