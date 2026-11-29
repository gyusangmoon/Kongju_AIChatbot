"""공주대학교 학생소식 RAG 챗봇 (Streamlit UI).

실행 (어느 폴더에서 실행해도 됨):
    streamlit run kongju_rag_chatbot/app.py
"""

import os
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

from chat_logic import (
    NO_ANSWER,
    answer_lookup,
    answer_recent,
    answer_timeline,
    build_context,
    classify,
    list_ollama_models,
    make_messages,
    match_label,
    needs_detail,
    ollama_stream,
    postprocess_answer,
    qa_question_text,
    retrieve_for_qa,
    source_entry,
)
from rag_core import DEFAULT_INDEX_DIR, KongjuRetriever


load_dotenv(Path(__file__).resolve().parent.parent / ".env")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
INDEX_DIR = Path(os.getenv("KONGJU_INDEX_DIR", DEFAULT_INDEX_DIR))


st.set_page_config(
    page_title="공주대학교 학생소식 RAG 챗봇",
    page_icon="🎓",
    layout="wide",
)
st.title("🎓 공주대학교 학생소식 RAG 챗봇")


@st.cache_resource(show_spinner=False)
def load_retriever():
    return KongjuRetriever(index_dir=INDEX_DIR)


@st.cache_data(ttl=60, show_spinner=False)
def installed_models():
    return list_ollama_models(OLLAMA_URL)


# ============================================================
# 세션 상태
# ============================================================

st.session_state.setdefault("messages", [])
# 직전 답변에서 보여준 게시글(후속 질문 "그 내용은?"의 대상)
st.session_state.setdefault("last_post_ids", [])


# ============================================================
# 검색 모델 선로딩 (첫 질문에서 오래 기다리지 않도록)
# ============================================================

retriever = None
retriever_error = None
try:
    if not st.session_state.get("retriever_warmed"):
        with st.status("검색 모델을 준비하는 중입니다. 첫 실행은 시간이 걸릴 수 있습니다.",
                       expanded=False) as status:
            retriever = load_retriever()
            status.update(label="검색 모델 준비 완료", state="complete")
        st.session_state.retriever_warmed = True
    else:
        retriever = load_retriever()
except Exception as error:  # 인덱스가 없을 때 등
    retriever_error = error


# ============================================================
# 사이드바
# ============================================================

with st.sidebar:
    st.header("⚙️ 설정")

    top_k = st.slider("참고할 게시글 수", min_value=1, max_value=5, value=3)

    min_similarity = st.slider(
        "최소 벡터 유사도",
        min_value=0.70,
        max_value=0.95,
        value=0.80,
        step=0.01,
        help=(
            "벡터 검색 결과 중 이 값보다 낮은 것은 버립니다. "
            "multilingual-e5 점수는 대부분 0.80~0.92에 몰려 있으므로 너무 높이면 "
            "관련 문서까지 빠집니다. 키워드가 일치한 게시글은 이 값과 무관하게 검색됩니다."
        ),
    )

    models = installed_models()
    if models:
        default_index = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
        ollama_model = st.selectbox("LLM (Ollama)", models, index=default_index)
        if DEFAULT_MODEL not in models:
            st.caption(f"⚠️ .env의 `{DEFAULT_MODEL}`이 설치되어 있지 않아 다른 모델을 사용합니다.")
    else:
        ollama_model = DEFAULT_MODEL
        st.warning("Ollama 서버에 연결할 수 없습니다. `ollama serve`를 확인하세요.")

    if st.button("🗑️ 대화 초기화"):
        st.session_state.messages = []
        st.session_state.last_post_ids = []
        st.rerun()

    if retriever is not None:
        st.caption(
            f"게시글 {len(retriever.posts):,}건 · 청크 {len(retriever.chunks):,}개 · "
            f"데이터 기준일 {retriever.latest_date:%Y.%m.%d}"
        )

    st.divider()
    st.markdown(
        """
### 파이프라인
**1. Crawling** – Playwright, Crawl4AI
**2. Parsing** – LlamaParse (첨부파일)
**3. Chunking** – RecursiveCharacterTextSplitter
**4. Embedding** – multilingual-e5-base
**5. Vector DB** – FAISS
**6. 검색** – 벡터 + 키워드(IDF) 하이브리드, 최신 글 우대
**7. 생성** – Ollama LLM (문서 번호 인용)
**8. UI** – Streamlit

### 이렇게 물어보세요
- 최근에 올라온 소식이 뭐야?
- 그 내용은 뭔데? / 2번 글 자세히 알려줘
- 해외연수 글은 언제 올라와? 자격은?
- 국가장학금 2차 신청 기간이 언제야?
- 상명대 앵커사업단
"""
    )


# ============================================================
# 출력 도우미
# ============================================================

def render_sources(sources, title="📚 참고 게시글"):
    if not sources:
        return
    with st.expander(title, expanded=False):
        for number, source in enumerate(sources, start=1):
            meta = " · ".join(
                x for x in (source.get("date"), source.get("author"), source.get("label")) if x
            )
            st.markdown(f"**{number}. {source['title']}**")
            if meta:
                st.caption(meta)
            if source.get("excerpt"):
                st.text(source["excerpt"])
            if source.get("url"):
                st.markdown(f"[원문 게시글 열기]({source['url']})")


def finish(answer, sources, post_ids=None):
    """답변을 기록하고, 후속 질문 대상 게시글을 갱신한다."""
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
    ids = post_ids if post_ids is not None else [s["post_id"] for s in sources if s.get("post_id")]
    if ids:
        st.session_state.last_post_ids = ids


# ============================================================
# 이전 대화
# ============================================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("sources", []))


# ============================================================
# 질문 처리
# ============================================================

question = st.chat_input("공주대학교 학생소식에 대해 질문하세요.")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        intent = classify(question, st.session_state.last_post_ids)

        if intent == "greeting":
            answer = (
                "안녕하세요! 공주대학교 학생소식 챗봇입니다. "
                "최근 소식, 특정 공지의 신청 기간·대상, 첨부파일 내용, "
                "어떤 공지가 보통 언제 올라오는지 등을 물어보세요."
            )
            st.markdown(answer)
            finish(answer, [], post_ids=[])
            st.stop()

        if retriever is None:
            st.error(
                "FAISS 인덱스를 불러오지 못했습니다. 먼저 `python rag_pipeline.py`로 "
                f"인덱스를 만드세요.\n\n경로: `{INDEX_DIR}`\n\n오류: {retriever_error}"
            )
            st.stop()

        # ---------- LLM 없이 답할 수 있는 의도 ----------
        if intent == "recent":
            answer, sources = answer_recent(question, retriever)
            st.markdown(answer)
            render_sources(sources)
            finish(answer, sources)
            st.stop()

        prefix = ""
        if intent == "timeline":
            with st.spinner("🔎 과거 게시 시기를 분석하는 중..."):
                timeline_answer, timeline_sources = answer_timeline(question, retriever)
            if timeline_answer and not needs_detail(question):
                st.markdown(timeline_answer)
                render_sources(timeline_sources)
                finish(timeline_answer, timeline_sources)
                st.stop()
            if timeline_answer:
                # "언제 올라와? + 자격은?" → 시기 통계 뒤에 RAG 답변을 이어 붙인다.
                prefix = timeline_answer + "\n\n---\n\n"
                st.markdown(prefix)
            else:
                intent = "qa"

        if intent == "lookup":
            with st.spinner("🔎 키워드와 일치하는 게시글을 찾는 중..."):
                lookup_answer, lookup_sources = answer_lookup(question, retriever)
            if lookup_answer:
                st.markdown(lookup_answer)
                render_sources(lookup_sources)
                finish(lookup_answer, lookup_sources)
                st.stop()
            intent = "qa"

        # ---------- RAG + LLM ----------
        with st.spinner("🔎 관련 문서를 검색하는 중..."):
            results, max_chars = retrieve_for_qa(
                question, intent, retriever, top_k, min_similarity,
                st.session_state.last_post_ids,
            )

        if not results:
            answer = prefix + NO_ANSWER + " (관련 게시글을 찾지 못했습니다.)"
            st.markdown(answer)
            finish(answer, [], post_ids=[])
            st.stop()

        context = build_context(results, retriever, max_chars=max_chars)
        messages = make_messages(qa_question_text(question, intent), context)

        status_line = st.empty()
        status_line.caption(f"🤖 `{ollama_model}`로 답변 생성 중...")
        answer_placeholder = st.empty()
        generated = ""
        llm_failed = False
        try:
            for token in ollama_stream(messages, OLLAMA_URL, ollama_model):
                generated += token
                answer_placeholder.markdown(generated + "▌")
        except requests.exceptions.ConnectionError:
            llm_failed = True
            generated = (
                "Ollama 서버에 연결할 수 없습니다. `ollama serve`가 실행 중인지, "
                f"모델 `{ollama_model}`이 설치되어 있는지 확인하세요."
            )
        except Exception as error:
            llm_failed = True
            generated = f"LLM 호출 중 오류가 발생했습니다: {error}"
        status_line.empty()

        sources = [
            {**source_entry(r, match_label(r)),
             "excerpt": retriever.chunks[r["chunks"][0][0]]["clean_text"][:300] if r["chunks"] else ""}
            for r in results
        ]

        if llm_failed:
            answer_placeholder.error(generated)
            answer = prefix + generated
            render_sources(sources, "📚 검색된 게시글 (LLM 없이 직접 확인하세요)")
            finish(answer, sources)
            st.stop()

        answer, cited, mode = postprocess_answer(generated.strip(), sources)
        answer_placeholder.markdown(answer)
        answer = prefix + answer

        if mode == "근거 부족":
            # 모델이 답을 못 찾았어도 검색된 게시글은 보여 주어 사용자가 직접 확인할 수 있게 한다.
            render_sources(sources, "📚 검색된 게시글 (답변 근거로는 사용되지 않음)")
            finish(answer, sources)
        else:
            title = "📚 답변 근거 게시글" if mode == "인용" else "📚 검색된 게시글"
            render_sources(cited, title)
            # 후속 질문 대상은 검색 순서를 유지(번호 지칭이 화면과 맞도록)
            finish(answer, cited, post_ids=[s["post_id"] for s in cited])
