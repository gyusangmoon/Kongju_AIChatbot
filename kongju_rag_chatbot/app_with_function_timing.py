import json
import os
import re
from pathlib import Path

import time

t0 = time.perf_counter()
import requests
print(f"requests import: {time.perf_counter() - t0:.2f}초")

t0 = time.perf_counter()
import streamlit as st
print(f"streamlit import: {time.perf_counter() - t0:.2f}초")

t0 = time.perf_counter()
from rag_core import KongjuRetriever
print(f"rag_core import: {time.perf_counter() - t0:.2f}초")

t0 = time.perf_counter()
from times_profiler import start
start()
print(f"profiler 시작: {time.perf_counter() - t0:.2f}초")


# ============================================================
# Streamlit 설정
# ============================================================

st.set_page_config(
    page_title="공주대학교 학생소식 RAG 챗봇",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 공주대학교 학생소식 RAG 챗봇")


OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434/api/chat"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:1.5b"
)

INDEX_DIR = Path("kongju_rag/faiss_index")


# ============================================================
# Retriever는 한 번만 로딩
# ============================================================

@st.cache_resource
def load_retriever():
    return KongjuRetriever(
        index_dir=INDEX_DIR,
        top_k=3
    )


def ollama_stream(messages):
    """
    Ollama /api/chat의 streaming NDJSON 응답을
    Streamlit에서 한 토큰씩 표시합니다.
    """

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": 0.1
        }
    }

    with requests.post(
        OLLAMA_URL,
        json=payload,
        stream=True,
        timeout=300
    ) as response:

        response.raise_for_status()

        for line in response.iter_lines():
            if not line:
                continue

            data = json.loads(
                line.decode("utf-8")
            )

            message = data.get("message", {})
            content = message.get("content", "")

            if content:
                yield content

            if data.get("done"):
                break


SYSTEM_PROMPT = """
너는 공주대학교 학생소식 전문 AI 챗봇이다.

반드시 아래 규칙을 지켜라.

1. 제공된 [문서]의 내용만 근거로 답변한다.
2. 문서에 없는 내용을 추측해서 만들지 않는다.
3. 답을 찾을 수 없으면
   "제공된 공주대학교 학생소식 문서에서 확인할 수 없습니다."
   라고 답한다.
4. 질문과 관련된 내용을 간결하고 이해하기 쉽게 설명한다.
5. 날짜, 신청기간, 장소, 대상, 제출서류 등은 문서의 표현을 최대한 유지한다.
6. 답변 마지막에는  참고한 문서의 제목을 [참고 문서] 형식으로 표시한다.
"""


def make_messages(question, context):
    user_prompt = f"""
다음은 공주대학교 학생소식 RAG 검색 결과이다.

===== 검색 결과 =====
{context}
===== 검색 결과 끝 =====

사용자 질문:
{question}

아래 원칙을 반드시 지켜 답변하라.
- 문서에 명시된 사실만 답하고, 문서에 없는 정보는 추측하지 않는다.
- 과목과 학년, 학과와 전공 여부처럼 관계가 필요한 정보는 문서에 그 관계가 직접 적힌 경우에만 답한다.
- 검색된 문서가 질문의 대상과 맞지 않으면, 그 문서의 내용을 억지로 연결하지 않는다.
- 답변의 각 핵심 사실 뒤에 근거 문서 번호를 [문서 1] 형식으로 표시한다.
- 근거 문서 번호는 위 검색 결과의 문서 번호만 사용한다.
- 근거가 부족하면 정확히 다음 문장으로 답한다:
  "검색된 문서에서 해당 내용을 확인할 수 없습니다."
"""

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]


def is_greeting(question):
    """Common greetings should not be sent to document retrieval."""
    normalized = re.sub(r"[\s!！?？.,。~]+", "", question).lower()
    greetings = {
        "안녕", "안녕하세요", "안녕하십니까", "반가워요", "반갑습니다",
        "좋은아침", "하이", "헬로"
    }
    return normalized in greetings


def make_search_query(question):
    """Expand common Korean shorthand and curriculum wording for retrieval."""
    query = question.strip()
    aliases = {
        "컴공과": "컴퓨터공학과",
        "컴공": "컴퓨터공학과",
        "컴퓨터공학과": "컴퓨터공학과 전공",
    }
    for short, expanded in aliases.items():
        if short in query and expanded not in query:
            query += f" {expanded}"
    if any(term in query for term in ("교과목 체계", "교육과정", "전공 과목")):
        query += " 학년별 이수 교과목 전공 교육과정표"
    return query


def diversify_results(results, max_chunks_per_post=2):
    """Avoid filling the context with many chunks from one announcement."""
    selected = []
    counts = {}
    for result in results:
        metadata = result.get("metadata", {})
        source_key = (
            metadata.get("post_id")
            or metadata.get("url")
            or metadata.get("file_name")
            or metadata.get("title")
            or f"unknown-{len(selected)}"
        )
        if counts.get(source_key, 0) >= max_chunks_per_post:
            continue
        selected.append(result)
        counts[source_key] = counts.get(source_key, 0) + 1
    return selected


def numbered_context(results):
    """Attach stable citation numbers and source titles to retrieved chunks."""
    sections = []
    for index, result in enumerate(results, start=1):
        metadata = result.get("metadata", {})
        title = metadata.get("title") or metadata.get("file_name") or "제목 없음"
        sections.append(
            f"[문서 {index}] 제목: {title}\n"
            f"내용:\n{result.get('text', '')}"
        )
    return "\n\n".join(sections)


# ============================================================
# 세션 상태
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# 사이드바
# ============================================================

with st.sidebar:
    st.header("⚙️ 설정")

    top_k = st.slider(
        "검색 Chunk 수",
        min_value=1,
        max_value=10,
        value=3
    )

    st.write(f"LLM: `{OLLAMA_MODEL}`")

    if st.button("🗑️ 대화 초기화"):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.markdown(
        """
### 파이프라인

**1. Crawling**
- Playwright
- Crawl4AI

**2. Parsing**
- LlamaParse

**3. Chunking**
- RecursiveCharacterTextSplitter

**4. Embedding**
- HuggingFace
- multilingual-e5-base

**5. Vector DB**
- FAISS

**6. RAG**
- Similarity Search
- Context 구성
- LLM

**7. UI**
- Streamlit
"""
    )


# ============================================================
# 이전 대화 출력
# ============================================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            sources = message.get("sources", [])

            if sources:
                with st.expander("📚 참고 문서"):
                    for source in sources:
                        title = (
                            source["metadata"].get("title")
                            or source["metadata"].get("file_name")
                            or "문서"
                        )

                        st.markdown(
                            f"- **{title}** "
                            f"(유사도: {source['score']:.4f})"
                        )

                        url = source["metadata"].get("url")

                        if url:
                            st.markdown(
                                f"  - [게시글 열기]({url})"
                            )


# ============================================================
# 질문 입력
# ============================================================

question = st.chat_input(
    "공주대학교 학생소식에 대해 질문하세요."
)

if question:

    # 사용자 메시지
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # 인사말은 검색 문서와 섞지 않고 바로 응답합니다.
    if is_greeting(question):
        answer = "안녕하세요! 공주대학교 학생소식에 대해 궁금한 점을 질문해 주세요."
        with st.chat_message("assistant"):
            st.markdown(answer)
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": []
        })
        st.stop()

    # Retriever 확인
    try:
        retriever = load_retriever()
    except Exception as error:
        with st.chat_message("assistant"):
            st.error(
                "FAISS 인덱스를 찾을 수 없습니다.\n\n"
                "먼저 `python rag_pipeline.py`를 실행해 "
                "크롤링부터 FAISS 생성까지 완료하세요.\n\n"
                f"오류: {error}"
            )
        st.stop()

    # ========================================================
    # STEP 6. RAG 검색
    # ========================================================

    with st.chat_message("assistant"):

        with st.spinner("🔎 관련 문서를 검색하는 중..."):
            candidates = retriever.search(
                make_search_query(question),
                top_k=max(top_k * 4, 12)
            )
            results = diversify_results(candidates)[:top_k]

        if not results:
            answer = (
                "관련 문서를 찾지 못했습니다. "
                "질문을 조금 더 구체적으로 입력해 주세요."
            )

            st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": []
            })

            st.stop()

        context = numbered_context(results)

        messages = make_messages(
            question,
            context
        )

        # ====================================================
        # STEP 7. LLM Streaming
        # ====================================================

        st.write("🤖 답변 생성 중...")

        answer_placeholder = st.empty()
        full_answer = ""
        llm_failed = False

        try:
            for token in ollama_stream(messages):
                full_answer += token
                answer_placeholder.markdown(
                    full_answer + "▌"
                )

            answer_placeholder.markdown(
                full_answer
            )

        except requests.exceptions.ConnectionError:
            llm_failed = True
            full_answer = (
                "Ollama 서버에 연결할 수 없습니다.\n\n"
                "Windows에서 다음 명령으로 Ollama가 실행되어 있는지 확인하세요:\n\n"
                "`ollama serve`\n\n"
                f"그리고 모델 `{OLLAMA_MODEL}`이 설치되어 있는지 확인하세요."
            )
            answer_placeholder.error(full_answer)

        except Exception as error:
            llm_failed = True
            full_answer = f"LLM 호출 중 오류가 발생했습니다: {error}"
            answer_placeholder.error(full_answer)

        # 모델이 실제 문서 번호를 인용하지 않으면 근거 없는 답변으로 취급합니다.
        cited_numbers = {
            int(number)
            for number in re.findall(r"\[문서\s*(\d+)\]", full_answer)
            if 1 <= int(number) <= len(results)
        }
        cited_results = [
            result for index, result in enumerate(results, start=1)
            if index in cited_numbers
        ]
        if not cited_results and not llm_failed:
            full_answer = "검색된 문서에서 해당 내용을 확인할 수 없습니다."
            answer_placeholder.markdown(full_answer)

        # ====================================================
        # 참고 문서
        # ====================================================

        if cited_results:
            with st.expander("📚 답변에 인용된 참고 문서"):
                for result in cited_results:

                    metadata = result["metadata"]

                    title = (
                        metadata.get("title")
                        or metadata.get("file_name")
                        or "문서"
                    )

                    st.markdown(f"### {title}")

                    st.caption(
                        f"유사도: {result['score']:.4f} | "
                        f"post_id: {metadata.get('post_id', '')}"
                    )

                    st.write(result["text"][:1500])

                    url = metadata.get("url")

                    if url:
                        st.markdown(f"[원문 게시글 열기]({url})")

        st.session_state.messages.append({
            "role": "assistant",
            "content": full_answer,
            "sources": cited_results
        })


