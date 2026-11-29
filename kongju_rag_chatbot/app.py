import json
import os
import re
from pathlib import Path

import requests
import streamlit as st

from rag_core import KongjuRetriever, build_context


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


def has_repeated_sentence(text):
    counts = {}
    for sentence in re.split(r"(?<=[.!?。！？])\s*", text):
        key = re.sub(r"\s+", "", sentence).strip()
        if len(key) >= 8:
            counts[key] = counts.get(key, 0) + 1
            if counts[key] >= 2:
                return True
    return False


def ollama_stream(messages):
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": 0.1,
            "repeat_penalty": 1.2,
            "num_predict": 256,
        }
    }
    generated = ""
    with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=300) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            data = json.loads(line.decode("utf-8"))
            content = data.get("message", {}).get("content", "")
            if content:
                candidate = generated + content
                if has_repeated_sentence(candidate):
                    break
                generated = candidate
                yield content
            if data.get("done"):
                break

SYSTEM_PROMPT = """
너는 공주대학교 학생소식 전문 AI 챗봇이다.

제공된 게시글에 다른 대학명이 포함되어 있어도, 게시글에 명시된 내용이면 답변할 수 있다.
답변은 최대 3문장으로 작성하고 같은 문장을 반복하지 않는다.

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

검색 결과를 근거로 답변하라.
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


def find_keyword_results(question, retriever, limit=3):
    """Find indexed chunks containing the user's meaningful exact keywords."""
    stop_words = {
        "알려줘", "알려주세요", "알려주", "무엇", "뭐야", "관련", "내용",
        "정보", "질문", "찾아줘", "안내", "에", "가", "은", "는",
        "와", "과", "을", "를", "좀", "해줘", "해주세요",
    }
    terms = []
    for term in re.findall(r"[가-힣A-Za-z0-9]+", question):
        term = term.strip()
        if len(term) > 1 and term not in stop_words and term not in terms:
            terms.append(term)
    if not terms:
        return []

    found = []
    counts = {}
    for chunk in retriever.chunks:
        metadata = chunk.get("metadata", {})
        title = metadata.get("title", "") or ""
        searchable = " ".join((
            title,
            metadata.get("author", "") or "",
            chunk.get("text", "") or "",
        )).casefold()
        matched = []
        for term in terms:
            if term.casefold() in searchable:
                matched.append(term)
        if not matched:
            continue

        post_id = metadata.get("post_id") or metadata.get("url") or title
        if counts.get(post_id, 0) >= 1:
            continue
        counts[post_id] = counts.get(post_id, 0) + 1
        found.append({
            "score": 0.0,
            "chunk_id": chunk.get("chunk_id"),
            "text": chunk.get("text", ""),
            "metadata": metadata,
            "match_type": "keyword",
            "matched_terms": matched,
            "keyword_rank": (len(matched), sum(term.casefold() in title.casefold() for term in terms)),
        })

    found.sort(key=lambda item: item["keyword_rank"], reverse=True)
    return found[:limit]


def merge_search_results(keyword_results, vector_results, limit=3):
    """Prefer exact keyword hits, then fill remaining slots by vector score."""
    merged = []
    seen_chunks = set()
    post_counts = {}
    for result in keyword_results + vector_results:
        metadata = result.get("metadata", {})
        post_key = metadata.get("post_id") or metadata.get("url") or metadata.get("title")
        chunk_key = result.get("chunk_id") or (post_key, result.get("text", "")[:100])
        if chunk_key in seen_chunks or post_counts.get(post_key, 0) >= 1:
            continue
        seen_chunks.add(chunk_key)
        post_counts[post_key] = post_counts.get(post_key, 0) + 1
        merged.append(result)
        if len(merged) >= limit:
            break
    return merged


def result_match_label(result):
    if result.get("match_type") == "keyword":
        return "키워드 일치: " + ", ".join(result.get("matched_terms", []))
    return f"유사도: {float(result.get('score', 0.0)):.4f}"

def is_short_keyword_lookup(question, keyword_results):
    """Use deterministic title lookup for short, non-question keyword queries."""
    if not keyword_results:
        return False
    detail_intents = (
        "언제", "어디", "누구", "무엇", "어떤", "어떻게", "몇",
        "기간", "대상", "신청방법", "신청 기간", "일시", "장소", "문의",
        "자격", "조건", "알려줘",
    )
    if any(intent in question for intent in detail_intents):
        return False
    return len(re.findall(r"[가-힣A-Za-z0-9]+", question)) <= 3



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

    min_similarity = st.slider(
        "최소 문서 유사도",
        min_value=0.50,
        max_value=0.95,
        value=0.85,
        step=0.01,
        help="기준보다 낮은 검색 결과는 답변 문맥과 참고 문서에서 제외합니다."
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
                            f"({result_match_label(source)})"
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

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # 인사말은 문서 검색 없이 바로 응답
    greetings = {"안녕", "안녕하세요", "반가워요", "반갑습니다"}
    if question.strip().rstrip("!.,~ ") in greetings:
        answer = "안녕하세요! 공주대학교 학생소식에 대해 궁금한 점을 질문해 주세요."

        with st.chat_message("assistant"):
            st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": []
        })

        st.stop()
        
    # # 사용자 메시지
    # st.session_state.messages.append({
    #     "role": "user",
    #     "content": question
    # })

    # with st.chat_message("user"):
    #     st.markdown(question)
    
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
            keyword_results = find_keyword_results(question, retriever, top_k)
            vector_results = retriever.search(question, top_k=top_k)
            vector_results = [
                result for result in vector_results
                if float(result.get("score", 0.0)) >= min_similarity
            ]
            results = merge_search_results(keyword_results, vector_results, top_k)

        if not results:
            answer = (
                "최소 유사도 기준을 넘는 문서를 찾지 못했습니다. "
                "제공된 공주대학교 학생소식 문서에서 확인할 수 없습니다."
            )

            st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": []
            })

            st.stop()

        if is_short_keyword_lookup(question, keyword_results):
            answer_lines = ["검색어와 일치하는 게시글을 찾았습니다:"]
            for index, result in enumerate(keyword_results, start=1):
                metadata = result.get("metadata", {})
                title = metadata.get("title") or metadata.get("file_name") or "게시글"
                answer_lines.append(f"- **{title}** [문서 {index}]")
            full_answer = "\n\n".join(answer_lines)
            st.markdown(full_answer)

            with st.expander("📚 키워드 일치 게시글"):
                for result in keyword_results:
                    metadata = result.get("metadata", {})
                    title = metadata.get("title") or metadata.get("file_name") or "게시글"
                    st.markdown(f"### {title}")
                    st.caption(
                        f"키워드 일치: {', '.join(result.get('matched_terms', []))} | "
                        f"등록일: {metadata.get('date', '')} | "
                        f"post_id: {metadata.get('post_id', '')}"
                    )
                    st.write(result.get("text", "")[:1500])
                    url = metadata.get("url")
                    if url:
                        st.markdown(f"[원문 게시글 열기]({url})")

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_answer,
                "sources": keyword_results,
            })
            st.stop()

        context = build_context(results)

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
            full_answer = (
                "Ollama 서버에 연결할 수 없습니다.\n\n"
                "Windows에서 다음 명령으로 Ollama가 실행되어 있는지 확인하세요:\n\n"
                "`ollama serve`\n\n"
                f"그리고 모델 `{OLLAMA_MODEL}`이 설치되어 있는지 확인하세요."
            )
            answer_placeholder.error(full_answer)

        except Exception as error:
            full_answer = f"LLM 호출 중 오류가 발생했습니다: {error}"
            answer_placeholder.error(full_answer)

        # ====================================================
        # 인용 문서와 키워드 일치 게시글 표시
        # ====================================================

        no_answer_markers = (
            "해당 내용을 확인할 수 없습니다",
            "내용을 확인할 수 없습니다",
            "문서에서 확인할 수 없습니다",
            "문서에 명시된 내용이 없",
            "답변을 찾을 수 없습니다",
        )
        answer_has_no_evidence = any(
            marker in full_answer for marker in no_answer_markers
        )
        cited_numbers = {
            int(number)
            for number in re.findall(r"\[문서\s*(\d+)\]", full_answer)
            if 1 <= int(number) <= len(results)
        }
        cited_results = [] if answer_has_no_evidence else [
            result for index, result in enumerate(results, start=1)
            if index in cited_numbers
        ]
        if answer_has_no_evidence and not llm_failed:
            full_answer = "검색된 문서에서 해당 내용을 확인할 수 없습니다."
            answer_placeholder.markdown(full_answer)
        elif not cited_results and not llm_failed:
            full_answer = "검색된 문서에서 해당 내용을 확인할 수 없습니다."
            answer_placeholder.markdown(full_answer)

        display_results = list(cited_results)
        known_chunk_ids = {result.get("chunk_id") for result in display_results}
        for result in results:
            if result.get("match_type") == "keyword" and result.get("chunk_id") not in known_chunk_ids:
                display_results.append(result)
                known_chunk_ids.add(result.get("chunk_id"))

        if display_results:
            with st.expander("📚 인용/키워드 일치 참고 문서"):
                for result in display_results:
                    index = results.index(result) + 1
                    metadata = result["metadata"]

                    title = (
                        metadata.get("title")
                        or metadata.get("file_name")
                        or "문서"
                    )

                    st.markdown(
                        f"### {index}. {title}"
                    )

                    st.caption(
                        f"{result_match_label(result)} | "
                        f"post_id: {metadata.get('post_id', '')}"
                    )

                    st.write(
                        result["text"][:1500]
                    )

                    url = metadata.get("url")

                    if url:
                        st.markdown(
                            f"[원문 게시글 열기]({url})"
                        )

        st.session_state.messages.append({
            "role": "assistant",
            "content": full_answer,
            "sources": display_results
        })
