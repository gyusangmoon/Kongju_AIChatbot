"""챗봇 대화 로직 (Streamlit과 분리해 단독 테스트 가능).

기획서의 사용 시나리오를 의도(intent)별로 처리한다.

* greeting  : 인사
* recent    : "최근에 올라온 소식이 뭐야?"  → 등록일 기준 최신 글 목록 (LLM 불필요)
* followup  : "그 내용은 뭔데?", "2번 글 자세히" → 직전 답변의 게시글로 범위를 좁혀 요약
* timeline  : "해외연수 글은 언제 올라와?"   → 제목에 핵심어가 들어간 글의 등록 월 통계
              (+ "자격은?" 같은 세부 질문이 함께 있으면 최근 글로 RAG 답변)
* lookup    : "상명대 앵커사업단"처럼 질문 없이 키워드만 입력 → 일치 게시글 목록 + 요지
* qa        : 그 밖의 질문 → 하이브리드 검색 + LLM 답변(문서 번호 인용)
"""

import json
import re

import requests

from rag_core import build_context, extract_terms


# ============================================================
# 의도 분류
# ============================================================

_GREETINGS = {
    "안녕", "안녕하세요", "안녕하십니까", "반가워", "반가워요", "반갑습니다",
    "하이", "헬로", "hi", "hello", "ㅎㅇ",
}

_RECENT_RE = re.compile(
    r"(최근|최신|요즘|새로|새로운|오늘|이번\s*주|방금)\s*"
    r"(에|에\s*올라온|올라온|나온|등록된|게시된)?\s*"
    r"(소식|글|공지|게시글|게시물|학생소식|뭐|거)"
)
_TIMELINE_RE = re.compile(
    r"언제\s*(쯤|언제|마다)?\s*(올라|게시|공지|나와|나오|뜨|떠|모집|공고|열려|열리)"
    r"|(올라|게시|공지)\S*\s*시기"
    r"|몇\s*월\s*(에|쯤)"
    r"|보통\s*언제|주로\s*언제|매년\s*언제"
)
_FOLLOWUP_RE = re.compile(
    r"^\s*(그|이|저|위|해당|방금)\s*(글|내용|거|것|공지|게시글|게시물|소식|프로그램|행사|특강|공고)"
    r"|그거|그건|그게|자세히|자세하게|더\s*알려|요약해|정리해"
    r"|(첫|두|세|네|다섯|\d+)\s*번째"
    r"|\d+\s*번\s*(글|문서|게시글|공지)"
)
_DETAIL_RE = re.compile(
    r"자격|조건|대상|서류|방법|기간|금액|혜택|지원|일정|장소|문의|선발|인원|요건|절차"
)
_QUESTION_RE = re.compile(
    r"\?|？|언제|어디|누구|무엇|뭐|어떤|어떻게|몇|얼마|알려|궁금|인가|있나|되나|하나요|"
    r"나요|까요|해줘|주세요|설명|요약|정리|방법|기간|대상|자격|조건|일정|신청"
)
_ORDINALS = {"첫": 1, "두": 2, "세": 3, "네": 4, "다섯": 5}

RECENT_ONLY_WORDS = {
    "최근", "최신", "요즘", "새로", "새로운", "오늘", "이번", "방금", "올라온",
    "나온", "등록된", "게시된",
}


def is_greeting(question):
    normalized = re.sub(r"[\s!！?？.,。~ㅎㅋ^]+", "", question).lower()
    return normalized in _GREETINGS


def followup_index(question):
    """'2번째 글', '3번 글' 같은 지칭 번호(1부터). 없으면 None."""
    match = re.search(r"(첫|두|세|네|다섯|\d+)\s*번", question)
    if not match:
        return None
    token = match.group(1)
    return _ORDINALS.get(token) or (int(token) if token.isdigit() else None)


def classify(question, last_post_ids):
    if is_greeting(question):
        return "greeting"
    if last_post_ids and _FOLLOWUP_RE.search(question):
        return "followup"
    if _TIMELINE_RE.search(question):
        return "timeline"
    if _RECENT_RE.search(question):
        return "recent"
    if not _QUESTION_RE.search(question) and len(question.split()) <= 4:
        return "lookup"
    return "qa"


# ============================================================
# 공통 포맷
# ============================================================

def source_entry(result, label=""):
    """세션에 저장할 가벼운 참고 문서 정보."""
    metadata = result.get("metadata", result)
    return {
        "post_id": metadata.get("post_id", ""),
        "title": metadata.get("title", "") or "제목 없음",
        "date": metadata.get("date", ""),
        "author": metadata.get("author", ""),
        "url": metadata.get("url", ""),
        "label": label,
        "excerpt": result.get("excerpt", ""),
    }


def match_label(result):
    parts = []
    if result.get("matched_terms"):
        parts.append("키워드: " + ", ".join(result["matched_terms"]))
    if result.get("vector_score") is not None:
        parts.append(f"유사도 {result['vector_score']:.3f}")
    return " · ".join(parts)


def excerpt_of(result, retriever, limit=260):
    for position, _ in result.get("chunks", []):
        text = retriever.chunks[position]["clean_text"]
        if text:
            lines = [line.strip(" -*#>") for line in text.splitlines()]
            joined = " · ".join(line for line in lines if line)
            return joined[:limit] + ("…" if len(joined) > limit else "")
    return ""


def post_line(number, post):
    title = post.get("title") or "제목 없음"
    link = f" [원문]({post['url']})" if post.get("url") else ""
    meta = ", ".join(x for x in (post.get("date"), post.get("author")) if x)
    return f"{number}. **{title}** ({meta}){link}"


# ============================================================
# 결정적 응답 (LLM 없이)
# ============================================================

def answer_recent(question, retriever, limit=5):
    terms = [t for t in extract_terms(question) if t not in RECENT_ONLY_WORDS]
    posts = retriever.recent_posts(limit=limit, terms=terms or None)
    if not posts:
        return "조건에 맞는 최근 게시글을 찾지 못했습니다.", []
    scope = f"'{' '.join(terms)}' 관련 " if terms else ""
    lines = [
        f"가장 최근에 올라온 {scope}학생소식 {len(posts)}건입니다. "
        f"(수집된 데이터 기준일: {retriever.latest_date:%Y.%m.%d})",
        "",
    ]
    lines += [post_line(i, p) for i, p in enumerate(posts, start=1)]
    lines += ["", "궁금한 글이 있으면 \"1번 글 내용 알려줘\"처럼 물어보세요."]
    return "\n".join(lines), [source_entry(p, "최신순") for p in posts]


def answer_lookup(question, retriever, top_k=5):
    """키워드만 입력한 경우: 모든 핵심어가 들어간 게시글을 최신순으로 보여준다."""
    terms = extract_terms(question)
    if not terms:
        return None, []
    results = retriever.hybrid_search(question, top_k=top_k)
    exact = [r for r in results if len(r["matched_terms"]) == len(terms)]
    if not exact:
        return None, []
    exact.sort(key=lambda r: r["metadata"].get("date", ""), reverse=True)

    lines = [f"'{question.strip()}' 관련 게시글 {len(exact)}건을 찾았습니다.", ""]
    sources = []
    for i, result in enumerate(exact, start=1):
        result["excerpt"] = excerpt_of(result, retriever)
        lines.append(post_line(i, result["metadata"]))
        if result["excerpt"]:
            lines.append(f"   > {result['excerpt']}")
        sources.append(source_entry(result, match_label(result)))
    lines += ["", "자세한 내용은 \"1번 글 자세히 알려줘\"처럼 물어보세요."]
    return "\n".join(lines), sources


_MONTH_NAMES = {m: f"{m}월" for m in range(1, 13)}


def answer_timeline(question, retriever):
    terms = extract_terms(question)
    # 세부 정보 단어(자격, 조건 …)는 제목 검색어에서 제외
    title_terms = [t for t in terms if not _DETAIL_RE.fullmatch(t)]
    timeline = retriever.posting_timeline(title_terms or terms)
    if not timeline:
        return None, []

    keyword = " ".join(timeline["terms"])
    counts = timeline["month_counts"]
    top = timeline["top_months"]
    total = timeline["count"]
    years = timeline["years"]

    by_year = {}
    for post in timeline["posts"]:
        by_year.setdefault(post["date_obj"].year, set()).add(post["date_obj"].month)

    lines = [
        f"제목에 **'{keyword}'** 키워드가 들어간 게시글은 {years[0]}~{years[-1]}년 동안 "
        f"총 {total}건 올라왔습니다.",
        "",
        "주로 " + ", ".join(
            f"**{_MONTH_NAMES[m]}**({counts[m]}건)" for m in top
        ) + "에 게시되었습니다.",
    ]

    # 다음 게시 예상 시기
    latest = retriever.latest_date
    if latest and top:
        upcoming = sorted(
            counts, key=lambda m: ((m - latest.month) % 12 or 12)
        )
        frequent = [m for m in upcoming if counts[m] >= max(2, counts[top[0]] // 3)]
        if frequent:
            lines.append(
                f"데이터 기준일({latest:%Y.%m.%d}) 이후로는 "
                f"**{_MONTH_NAMES[frequent[0]]}**쯤 다시 올라올 가능성이 높습니다. "
                "(과거 게시 패턴 기반 추정)"
            )

    lines += ["", "| 월 | " + " | ".join(_MONTH_NAMES[m] for m in counts) + " |",
              "|---|" + "---|" * len(counts),
              "| 건수 | " + " | ".join(str(counts[m]) for m in counts) + " |", ""]

    lines.append("연도별 게시 월: " + ", ".join(
        f"{year}년({'/'.join(str(m) for m in sorted(months))}월)"
        for year, months in sorted(by_year.items(), reverse=True)[:6]
    ))
    lines += ["", "최근 게시글:"]
    recent = timeline["posts"][:5]
    lines += [post_line(i, p) for i, p in enumerate(recent, start=1)]
    return "\n".join(lines), [source_entry(p, "제목 키워드 일치") for p in recent]


# ============================================================
# LLM (Ollama)
# ============================================================

SYSTEM_PROMPT = """너는 공주대학교 홈페이지 '학생소식' 게시판 안내 챗봇이다.

규칙:
1. 아래 [문서]에 적힌 내용만 근거로 한국어로 답한다. 문서에 없는 내용은 지어내지 않는다.
2. 이 게시판에는 다른 대학·기관(예: 상명대학교 앵커사업단, 지자체, 기업)이 올린 홍보글도 있다.
   그런 글도 학생소식이므로 문서에 있으면 그대로 안내한다.
3. 날짜, 기간, 대상, 장소, 신청방법, 문의처는 문서의 표현을 그대로 쓴다.
4. 사실을 말할 때마다 문장 끝에 근거 문서 번호를 [문서 1] 형식으로 붙인다.
5. 문서 어디에도 답이 없을 때만 "검색된 문서에서 해당 내용을 확인할 수 없습니다."라고 답한다.
6. 핵심만 5문장 이내 또는 짧은 목록으로 답하고, 같은 문장을 반복하지 않는다."""

NO_ANSWER = "검색된 문서에서 해당 내용을 확인할 수 없습니다."
NO_ANSWER_MARKERS = (
    "확인할 수 없습니다", "찾을 수 없습니다", "명시되어 있지 않", "명시되지 않",
    "포함되어 있지 않", "불가능합니다", "알 수 없습니다",
)


def make_messages(question, context):
    user_prompt = (
        f"[문서]\n{context}\n[문서 끝]\n\n"
        f"질문: {question}\n\n"
        "위 문서를 근거로 답하고, 근거 문서 번호를 [문서 N] 형식으로 표시하라."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def has_repeated_sentence(text):
    counts = {}
    for sentence in re.split(r"(?<=[.!?。！？])\s*", text):
        key = re.sub(r"\s+", "", sentence)
        if len(key) >= 8:
            counts[key] = counts.get(key, 0) + 1
            if counts[key] >= 2:
                return True
    return False


def ollama_stream(messages, url, model):
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": 0.1,
            "repeat_penalty": 1.1,
            "num_predict": 512,
            # Ollama 기본 컨텍스트(2048~4096토큰)는 한국어 문서 3건을 넣으면
            # 앞부분이 잘려 "문서에 없다"는 오답의 원인이 된다.
            "num_ctx": 8192,
        },
    }
    generated = ""
    with requests.post(url, json=payload, stream=True, timeout=300) as response:
        if response.status_code == 404:
            raise RuntimeError(
                f"Ollama에 '{model}' 모델이 없습니다. `ollama pull {model}`로 설치하세요."
            )
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            data = json.loads(line.decode("utf-8"))
            if data.get("error"):
                raise RuntimeError(data["error"])
            content = data.get("message", {}).get("content", "")
            if content:
                candidate = generated + content
                if has_repeated_sentence(candidate):
                    break
                generated = candidate
                yield content
            if data.get("done"):
                break


def list_ollama_models(chat_url):
    """설치된 Ollama 모델 목록. 서버에 닿지 않으면 빈 목록."""
    tags_url = re.sub(r"/api/.*$", "/api/tags", chat_url)
    try:
        response = requests.get(tags_url, timeout=3)
        response.raise_for_status()
        return [m["name"] for m in response.json().get("models", [])]
    except Exception:
        return []


def qa_question_text(question, intent):
    """키워드만 있는 질문은 LLM이 '확인할 수 없다'고 하지 않도록 요약 요청으로 바꾼다."""
    if intent == "followup" and not _DETAIL_RE.search(question):
        return "이 게시글의 핵심 내용(무엇을, 언제, 누가 대상, 어떻게 신청)을 요약해줘."
    if not _QUESTION_RE.search(question):
        return f"'{question.strip()}' 관련 게시글의 핵심 내용(일정, 대상, 신청방법 등)을 알려줘."
    return question


def postprocess_answer(answer, results):
    """인용 번호를 해석해 참고 문서를 정한다. 답변 내용을 지우지는 않는다."""
    # 소형 모델이 답변 맨 앞/뒤에 인용 번호만 단독으로 쓰는 경우 정리
    answer = re.sub(r"^\s*(\[문서\s*\d+\]\s*)+\n+", "", answer)
    cited = {
        int(n) for n in re.findall(r"\[문서\s*(\d+)\]", answer)
        if 1 <= int(n) <= len(results)
    }
    no_answer = any(marker in answer for marker in NO_ANSWER_MARKERS) and not cited
    if no_answer:
        return answer, [], "근거 부족"
    if cited:
        return answer, [results[i - 1] for i in sorted(cited)], "인용"
    # 모델이 번호 인용을 빠뜨린 경우: 답변은 그대로 두고 검색 문서를 모두 참고로 표시
    return answer, list(results), "검색"


def retrieve_for_qa(question, intent, retriever, top_k, min_similarity, last_post_ids):
    """의도에 맞게 LLM에 넣을 검색 결과를 고른다."""
    if intent == "followup":
        index = followup_index(question)
        if index and 1 <= index <= len(last_post_ids):
            scope = [last_post_ids[index - 1]]
        elif _FOLLOWUP_RE.search(question) and re.search(r"^\s*(그|이|저|위|해당|방금)", question):
            scope = last_post_ids[:1]
        else:
            scope = last_post_ids[:top_k]
        return retriever.hybrid_search(
            question, top_k=len(scope), post_ids=scope, prefer_recent=False,
            chunk_limit=6 if len(scope) == 1 else 3,
            char_budget=3000 if len(scope) == 1 else 1400,
        ), (3000 if len(scope) == 1 else 1400)

    if intent == "timeline":
        terms = extract_terms(question)
        title_terms = [t for t in terms if not _DETAIL_RE.fullmatch(t)]
        timeline = retriever.posting_timeline(title_terms or terms)
        if timeline:
            scope = [p["post_id"] for p in timeline["posts"][:top_k]]
            return retriever.hybrid_search(
                question, top_k=len(scope), post_ids=scope, prefer_recent=False,
            ), 1400

    return retriever.hybrid_search(
        question, top_k=top_k, min_similarity=min_similarity,
    ), 1400


def needs_detail(question):
    return bool(_DETAIL_RE.search(question))


__all__ = [
    "NO_ANSWER", "answer_lookup", "answer_recent", "answer_timeline", "build_context",
    "classify", "list_ollama_models", "make_messages", "match_label", "needs_detail",
    "ollama_stream", "postprocess_answer", "qa_question_text", "retrieve_for_qa",
    "source_entry",
]
