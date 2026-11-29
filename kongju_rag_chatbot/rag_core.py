"""공주대학교 학생소식 RAG 검색 엔진.

기존 FAISS 인덱스(kongju_rag/faiss_index)를 그대로 사용하면서 다음을 보완합니다.

* 첨부파일 청크에 부모 게시글의 제목/등록일/URL을 붙인다.
* 청크 본문에서 게시판 머리말(글번호/작성자/조회수…)과 다운로드 링크 잡음을 제거한다.
* 벡터 검색 + 키워드(IDF 가중) 검색을 게시글 단위로 결합(RRF)하고 최신 글을 약간 우대한다.
* 선택된 게시글마다 질문과 가장 관련 있는 청크(본문+첨부)를 골라 문맥을 만든다.
* 최근 게시글 목록, 키워드별 게시 시기 통계 같은 결정적(LLM 불필요) 기능을 제공한다.
"""

import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import faiss
import numpy as np

try:
    from times_profiler import log_timing
except ImportError:  # 시간 측정 모듈은 저장소에 포함하지 않으므로 없으면 기록하지 않는다.
    def log_timing(message):
        pass


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_DIR = PROJECT_ROOT / "kongju_rag" / "faiss_index"
DEFAULT_MODEL = "intfloat/multilingual-e5-base"


# ============================================================
# 텍스트 정리
# ============================================================

_HEADER_RE = re.compile(
    r"^.*(?:수정일|등록일)\s*\n\s*\d{4}\.\d{2}\.\d{2}[^\n]*\n?",
    re.S,
)
_DOWNLOAD_LINK_RE = re.compile(
    r"\*?\s*\[\s*([^\]]+?)\s*\]\(https?://[^)]*download\.do[^)]*\)"
)
_PREVIEW_RE = re.compile(r"\[미리보기\]\([^)]*\)")


def clean_chunk_text(text, metadata):
    """게시판 화면 잡음을 제거하고 사람이 읽을 본문만 남긴다."""
    text = text or ""
    # 새 파이프라인은 청크 앞에 "[제목]" 줄을 붙여 임베딩한다. 화면/프롬프트에서는 제거.
    title = metadata.get("title") or ""
    if title and text.startswith("[" + title):
        text = text.split("\n", 1)[1] if "\n" in text else ""
    if (
        metadata.get("source_type") == "post"
        and metadata.get("chunk_index") == 0
    ):
        # 머리말은 청크 앞부분에만 있으므로 앞 700자에만 적용한다.
        head, tail = text[:700], text[700:]
        stripped = _HEADER_RE.sub("", head, count=1)
        if stripped != head:
            text = stripped + tail
        else:
            text = re.sub(r"^\s*;\)\s*", "", text)
    text = _DOWNLOAD_LINK_RE.sub(lambda m: f"- {m.group(1)}", text)
    text = _PREVIEW_RE.sub("", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_date(value):
    match = re.match(r"(\d{4})\.(\d{1,2})\.(\d{1,2})", value or "")
    if not match:
        return None
    try:
        return date(*(int(part) for part in match.groups()))
    except ValueError:
        return None


# ============================================================
# 한국어 질의어 처리
# ============================================================

# 단어 끝에 붙는 조사/어미 (긴 것부터 검사)
_JOSA = sorted(
    [
        "에서는", "에게서", "으로는", "이라는", "에서도", "까지는", "부터는",
        "에서", "에게", "한테", "으로", "로는", "까지", "부터", "이랑", "처럼",
        "보다", "마다", "이나", "라는", "이란", "에는", "에도", "과는", "와는",
        "은", "는", "이", "가", "을", "를", "에", "의", "도", "로", "와", "과",
        "랑", "만", "요",
    ],
    key=len,
    reverse=True,
)

_STOP_WORDS = {
    # 질문/요청 표현
    "알려줘", "알려주세요", "알려", "주세요", "해줘", "해주세요", "찾아줘",
    "보여줘", "말해줘", "설명해줘", "요약해줘", "정리해줘", "궁금해", "궁금해요",
    "궁금합니다", "있어", "있나요", "있어요", "있습니까", "뭐야", "뭐예요",
    "뭔가요", "뭔데", "무엇", "무엇인가요", "어떻게", "어떤", "언제", "어디",
    "누구", "몇", "얼마", "언제야", "언제인가요", "언제예요", "언제지", "어디야", "얼마나", "무슨", "되나요", "돼", "하나요", "해야",
    "하면", "되는", "인가요", "인지", "있는", "없는", "대해", "대한", "관한",
    "관해", "관련", "관련된", "내용", "정보", "질문", "좀", "그리고", "또",
    # 게시판 일반어
    "공주대", "공주대학교", "학생소식", "게시글", "게시물", "공지", "공지사항",
    "소식", "글", "글들", "올라와", "올라오", "올라오나", "올라오나요",
    "올라오고", "올라온", "올라왔", "올라와요", "게시", "주로", "보통",
    "시기", "언제쯤", "몇월", "언제언제", "최근", "최신", "요즘", "이번",
    "자격은", "정도", "어느정도", "갖추어야", "갖춰야",
}

# 축약어 → 함께 찾을 정식 표현
_ALIASES = {
    "컴공": ["컴퓨터공학"],
    "기숙사": ["생활관"],
    "국장": ["국가장학금"],
    "근장": ["근로장학"],
    "교환학생": ["교류학생"],
    "입사": ["입실"],
}


def strip_josa(token):
    for josa in _JOSA:
        if token.endswith(josa) and token[: -len(josa)] in _STOP_WORDS:
            return ""
    for josa in _JOSA:
        if token.endswith(josa) and len(token) - len(josa) >= 2:
            return token[: -len(josa)]
    return token


def extract_terms(question):
    """질문에서 검색에 쓸 핵심어를 뽑는다."""
    terms = []
    for raw in re.findall(r"[가-힣A-Za-z0-9]+", question or ""):
        if raw in _STOP_WORDS:
            continue
        token = strip_josa(raw)
        if token in _STOP_WORDS or len(token) < 2:
            continue
        # '어학연수는/어학연수에서' 등 위에서 처리, '…해줘' 같은 용언 꼬리 제거
        token = re.sub(r"(해줘|해주세요|알려줘|인가요|일까|할까|하나요)$", "", token)
        if len(token) < 2 or token in _STOP_WORDS:
            continue
        if token not in terms:
            terms.append(token)
    return terms


def term_variants(term):
    """'상명대학교' ↔ '상명대'처럼 같은 대상을 가리키는 표현."""
    variants = [term.casefold()]
    if term.endswith("대학교") and len(term) > 4:
        variants.append(term[:-2].casefold())
    for alias in _ALIASES.get(term, []):
        variants.append(alias.casefold())
    return variants


# ============================================================
# Retriever
# ============================================================

class KongjuRetriever:
    """질문 → (벡터 + 키워드) 하이브리드 검색 → 게시글 단위 결과."""

    def __init__(self, index_dir=DEFAULT_INDEX_DIR, top_k=3, model_name=None):
        self.index_dir = Path(index_dir)
        if not self.index_dir.is_absolute() and not self.index_dir.exists():
            self.index_dir = PROJECT_ROOT / self.index_dir
        self.top_k = top_k

        config_path = self.index_dir / "config.json"
        if model_name is None and config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            model_name = config.get("embedding_model", DEFAULT_MODEL)
        self.model_name = model_name or DEFAULT_MODEL

        stage = time.perf_counter()
        # faiss.read_index는 Windows에서 한글이 포함된 경로를 열지 못하므로
        # 파이썬으로 바이트를 읽어 역직렬화한다(실행 위치와 무관하게 동작).
        raw = np.frombuffer(
            (self.index_dir / "kongju.index").read_bytes(), dtype="uint8"
        )
        self.index = faiss.deserialize_index(raw)
        log_timing(f"FAISS 인덱스 읽기: {time.perf_counter() - stage:.3f}s")

        stage = time.perf_counter()
        self.chunks = json.loads(
            (self.index_dir / "metadata.json").read_text(encoding="utf-8")
        )
        self._prepare_chunks()
        log_timing(f"메타데이터 읽기/정리: {time.perf_counter() - stage:.3f}s")

        stage = time.perf_counter()
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self._functional = F
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_seq_length = 512
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        log_timing(f"임베딩 모델 준비: {time.perf_counter() - stage:.3f}s")

    # --------------------------------------------------------
    # 준비
    # --------------------------------------------------------

    def _prepare_chunks(self):
        """게시글 테이블을 만들고 첨부파일 청크에 부모 게시글 정보를 붙인다."""
        self.posts = {}
        self.post_chunk_ids = defaultdict(list)

        for position, chunk in enumerate(self.chunks):
            metadata = chunk.get("metadata", {})
            post_id = str(metadata.get("post_id", ""))
            self.post_chunk_ids[post_id].append(position)
            if metadata.get("source_type") == "post" and post_id not in self.posts:
                self.posts[post_id] = {
                    "post_id": post_id,
                    "title": metadata.get("title", ""),
                    "author": metadata.get("author", ""),
                    "date": metadata.get("date", ""),
                    "url": metadata.get("url", ""),
                }

        for chunk in self.chunks:
            metadata = chunk.setdefault("metadata", {})
            post = self.posts.get(str(metadata.get("post_id", "")))
            if post and metadata.get("source_type") == "attachment":
                for key in ("title", "author", "date", "url"):
                    if not metadata.get(key):
                        metadata[key] = post[key]
            chunk["clean_text"] = clean_chunk_text(chunk.get("text", ""), metadata)

        for post_id, post in self.posts.items():
            post["date_obj"] = parse_date(post["date"])
            positions = self.post_chunk_ids[post_id]
            post["title_lc"] = post["title"].casefold()
            post["search_text"] = " ".join(
                [post["title"], post["author"]]
                + [
                    self.chunks[i]["metadata"].get("file_name", "")
                    + " "
                    + self.chunks[i]["clean_text"]
                    for i in positions
                ]
            ).casefold()

        dated = [p["date_obj"] for p in self.posts.values() if p["date_obj"]]
        self.latest_date = max(dated) if dated else None

    # --------------------------------------------------------
    # 임베딩
    # --------------------------------------------------------

    def embed_query(self, query):
        encoded = self.tokenizer(
            [f"query: {query}"],
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        encoded = {name: t.to(self.device) for name, t in encoded.items()}
        with self._torch.inference_mode():
            hidden = self.model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            vector = self._functional.normalize(pooled, p=2, dim=1)
        return vector.cpu().numpy().astype("float32")

    def search(self, query, top_k=None, query_embedding=None):
        """순수 벡터 검색(청크 단위). 하위 호환용."""
        k = top_k or self.top_k
        if query_embedding is None:
            query_embedding = self.embed_query(query)
        scores, indices = self.index.search(query_embedding, k)
        results = []
        for score, index in zip(scores[0], indices[0]):
            if 0 <= index < len(self.chunks):
                results.append(self._chunk_result(int(index), float(score)))
        return results

    def _chunk_result(self, position, score=0.0):
        chunk = self.chunks[position]
        return {
            "position": position,
            "score": score,
            "chunk_id": chunk["chunk_id"],
            "text": chunk["clean_text"],
            "metadata": chunk["metadata"],
        }

    # --------------------------------------------------------
    # 키워드 검색 (게시글 단위)
    # --------------------------------------------------------

    def keyword_scores(self, terms, post_ids=None):
        """IDF 가중 키워드 점수. 제목에 있으면 가중치를 크게 준다."""
        candidates = (
            [self.posts[p] for p in post_ids if p in self.posts]
            if post_ids is not None
            else list(self.posts.values())
        )
        total = max(len(self.posts), 1)
        scores = {}
        matched_terms = defaultdict(list)

        for term in terms:
            variants = term_variants(term)
            hits = [
                post for post in candidates
                if any(v in post["search_text"] for v in variants)
            ]
            if not hits:
                continue
            idf = math.log((total + 1) / (len(hits) + 1)) + 0.5
            for post in hits:
                in_title = any(v in post["title_lc"] for v in variants)
                scores[post["post_id"]] = (
                    scores.get(post["post_id"], 0.0) + idf * (3.0 if in_title else 1.0)
                )
                matched_terms[post["post_id"]].append(term)

        # 핵심어를 많이 만족할수록 점수를 키운다(희귀어 하나가 독식하지 않도록).
        for post_id in scores:
            coverage = len(matched_terms[post_id]) / len(terms)
            scores[post_id] *= coverage ** 2
        return scores, matched_terms

    # --------------------------------------------------------
    # 하이브리드 검색
    # --------------------------------------------------------

    def _recency_factor(self, post):
        if not (post.get("date_obj") and self.latest_date):
            return 0.85
        years = max((self.latest_date - post["date_obj"]).days, 0) / 365.0
        # 학생소식은 같은 공지가 해마다 반복되므로 최신 글을 우대한다(1년당 약 15%).
        return 1.0 / (1.0 + 0.15 * years)

    def hybrid_search(
        self,
        question,
        top_k=3,
        min_similarity=0.0,
        post_ids=None,
        prefer_recent=True,
        chunk_limit=3,
        char_budget=1400,
    ):
        """게시글 단위 하이브리드 검색 결과를 점수순으로 돌려준다.

        post_ids 를 주면 그 게시글들 안에서만 찾는다(후속 질문용).
        """
        terms = extract_terms(question)
        query_embedding = self.embed_query(question)

        # 1) 벡터 검색 → 게시글별 최고 점수
        vector_best = {}
        if post_ids is None:
            scores, indices = self.index.search(query_embedding, 200)
            for score, index in zip(scores[0], indices[0]):
                if index < 0 or score < min_similarity:
                    continue
                post_id = str(self.chunks[index]["metadata"].get("post_id", ""))
                if post_id not in self.posts:
                    continue
                if score > vector_best.get(post_id, -1):
                    vector_best[post_id] = float(score)
        else:
            for post_id in post_ids:
                best = self._best_chunks(post_id, query_embedding, terms, limit=1)
                if best:
                    vector_best[post_id] = best[0][1]

        # 2) 키워드 검색
        keyword, matched = self.keyword_scores(terms, post_ids)

        # 3) RRF 결합 (+ 최신성)
        fused = defaultdict(float)
        for rank, post_id in enumerate(
            sorted(vector_best, key=vector_best.get, reverse=True)
        ):
            fused[post_id] += 1.0 / (60 + rank)
        if keyword:
            top_keyword = max(keyword.values())
            for rank, post_id in enumerate(
                sorted(keyword, key=keyword.get, reverse=True)
            ):
                # 모든 핵심어를 강하게 만족하는 글일수록 키워드 순위 가중치를 키운다.
                strength = keyword[post_id] / top_keyword
                fused[post_id] += (1.0 + strength) / (60 + rank)
        if post_ids is not None:
            for order, post_id in enumerate(post_ids):
                fused[post_id] += 1.0 / (60 + order)

        if prefer_recent:
            for post_id in list(fused):
                fused[post_id] *= self._recency_factor(self.posts[post_id])

        ranked = sorted(fused, key=fused.get, reverse=True)[:top_k]

        results = []
        for post_id in ranked:
            post = self.posts[post_id]
            results.append({
                "post_id": post_id,
                "score": fused[post_id],
                "vector_score": vector_best.get(post_id),
                "matched_terms": matched.get(post_id, []),
                "metadata": {k: post[k] for k in ("post_id", "title", "author", "date", "url")},
                "chunks": self._best_chunks(
                    post_id, query_embedding, terms,
                    limit=chunk_limit, char_budget=char_budget,
                ),
            })
        return results

    def _best_chunks(self, post_id, query_embedding, terms, limit=3, char_budget=1400):
        """게시글 안에서 질문과 가장 관련 있는 청크를 고른다(본문 첫 청크 우선)."""
        positions = self.post_chunk_ids.get(post_id, [])
        if not positions:
            return []
        vectors = np.vstack([self.index.reconstruct(int(p)) for p in positions])
        similarities = vectors @ query_embedding[0]
        lowered_terms = [v for t in terms for v in term_variants(t)]

        scored = []
        for position, similarity in zip(positions, similarities):
            chunk = self.chunks[position]
            text = chunk["clean_text"].casefold()
            keyword_hits = sum(1 for v in lowered_terms if v in text)
            first_body = (
                chunk["metadata"].get("source_type") == "post"
                and chunk["metadata"].get("chunk_index") == 0
            )
            score = float(similarity) + 0.02 * keyword_hits + (0.03 if first_body else 0)
            scored.append((position, float(similarity), score))

        scored.sort(key=lambda item: item[2], reverse=True)
        selected, used = [], 0
        for position, similarity, _ in scored:
            length = len(self.chunks[position]["clean_text"])
            if selected and used + length > char_budget:
                continue
            selected.append((position, similarity))
            used += length
            if len(selected) >= limit:
                break
        # 원문 순서대로 정렬해 읽기 자연스럽게
        selected.sort(key=lambda item: item[0])
        return selected

    # --------------------------------------------------------
    # 결정적 기능: 최근 게시글 / 게시 시기 통계
    # --------------------------------------------------------

    def recent_posts(self, limit=5, terms=None):
        posts = [p for p in self.posts.values() if p["date_obj"]]
        if terms:
            scores, _ = self.keyword_scores(terms)
            posts = [p for p in posts if p["post_id"] in scores]
        posts.sort(key=lambda p: (p["date_obj"], int(p["post_id"] or 0)), reverse=True)
        return posts[:limit]

    def posting_timeline(self, terms):
        """핵심어가 제목에 들어간 글들의 등록 월 분포."""
        if not terms:
            return None
        variant_groups = [term_variants(t) for t in terms]

        def title_match(post, groups):
            return all(any(v in post["title_lc"] for v in g) for g in groups)

        posts = [
            p for p in self.posts.values()
            if p["date_obj"] and title_match(p, variant_groups)
        ]
        # 모든 핵심어가 제목에 동시에 들어간 글이 없으면 가장 구체적인(가장 긴) 핵심어 하나로 완화
        used_terms = list(terms)
        if not posts and len(terms) > 1:
            main = max(terms, key=len)
            used_terms = [main]
            posts = [
                p for p in self.posts.values()
                if p["date_obj"] and title_match(p, [term_variants(main)])
            ]
        if not posts:
            return None

        posts.sort(key=lambda p: p["date_obj"], reverse=True)
        months = Counter(p["date_obj"].month for p in posts)
        years = sorted({p["date_obj"].year for p in posts})
        return {
            "terms": used_terms,
            "count": len(posts),
            "years": years,
            "month_counts": dict(sorted(months.items())),
            "top_months": [m for m, _ in months.most_common(3)],
            "posts": posts,
        }


# ============================================================
# 프롬프트 문맥
# ============================================================

def build_context(results, retriever, max_chars=1400):
    """hybrid_search 결과를 [문서 N] 블록 문자열로 만든다."""
    blocks = []
    for number, result in enumerate(results, start=1):
        metadata = result["metadata"]
        parts, used = [], 0
        for position, _ in result["chunks"]:
            chunk = retriever.chunks[position]
            text = chunk["clean_text"]
            if chunk["metadata"].get("source_type") == "attachment":
                text = f"(첨부파일: {chunk['metadata'].get('file_name', '')})\n{text}"
            if used + len(text) > max_chars:
                text = text[: max(max_chars - used, 0)]
            if text:
                parts.append(text)
                used += len(text)
            if used >= max_chars:
                break
        blocks.append(
            f"[문서 {number}]\n"
            f"제목: {metadata.get('title', '')}\n"
            f"등록일: {metadata.get('date', '')}\n"
            f"작성부서: {metadata.get('author', '')}\n"
            f"내용:\n" + "\n...\n".join(parts)
        )
    return "\n\n".join(blocks)
