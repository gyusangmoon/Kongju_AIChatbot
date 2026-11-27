import json
from pathlib import Path

import faiss
import numpy as np



class KongjuRetriever:
    """
    STEP 6의 검색 담당 클래스.
    사용자 질문 -> query embedding -> FAISS 유사도 검색
    """

    def __init__(
        self,
        index_dir="kongju_rag/faiss_index",
        top_k=3,
        model_name=None
    ):
        self.index_dir = Path(index_dir)
        self.top_k = top_k

        config_path = self.index_dir / "config.json"

        if model_name is None and config_path.exists():
            config = json.loads(
                config_path.read_text(encoding="utf-8")
            )
            model_name = config.get(
                "embedding_model",
                "intfloat/multilingual-e5-base"
            )

        self.model_name = (
            model_name or "intfloat/multilingual-e5-base"
        )

        self.index = faiss.read_index(
            str(self.index_dir / "kongju.index")
        )

        self.chunks = json.loads(
            (self.index_dir / "metadata.json").read_text(
                encoding="utf-8"
            )
        )
        from sentence_transformers import SentenceTransformer
        
        self.model = SentenceTransformer(self.model_name)

    def search(self, query, top_k=None):
        k = top_k or self.top_k

        query_embedding = self.model.encode(
            [f"query: {query}"],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")

        scores, indices = self.index.search(
            query_embedding,
            k
        )

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index < 0 or index >= len(self.chunks):
                continue

            chunk = self.chunks[index]

            results.append({
                "score": float(score),
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "metadata": chunk["metadata"]
            })

        return results


def build_context(results):
    """
    검색된 Chunk를 LLM 프롬프트용 context로 변환합니다.
    """

    blocks = []

    for i, result in enumerate(results, start=1):
        metadata = result["metadata"]

        source = (
            metadata.get("title")
            or metadata.get("file_name")
            or "공주대학교 학생소식"
        )

        blocks.append(
            f"""
[문서 {i}]
제목: {metadata.get("title", "")}
게시글 ID: {metadata.get("post_id", "")}
날짜: {metadata.get("date", "")}
파일명: {metadata.get("file_name", "")}
URL: {metadata.get("url", "")}
유사도: {result["score"]:.4f}

내용:
{result["text"]}
""".strip()
        )

    return "\n\n".join(blocks)
