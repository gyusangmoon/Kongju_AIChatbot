import json
import time
from pathlib import Path

from times_profiler import log_timing

import faiss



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

        stage_started = time.perf_counter()
        if model_name is None and config_path.exists():
            config = json.loads(
                config_path.read_text(encoding="utf-8")
            )
            model_name = config.get(
                "embedding_model",
                "intfloat/multilingual-e5-base"
            )
        log_timing(
            f"모델 설정 읽기: {time.perf_counter() - stage_started:.3f}s"
        )

        self.model_name = (
            model_name or "intfloat/multilingual-e5-base"
        )

        stage_started = time.perf_counter()
        self.index = faiss.read_index(
            str(self.index_dir / "kongju.index")
        )
        log_timing(
            f"FAISS 인덱스 읽기: {time.perf_counter() - stage_started:.3f}s"
        )

        stage_started = time.perf_counter()
        self.chunks = json.loads(
            (self.index_dir / "metadata.json").read_text(
                encoding="utf-8"
            )
        )
        log_timing(
            f"메타데이터 읽기: {time.perf_counter() - stage_started:.3f}s"
        )

        stage_started = time.perf_counter()
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer
        log_timing(
            "PyTorch/Transformers 모듈 가져오기: "
            f"{time.perf_counter() - stage_started:.3f}s"
        )

        self._torch = torch
        self._functional = F
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.max_seq_length = 512

        stage_started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        log_timing(
            f"임베딩 토크나이저 준비: {time.perf_counter() - stage_started:.3f}s"
        )

        stage_started = time.perf_counter()
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        log_timing(
            f"임베딩 모델 준비: {time.perf_counter() - stage_started:.3f}s"
        )

    def search(self, query, top_k=None):
        k = top_k or self.top_k

        encoded = self.tokenizer(
            [f"query: {query}"],
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        encoded = {
            name: tensor.to(self.device)
            for name, tensor in encoded.items()
        }

        with self._torch.inference_mode():
            token_embeddings = self.model(**encoded).last_hidden_state
            attention_mask = encoded["attention_mask"].unsqueeze(-1).to(
                token_embeddings.dtype
            )
            pooled = (
                (token_embeddings * attention_mask).sum(dim=1)
                / attention_mask.sum(dim=1).clamp(min=1e-9)
            )
            query_embedding = self._functional.normalize(
                pooled, p=2, dim=1
            ).cpu().numpy().astype("float32")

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
