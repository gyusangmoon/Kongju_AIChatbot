# 공주대학교 학생소식 RAG 챗봇

## 1. 구조

```text
공주대학교 홈페이지
        │
        ▼
[STEP 1] Playwright + Crawl4AI
        │
        ├─ 게시글
        └─ 첨부파일
        │
        ▼
[STEP 2] LlamaParse
        │
        ▼
[STEP 3] Document 통합
        │
        ▼
[STEP 4] RecursiveCharacterTextSplitter
        │
        ▼
[STEP 5] HuggingFace Embedding + FAISS
        │
        ▼
[STEP 6] 질문 Embedding + FAISS 검색
        │
        ▼
[STEP 7] Ollama LLM
        │
        ▼
Streamlit 실시간 답변
```

## 2. 설치

```bash
python -m pip install -r requirements.txt
python -m playwright install chromium
```

## 3. 환경변수

`.env.example`을 `.env`로 복사한 뒤

```env
LLAMA_CLOUD_API_KEY=YOUR_API_KEY
OLLAMA_URL=http://localhost:11434/api/chat
OLLAMA_MODEL=qwen2.5:1.5b
```

를 설정합니다.

## 4. Ollama

Ollama가 설치되어 있다면 모델을 준비합니다.

```bash
ollama pull qwen2.5:1.5b
ollama serve
```

이미 Ollama가 백그라운드에서 실행 중이라면 `ollama serve`가 필요 없을 수 있습니다.

## 5. 데이터 수집 / 인덱스 구축

```bash
# 최초 전체 수집 (오래 걸림)
python kongju_rag_chatbot/rag_pipeline.py

# 새로 올라온 글만 추가 수집 후 인덱스 재구축 (최신 소식 반영용)
python kongju_rag_chatbot/rag_pipeline.py --incremental

# 크롤링/파싱 없이 기존 데이터로 청크·FAISS만 다시 만들기
python kongju_rag_chatbot/rag_pipeline.py --skip-crawl --skip-parse
```

경로는 프로젝트 루트의 `kongju_rag/` 폴더로 고정되어 있어 어느 폴더에서 실행해도 됩니다.

## 6. Streamlit 실행

```bash
streamlit run kongju_rag_chatbot/app.py
# 함수별 실행 시간 측정이 필요할 때
streamlit run kongju_rag_chatbot/app_with_function_timing.py
```

## 7. 질문 유형 (기획서 시나리오)

| 질문 예 | 처리 방식 |
|---|---|
| 최근에 올라온 소식이 뭐야? | 등록일 기준 최신 글 목록 (LLM 없음) |
| 그 내용은 뭔데? / 2번 글 자세히 알려줘 | 직전 답변의 게시글 범위에서 요약 |
| 해외연수 글은 언제 올라와? | 제목 키워드 게시 월 통계 + 다음 게시 예상 시기 |
| 해외연수 글은 언제 올라와? 자격은? | 위 통계 + 최근 글 기반 RAG 답변 |
| 상명대 앵커사업단 | 키워드 일치 게시글 목록 + 요지 |
| 국가장학금 2차 신청 기간이 언제야? | 하이브리드 검색 + LLM 답변 ([문서 N] 인용) |

## 8. 검색 구조

```text
질문 → 핵심어 추출(조사 제거) ─┬─ 키워드 검색 (IDF 가중, 제목 일치 ×3)
                              └─ query embedding → FAISS
        → 게시글 단위 RRF 결합 → 최신 글 가중 → 게시글별 관련 청크(본문+첨부) 선택
        → Prompt → Ollama → Streaming Answer
```
