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
OLLAMA_MODEL=llama3.1:8b
```

를 설정합니다.

## 4. Ollama

Ollama가 설치되어 있다면 모델을 준비합니다.

```bash
ollama pull llama3.1:8b
ollama serve
```

이미 Ollama가 백그라운드에서 실행 중이라면 `ollama serve`가 필요 없을 수 있습니다.

## 5. 테스트 수집

`rag_pipeline.py`의

```python
MAX_POSTS = 10
MAX_PAGES = 2
```

상태로 먼저 테스트합니다.

```bash
python rag_pipeline.py
```

정상적으로 다음 파일들이 생성되면 성공입니다.

```text
kongju_rag/
├─ posts/
├─ attachments/
├─ parsed/
├─ faiss_index/
│  ├─ kongju.index
│  ├─ metadata.json
│  └─ config.json
├─ chunks.json
├─ documents.json
└─ manifest.json
```

## 6. 전체 데이터 수집

테스트가 성공하면 다음과 같이 변경합니다.

```python
MAX_POSTS = None
MAX_PAGES = None
```

그리고 다시 실행합니다.

```bash
python rag_pipeline.py
```

## 7. Streamlit 실행

```bash
streamlit run app.py
```

브라우저에서 Streamlit 화면을 열고 질문합니다.

예:

- 장학금 신청 기간이 언제야?
- 학생생활관 신청 대상은 누구야?
- 첨부파일에 있는 제출서류를 알려줘.
- 이 공지의 신청 방법을 알려줘.

## 8. 중요한 점

크롤링/파싱/임베딩은 질문할 때마다 실행하지 않습니다.

한 번 구축한 FAISS를 Streamlit이 읽어서 다음 과정을 수행합니다.

```text
질문
 ↓
query embedding
 ↓
FAISS similarity search
 ↓
Top-K Chunk
 ↓
Prompt
 ↓
Ollama
 ↓
Streaming Answer
```

따라서 챗봇 사용 시 홈페이지 전체를 다시 크롤링하지 않아 빠르게 응답할 수 있습니다.
