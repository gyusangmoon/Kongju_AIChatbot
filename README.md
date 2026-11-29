# 공주대학교 학생소식 RAG 챗봇

공주대학교 홈페이지 [학생소식 게시판](https://www.kongju.ac.kr/KNU/16909/subview.do)의 게시글과 첨부파일(PDF·HWP·XLSX 등)을 검색해, 근거 게시글과 함께 답하는 RAG 챗봇입니다. 유료 API 없이 로컬 LLM(Ollama)으로 동작합니다.

## 할 수 있는 일

| 질문 예 | 처리 방식 | LLM 사용 |
|---|---|---|
| 최근에 올라온 소식이 뭐야? | 등록일 기준 최신 글 목록 | X |
| 그 내용은 뭔데? / 2번 글 자세히 알려줘 | 직전 답변에 나온 게시글 요약 | O |
| 해외연수 글은 언제 올라와? | 제목 키워드의 월별 게시 건수와 다음 게시 예상 시기 | X |
| 해외연수 글은 언제 올라와? 자격은? | 위 통계 + 최근 글 기반 답변 | O |
| 상명대 앵커사업단 | 키워드가 일치하는 게시글 목록과 요지 | X |
| 국가장학금 2차 신청 기간이 언제야? | 하이브리드 검색 후 `[문서 N]` 인용 답변 | O |

## 구조

```text
[데이터 구축]
학생소식 게시판 → Playwright·Crawl4AI 크롤링 → LlamaParse 첨부파일 파싱
  → 전처리·청킹(500자/80자 중첩) → multilingual-e5-base 임베딩 → FAISS 색인

[질의 처리]
질문 → 의도 분류 ─┬─ 최근 소식 / 게시 시기 / 키워드 조회 → 즉시 응답
                  └─ 일반 질문 → 하이브리드 검색 → Ollama(qwen2.5:1.5b) → 스트리밍 답변
```

하이브리드 검색은 벡터 검색과 IDF 가중 키워드 검색을 게시글 단위 RRF로 결합합니다. 학생소식은 같은 공지가 해마다 반복되기 때문에, 최신 글에 가중치를 주어(1년당 약 15% 감쇠) 과거 공지가 먼저 검색되지 않도록 했습니다.

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `kongju_rag_chatbot/app.py` | Streamlit 챗봇 화면 |
| `kongju_rag_chatbot/chat_logic.py` | 의도 분류, 프롬프트, Ollama 호출, 인용 처리 |
| `kongju_rag_chatbot/rag_core.py` | 하이브리드 검색, 최근 글 조회, 게시 시기 통계 |
| `kongju_rag_chatbot/rag_pipeline.py` | 크롤링 → 파싱 → 청킹 → 임베딩 → FAISS 색인 파이프라인 |
| `kongju_rag_chatbot/app_with_function_timing.py`, `times_profiler.py` | 함수별 실행 시간 측정 |
| `crawl_gpt.py`, `llamaparse_parser.py` | 초기 크롤링·파싱 스크립트 |
| `kongju_rag/` | 수집 데이터와 FAISS 색인 (용량 문제로 저장소에 포함하지 않음) |

## 실행 방법

### 1. 설치

```bash
python -m pip install -r kongju_rag_chatbot/requirements.txt
python -m playwright install chromium
```

[Ollama](https://ollama.com)를 설치한 뒤 모델을 받습니다.

```bash
ollama pull qwen2.5:1.5b
```

### 2. 환경변수

`.env.example`을 `.env`로 복사하고 값을 채웁니다. `LLAMA_CLOUD_API_KEY`는 첨부파일 파싱(LlamaParse)에만 필요합니다.

```env
LLAMA_CLOUD_API_KEY=YOUR_API_KEY
OLLAMA_URL=http://localhost:11434/api/chat
OLLAMA_MODEL=qwen2.5:1.5b
```

### 3. 데이터 수집과 색인 구축

```bash
# 최초 전체 수집 (오래 걸림)
python kongju_rag_chatbot/rag_pipeline.py

# 새로 올라온 글만 추가 수집 후 색인 재구축
python kongju_rag_chatbot/rag_pipeline.py --incremental

# 크롤링·파싱 없이 기존 데이터로 청크와 색인만 다시 만들기
python kongju_rag_chatbot/rag_pipeline.py --skip-crawl --skip-parse
```

결과는 프로젝트 루트의 `kongju_rag/` 폴더에 저장됩니다.

### 4. 챗봇 실행

```bash
streamlit run kongju_rag_chatbot/app.py
```

## 성능

실제 게시글의 신청 기간 항목으로 만든 질문 60개로 개선 전 시스템과 비교했습니다(qwen2.5:1.5b).

| 지표 | 개선 전 | 개선 후 |
|---|---|---|
| 검색 Hit@1 (정답 글이 1위) | 80.0% | 90.0% |
| 검색 Hit@1, 해마다 반복되는 공지 | 70.0% | 85.0% |
| 답변 정확도 | 41.7% | 88.3% |
| 답변 거부율 | 11.7% | 0.0% |

## 한계

- 1.5B 소형 모델이라 비슷한 공지 여러 건을 섞거나 다른 학기 공지의 날짜로 답하는 경우가 있습니다.
- 포스터 이미지로만 올라온 게시글은 내용을 검색할 수 없습니다.
- 한 번 질문에 답하는 데 약 28초가 걸립니다(Intel i5-10210U, GeForce MX250 2GB 기준).
