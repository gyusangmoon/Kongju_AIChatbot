import os
import json
import time
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
from llama_parse import LlamaParse


# ============================================================
# 1. 환경 설정
# ============================================================

load_dotenv()

API_KEY = os.getenv("LLAMA_CLOUD_API_KEY")

if not API_KEY:
    raise ValueError(
        "LLAMA_CLOUD_API_KEY가 설정되어 있지 않습니다.\n"
        ".env 파일에 API Key를 설정해주세요."
    )


# ============================================================
# 2. 경로 설정
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output" / "llamaparse"

INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. LlamaParse 설정
# ============================================================

parser = LlamaParse(
    api_key=API_KEY,

    # 결과를 Markdown 형태로 받음
    result_type="markdown",

    # 진행 상황 출력
    verbose=True,
)


# ============================================================
# 4. 파일 파싱 함수
# ============================================================

def parse_file(file_path: Path):

    print("\n" + "=" * 70)
    print("LlamaParse 시작")
    print("=" * 70)

    print(f"파일 : {file_path}")
    print(f"크기 : {file_path.stat().st_size / 1024:.2f} KB")

    start_time = time.perf_counter()

    try:

        # ----------------------------------------------------
        # LlamaParse 실행
        # ----------------------------------------------------

        documents = parser.load_data(str(file_path))

        elapsed_time = time.perf_counter() - start_time

        print("\n파싱 완료")
        print(f"처리 시간 : {elapsed_time:.2f}초")
        print(f"Document 수 : {len(documents)}")

        return documents, elapsed_time

    except Exception as e:

        elapsed_time = time.perf_counter() - start_time

        print("\n파싱 실패")
        print(f"오류 : {e}")
        print(f"처리 시간 : {elapsed_time:.2f}초")

        raise


# ============================================================
# 5. Markdown 저장
# ============================================================

def save_markdown(documents, file_path: Path):

    output_file = OUTPUT_DIR / f"{file_path.stem}.md"

    print("\nMarkdown 저장 중...")
    print(f"저장 위치 : {output_file}")

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        for i, document in enumerate(documents):

            # 페이지 구분
            if i > 0:
                f.write("\n\n")
                f.write("---")
                f.write("\n\n")

            f.write(document.text)

    print("Markdown 저장 완료")

    return output_file


# ============================================================
# 6. JSON 결과 저장
# ============================================================

def save_json(documents, file_path: Path, elapsed_time: float):

    output_file = OUTPUT_DIR / f"{file_path.stem}_metadata.json"

    total_characters = 0

    document_data = []

    for i, document in enumerate(documents):

        text = document.text or ""

        total_characters += len(text)

        document_data.append({
            "document_index": i,
            "text_length": len(text),
            "metadata": document.metadata,
        })

    result = {
        "parser": "LlamaParse",

        "input_file": {
            "name": file_path.name,
            "path": str(file_path),
            "size_bytes": file_path.stat().st_size,
        },

        "result": {
            "document_count": len(documents),
            "total_characters": total_characters,
            "processing_time_seconds": round(
                elapsed_time,
                3
            ),
        },

        "documents": document_data,

        "created_at": datetime.now().isoformat(),
    }

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            ensure_ascii=False,
            indent=2,
            default=str
        )

    print(f"Metadata 저장 완료 : {output_file}")

    return output_file


# ============================================================
# 7. 결과 미리보기
# ============================================================

def print_preview(documents):

    print("\n")
    print("=" * 70)
    print("파싱 결과 미리보기")
    print("=" * 70)

    for i, document in enumerate(documents):

        text = document.text or ""

        print(f"\n[Document {i + 1}]")
        print(f"문자 수 : {len(text)}")

        preview = text[:2000]

        print("-" * 70)
        print(preview)

        if len(text) > 2000:
            print("\n... (이하 생략)")


# ============================================================
# 8. 통계 출력
# ============================================================

def print_statistics(
    documents,
    elapsed_time: float,
    file_path: Path
):

    total_characters = sum(
        len(document.text or "")
        for document in documents
    )

    print("\n")
    print("=" * 70)
    print("LlamaParse 처리 결과")
    print("=" * 70)

    print(f"입력 파일       : {file_path.name}")
    print(f"Document 수     : {len(documents)}")
    print(f"총 문자 수      : {total_characters:,}")
    print(f"처리 시간       : {elapsed_time:.2f}초")

    if elapsed_time > 0:

        characters_per_second = (
            total_characters / elapsed_time
        )

        print(
            f"처리 속도       : "
            f"{characters_per_second:,.0f} chars/sec"
        )

    print("=" * 70)


# ============================================================
# 9. 메인
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("LlamaParse Parser Benchmark")
    print("=" * 70)

    # --------------------------------------------------------
    # input 폴더에서 파일 찾기
    # --------------------------------------------------------

    files = list(INPUT_DIR.iterdir())

    files = [
        file
        for file in files
        if file.is_file()
        and file.suffix.lower() in [
            ".pdf",
            ".docx",
            ".pptx",
            ".xlsx",
            ".hwp",
            ".hwpx"
        ]
    ]

    if not files:

        print("\ninput 폴더에 테스트 파일이 없습니다.")
        print(f"파일을 넣어주세요 : {INPUT_DIR}")

        return

    # --------------------------------------------------------
    # 파일 목록 출력
    # --------------------------------------------------------

    print("\n테스트 대상 파일")

    for i, file in enumerate(files):

        print(
            f"{i + 1}. "
            f"{file.name} "
            f"({file.stat().st_size / 1024:.2f} KB)"
        )

    # --------------------------------------------------------
    # 현재는 첫 번째 파일만 처리
    # --------------------------------------------------------

    file_path = files[0]

    print("\n")
    print(f"선택된 파일 : {file_path.name}")

    # --------------------------------------------------------
    # Parse
    # --------------------------------------------------------

    documents, elapsed_time = parse_file(
        file_path
    )

    # --------------------------------------------------------
    # Markdown 저장
    # --------------------------------------------------------

    markdown_file = save_markdown(
        documents,
        file_path
    )

    # --------------------------------------------------------
    # Metadata 저장
    # --------------------------------------------------------

    metadata_file = save_json(
        documents,
        file_path,
        elapsed_time
    )

    # --------------------------------------------------------
    # 통계
    # --------------------------------------------------------

    print_statistics(
        documents,
        elapsed_time,
        file_path
    )

    # --------------------------------------------------------
    # 미리보기
    # --------------------------------------------------------

    print_preview(
        documents
    )

    print("\n")
    print("=" * 70)
    print("완료")
    print("=" * 70)

    print(f"Markdown : {markdown_file}")
    print(f"Metadata : {metadata_file}")


# ============================================================
# 실행
# ============================================================

if __name__ == "__main__":
    main()