
import asyncio
import json
import os
import re
import zipfile
import os
from dotenv import load_dotenv
from pathlib import Path
from urllib.parse import unquote, urljoin

from playwright.async_api import async_playwright

from crawl4ai import AsyncWebCrawler, CacheMode
from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig

# ============================================================
# 0. 기본 설정
# ============================================================

LIST_URL = "https://www.kongju.ac.kr/KNU/16909/subview.do"
BOARD_ID = "2132"

# None = 전체 수집
# 처음 테스트할 때는 MAX_POSTS = 10으로 바꾸세요.
MAX_POSTS = 10  
MAX_PAGES = 2
START_PAGE = 1

DOWNLOAD_ATTACHMENTS = True
RUN_LLAMAPARSE = True
RUN_FAISS = True

# 환경변수: LLAMA_CLOUD_API_KEY
load_dotenv()

LLAMA_API_KEY = os.getenv("LLAMA_CLOUD_API_KEY")

# 한국어 RAG용으로 교체하기 쉽도록 상수화
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

ROOT_DIR = Path("kongju_rag")
POST_DIR = ROOT_DIR / "posts"
ATTACH_DIR = ROOT_DIR / "attachments"
PARSED_DIR = ROOT_DIR / "parsed"
INDEX_DIR = ROOT_DIR / "faiss_index"

for directory in [POST_DIR, ATTACH_DIR, PARSED_DIR, INDEX_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

POST_URL_RE = re.compile(
    rf"^https://www\.kongju\.ac\.kr/bbs/KNU/{BOARD_ID}/(\d+)/artclView\.do$"
)

DOWNLOAD_URL_RE = re.compile(
    rf"^https://www\.kongju\.ac\.kr/bbs/KNU/{BOARD_ID}/(\d+)/download\.do"
)

PARSE_EXTENSIONS = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".xls",
    ".csv", ".txt", ".md", ".html", ".htm",
    ".hwp", ".hwpx"
}


# ============================================================
# 1. 공통 함수
# ============================================================

def get_markdown(result):
    """
    Crawl4AI 버전에 따라 result.markdown이
    문자열 또는 MarkdownGenerationResult일 수 있으므로 둘 다 처리.
    """
    markdown = getattr(result, "markdown", "") or ""

    if hasattr(markdown, "raw_markdown"):
        return markdown.raw_markdown or ""

    return str(markdown)


def get_post_id(url):
    match = POST_URL_RE.match(url)
    return match.group(1) if match else None


def normalize_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 게시판/크롤러에서 의미가 적은 요소 제거
    text = re.sub(
        r"\[단축 url\]\(javascript:[^)]+\)",
        "",
        text
    )

    text = re.sub(
        r"\[미리보기\]\([^)]+\)",
        "",
        text
    )

    return text.strip()


# ============================================================
# 2. 목록 페이지에서 게시글 URL 추출
# ============================================================

def extract_post_links(result):
    posts = []
    seen = set()

    for group in ("internal", "external"):
        for link in (result.links or {}).get(group, []):

            href = (link.get("href") or "").strip()

            if not href:
                continue

            href = urljoin(LIST_URL, href)
            href = href.split("#")[0]

            match = POST_URL_RE.match(href)

            if not match:
                continue

            post_id = match.group(1)

            if post_id in seen:
                continue

            seen.add(post_id)

            title = re.sub(
                r"\s+",
                " ",
                (link.get("text") or "").strip()
            )

            posts.append({
                "post_id": post_id,
                "title": title,
                "url": href
            })

    return posts


def extract_total_count(result):
    """
    홈페이지에 표시되는
    '12859 개'
    형태의 게시글 수를 가져온다.
    """
    text = getattr(result, "cleaned_html", "") or ""

    if not text:
        text = get_markdown(result)

    numbers = re.findall(
        r"([\d,]+)\s*개",
        text
    )

    if not numbers:
        return None

    return max(
        int(value.replace(",", ""))
        for value in numbers
    )


# ============================================================
# 3. 페이지네이션
#
# 공주대 게시판은 JS 기반 페이지 이동을 사용하므로
# Crawl4AI session + js_code_before_wait를 사용한다.
# ============================================================

NEXT_PAGE_JS = """
(() => {

    const getPostLinks = () => {
        return [...document.querySelectorAll('a')]
            .filter(a =>
                /\\/bbs\\/KNU\\/2132\\/\\d+\\/artclView\\.do/
                .test(a.getAttribute('href') || '')
            );
    };

    const before =
        getPostLinks().map(a => a.href)[0] || "";

    window.__kongju_before_post = before;
    window.__kongju_no_next = false;

    const anchors =
        [...document.querySelectorAll('a')];

    const next = anchors.find(a => {

        const text =
            (a.innerText || a.textContent || "").trim();

        const aria =
            a.getAttribute("aria-label") || "";

        const title =
            a.getAttribute("title") || "";

        return (
            text.includes("다음 페이지") ||
            aria.includes("다음 페이지") ||
            title.includes("다음 페이지")
        );
    });

    if (!next) {
        window.__kongju_no_next = true;
        return;
    }

    next.click();
})();
"""


WAIT_FOR_NEXT = """
js:() => {

    if (window.__kongju_no_next) {
        return true;
    }

    const first =
        [...document.querySelectorAll('a')]
            .filter(a =>
                /\\/bbs\\/KNU\\/2132\\/\\d+\\/artclView\\.do/
                .test(a.getAttribute('href') || '')
            )
            .map(a => a.href)[0] || "";

    return (
        first &&
        first !== window.__kongju_before_post
    );
}
"""


async def crawl_all_post_links(crawler):

    session_id = "kongju_list_session"

    # -----------------------------
    # 첫 페이지
    # -----------------------------

    first_config = CrawlerRunConfig(
        session_id=session_id,
        cache_mode=CacheMode.BYPASS,
        word_count_threshold=1,
        delay_before_return_html=1.0
    )

    result = await crawler.arun(
        url=LIST_URL,
        config=first_config
    )

    if not result.success:
        raise RuntimeError(
            f"목록 페이지 실패: {result.error_message}"
        )

    total_count = extract_total_count(result)

    all_posts = {}

    def collect(result, page):
        page_posts = extract_post_links(result)

        new_count = 0

        for post in page_posts:

            post_id = post["post_id"]

            if post_id not in all_posts:
                all_posts[post_id] = post
                new_count += 1

        print(
            f"[목록 {page}페이지] "
            f"발견={len(page_posts)}, "
            f"신규={new_count}, "
            f"누적={len(all_posts)}"
        )

        return new_count

    collect(result, 1)

    page = 1

    while True:

        if MAX_PAGES is not None:
            if page >= MAX_PAGES:
                break

        config = CrawlerRunConfig(
            session_id=session_id,
            cache_mode=CacheMode.BYPASS,
            word_count_threshold=1,
            js_code_before_wait=NEXT_PAGE_JS,
            wait_for=WAIT_FOR_NEXT,
            js_only=True,
            delay_before_return_html=0.5
        )

        next_result = await crawler.arun(
            url=LIST_URL,
            config=config
        )

        if not next_result.success:
            print(
                f"[목록 {page + 1}페이지 실패] "
                f"{next_result.error_message}"
            )
            break

        page += 1

        new_count = collect(
            next_result,
            page
        )

        # 다음 페이지가 없거나
        # 새로운 게시글이 더 이상 나오지 않는 경우
        if new_count == 0:
            print(
                "새 게시글이 없어 "
                "페이지 순회를 종료합니다."
            )
            break

        # 홈페이지 표시 게시글 수에 도달한 경우
        if (
            total_count is not None
            and len(all_posts) >= total_count
        ):
            print(
                f"게시판 표시 총 게시글 수 "
                f"{total_count}개에 도달했습니다."
            )
            break

    try:
        await crawler.crawler_strategy.kill_session(
            session_id
        )
    except Exception:
        pass

    return (
        list(all_posts.values()),
        total_count,
        page
    )


# ============================================================
# 4. 게시글 상세 페이지 크롤링
# ============================================================

def extract_metadata(
    markdown,
    url,
    fallback_title=""
):

    def find(pattern):

        match = re.search(
            pattern,
            markdown,
            re.I | re.S
        )

        if not match:
            return ""

        return re.sub(
            r"\s+",
            " ",
            match.group(1)
        ).strip()

    title = (
        find(r"##\s+(.+?)(?:\n|$)")
        or fallback_title
    )

    author = find(
        r"작성자\s*\n+\s*(.+?)(?:\n|$)"
    )

    date = find(
        r"등록일\s*\n+\s*(.+?)(?:\n|$)"
    )

    modified = find(
        r"수정일\s*\n+\s*(.+?)(?:\n|$)"
    )

    return {
        "post_id": get_post_id(url),
        "title": title,
        "author": author,
        "date": date,
        "modified": modified,
        "url": url
    }


def extract_attachment_links(result):

    attachments = []
    seen = set()

    for group in ("internal", "external"):

        for link in (result.links or {}).get(group, []):

            href = urljoin(
                result.url or LIST_URL,
                (link.get("href") or "").strip()
            )

            if not DOWNLOAD_URL_RE.match(href):
                continue

            href = href.split("#")[0]

            if href in seen:
                continue

            seen.add(href)

            filename = (
                link.get("text")
                or link.get("title")
                or "attachment"
            )

            filename = re.sub(
                r"\s+",
                " ",
                filename
            ).strip()

            filename = re.sub(
                r'[\\/:*?"<>|]',
                "_",
                filename
            )

            attachments.append({
                "filename": filename,
                "url": href
            })

    return attachments


async def crawl_post(
    crawler,
    post
):

    config = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        word_count_threshold=1,
        excluded_tags=[
            "script",
            "style",
            "nav",
            "footer"
        ],
        remove_forms=True,
        remove_overlay_elements=True,
        delay_before_return_html=0.5
    )

    result = await crawler.arun(
        url=post["url"],
        config=config
    )

    if not result.success:

        return {
            **post,
            "success": False,
            "error": result.error_message,
            "markdown": "",
            "attachments": []
        }

    markdown = normalize_text(
        get_markdown(result)
    )

    metadata = extract_metadata(
        markdown,
        post["url"],
        post.get("title", "")
    )

    attachments = extract_attachment_links(
        result
    )

    return {
        **metadata,
        "success": True,
        "markdown": markdown,
        "attachments": attachments
    }


# ============================================================
# 5. 첨부파일 다운로드
# ============================================================

def safe_filename(filename):

    filename = unquote(filename)

    filename = Path(filename).name

    filename = re.sub(
        r'[\\/:*?"<>|]',
        "_",
        filename
    )

    return (
        filename[:180]
        or "attachment"
    )


async def download_file_with_browser(
    page,
    url,
    destination
):
    """
    공주대 download.do 첨부파일을 Chromium으로 다운로드한다.

    공주대 download.do는 일반 HTML 페이지가 아니라
    파일 다운로드 응답(Content-Disposition)을 반환할 수 있다.
    이 경우 page.goto()가 "Download is starting" 예외를
    발생시키더라도 실제 다운로드 이벤트는 정상적으로 발생할 수 있다.
    따라서 expect_download()로 다운로드 이벤트를 감싼다.
    """

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"[DOWNLOAD] {url}")

    try:
        async with page.expect_download(
            timeout=60000
        ) as download_info:

            try:
                await page.goto(
                    url,
                    wait_until="commit",
                    timeout=60000
                )

            except Exception as goto_error:
                error_text = str(goto_error)

                # 파일 다운로드가 시작되면 Playwright의
                # page.goto()가 이 메시지를 예외로 던질 수 있다.
                if "Download is starting" not in error_text:
                    raise

        download = await download_info.value

        await download.save_as(
            str(destination)
        )

        if (
            not destination.exists()
            or destination.stat().st_size == 0
        ):
            raise RuntimeError(
                "다운로드 이벤트는 발생했지만 "
                "저장된 파일이 없거나 0바이트입니다."
            )

        print(
            f"[DOWNLOAD OK] {destination} "
            f"({destination.stat().st_size:,} bytes)"
        )

        return True, ""

    except Exception as error:
        print(
            f"[DOWNLOAD FAIL] {url}"
        )
        print(
            f"ERROR: {error}"
        )
        return False, str(error)


async def download_attachments(
    posts,
    page
):
    """Playwright 브라우저 세션으로 모든 첨부파일을 다운로드한다."""

    print("\n===== 첨부파일 다운로드 =====")

    total = sum(
        len(post.get("attachments", []))
        for post in posts
        if post.get("success")
    )

    current = 0
    success_count = 0
    fail_count = 0

    print(
        f"다운로드 대상 첨부파일: {total}개"
    )

    for post in posts:
        if not post.get("success"):
            continue

        post_dir = (
            ATTACH_DIR /
            str(post["post_id"])
        )

        post_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for attachment in post.get("attachments", []):
            current += 1

            filename = safe_filename(
                attachment.get("filename", "attachment")
            )

            destination = (
                post_dir /
                filename
            )

            print(
                f"\n[{current}/{total}] {filename}"
            )

            # 이미 정상적으로 다운로드된 파일은 재사용한다.
            if (
                destination.exists()
                and destination.stat().st_size > 0
            ):
                print(
                    f"[SKIP] 이미 존재: {destination}"
                )

                attachment["local_path"] = str(destination)
                attachment["download_success"] = True
                success_count += 1
                continue

            success, error = await download_file_with_browser(
                page,
                attachment["url"],
                destination
            )

            if success:
                success_count += 1
                attachment["local_path"] = str(destination)
                attachment["download_success"] = True
                attachment.pop("download_error", None)
            else:
                fail_count += 1
                attachment["local_path"] = str(destination)
                attachment["download_success"] = False
                attachment["download_error"] = error

            # 공주대 서버에 너무 빠르게 연속 요청하지 않는다.
            await asyncio.sleep(0.5)

    print("\n===== 첨부파일 다운로드 완료 =====")
    print(f"성공: {success_count}")
    print(f"실패: {fail_count}")
    print(f"전체: {total}")

    return posts


def extract_zip_files():

    for zip_path in ATTACH_DIR.rglob(
        "*.zip"
    ):

        target = zip_path.with_suffix("")

        target.mkdir(
            parents=True,
            exist_ok=True
        )

        try:

            with zipfile.ZipFile(
                zip_path
            ) as archive:

                for member in archive.infolist():

                    target_path = (
                        target /
                        member.filename
                    ).resolve()

                    # ZIP Slip 방지
                    if not str(
                        target_path
                    ).startswith(
                        str(target.resolve())
                    ):
                        continue

                    archive.extract(
                        member,
                        target
                    )

            print(
                f"[ZIP] {zip_path}"
            )

        except Exception as error:

            print(
                f"[ZIP FAIL] "
                f"{zip_path}: {error}"
            )


# ============================================================
# 6. LlamaParse
# ============================================================

def collect_parse_targets():

    files = []

    for path in ATTACH_DIR.rglob("*"):

        if not path.is_file():
            continue

        if (
            path.suffix.lower()
            in PARSE_EXTENSIONS
        ):

            files.append(path)

    return sorted(files)


def parse_documents():

    if not LLAMA_API_KEY:

        raise RuntimeError(
            "\nLLAMA_CLOUD_API_KEY가 없습니다.\n"
            "Windows CMD:\n"
            "set LLAMA_CLOUD_API_KEY=YOUR_API_KEY\n\n"
            "PowerShell:\n"
            "$env:LLAMA_CLOUD_API_KEY='YOUR_API_KEY'"
        )

    from llama_parse import LlamaParse

    parser = LlamaParse(
        api_key=LLAMA_API_KEY,
        result_type="markdown"
    )

    targets = collect_parse_targets()

    print(
        f"\n===== LlamaParse "
        f"대상: {len(targets)}개 ====="
    )

    manifest = []

    for path in targets:

        relative = path.relative_to(
            ATTACH_DIR
        )

        output_dir = (
            PARSED_DIR /
            relative.parent
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output = (
            output_dir /
            f"{path.stem}.md"
        )

        if (
            output.exists()
            and output.stat().st_size > 0
        ):

            print(
                f"[SKIP PARSE] {path}"
            )

            manifest.append({
                "file": str(path),
                "output": str(output),
                "success": True,
                "cached": True
            })

            continue

        try:

            documents = parser.load_data(
                str(path)
            )

            text = "\n\n".join(
                getattr(
                    document,
                    "text",
                    str(document)
                )
                for document in documents
            )

            output.write_text(
                text,
                encoding="utf-8"
            )

            print(
                f"[PARSED] "
                f"{path} -> {output}"
            )

            manifest.append({
                "file": str(path),
                "output": str(output),
                "success": True
            })

        except Exception as error:

            print(
                f"[PARSE FAIL] "
                f"{path}: {error}"
            )

            manifest.append({
                "file": str(path),
                "success": False,
                "error": str(error)
            })

    (
        PARSED_DIR /
        "manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


# ============================================================
# 7. 게시글 + 파싱 문서 통합
# ============================================================

def build_documents(posts):

    documents = []

    # -------------------------
    # 게시글 본문
    # -------------------------

    for post in posts:

        if not post.get("success"):
            continue

        text = normalize_text(
            post.get("markdown", "")
        )

        if len(text) < 20:
            continue

        documents.append({
            "text": text,
            "metadata": {
                "source_type": "post",
                "post_id": post["post_id"],
                "title": post.get(
                    "title",
                    ""
                ),
                "author": post.get(
                    "author",
                    ""
                ),
                "date": post.get(
                    "date",
                    ""
                ),
                "url": post["url"]
            }
        })

    # -------------------------
    # 첨부파일
    # -------------------------

    for path in PARSED_DIR.rglob(
        "*.md"
    ):

        if path.name == "manifest.md":
            continue

        text = path.read_text(
            encoding="utf-8"
        ).strip()

        if len(text) < 20:
            continue

        relative = path.relative_to(
            PARSED_DIR
        )

        post_id = (
            relative.parts[0]
            if relative.parts
            else ""
        )

        documents.append({
            "text": text,
            "metadata": {
                "source_type": "attachment",
                "post_id": post_id,
                "file_name": path.stem,
                "file_path": str(path)
            }
        })

    return documents


# ============================================================
# 8. RecursiveCharacterTextSplitter
# ============================================================

def split_documents(documents):

    from langchain_text_splitters import (
        RecursiveCharacterTextSplitter
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            ". ",
            "。",
            " ",
            ""
        ]
    )

    chunks = []

    for document in documents:

        pieces = splitter.split_text(
            document["text"]
        )

        for index, piece in enumerate(
            pieces
        ):

            piece = piece.strip()

            if not piece:
                continue

            chunks.append({
                "chunk_id":
                    f"{document['metadata'].get('post_id', 'unknown')}"
                    f"_{len(chunks)}",

                "text": piece,

                "metadata": {
                    **document["metadata"],
                    "chunk_index": index
                }
            })

    output = ROOT_DIR / "chunks.json"

    output.write_text(
        json.dumps(
            chunks,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print(
        f"[CHUNK] {len(chunks)}개 -> {output}"
    )

    return chunks


# ============================================================
# 9. HuggingFace Embedding + FAISS
# ============================================================

def build_faiss(chunks):

    import faiss
    import numpy as np
    from sentence_transformers import (
        SentenceTransformer
    )

    if not chunks:
        raise RuntimeError(
            "임베딩할 Chunk가 없습니다."
        )

    print(
        f"\n===== Embedding =====\n"
        f"Model: {EMBEDDING_MODEL}"
    )

    model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    texts = [
        f"passage: {chunk['text']}"
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    dimension = embeddings.shape[1]

    # normalized vector + IP
    # = cosine similarity
    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(embeddings)

    index_path = (
        INDEX_DIR /
        "kongju.index"
    )

    metadata_path = (
        INDEX_DIR /
        "metadata.json"
    )

    faiss.write_index(
        index,
        str(index_path)
    )

    metadata_path.write_text(
        json.dumps(
            chunks,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print(
        f"[FAISS] vectors={index.ntotal}"
    )

    print(
        f"[FAISS] dimension={dimension}"
    )

    print(
        f"[FAISS] index={index_path}"
    )

    print(
        f"[FAISS] metadata={metadata_path}"
    )


# ============================================================
# 10. 전체 실행
# ============================================================

async def main():

    print("=" * 80)
    print(
        "공주대학교 학생소식 "
        "RAG 전체 데이터 파이프라인"
    )
    print("=" * 80)

    browser_config = BrowserConfig(
        headless=True,
        verbose=False
    )

    async with AsyncWebCrawler(
        config=browser_config
    ) as crawler:

        # ====================================================
        # STEP 1
        # 게시판 전체 페이지
        # -> 게시글 URL
        # -> 상세 게시글
        # -> 첨부파일 URL
        # ====================================================

        print("\n[STEP 1] 전체 게시글 수집")

        (
            post_links,
            total_count,
            page_count
        ) = await crawl_all_post_links(
            crawler
        )

        print("\n===== 수집 검증 =====")
        print(
            f"홈페이지 표시 게시글: "
            f"{total_count}"
        )

        print(
            f"순회한 페이지: "
            f"{page_count}"
        )

        print(
            f"고유 게시글 URL: "
            f"{len(post_links)}"
        )

        if MAX_POSTS is not None:

            post_links = post_links[
                :MAX_POSTS
            ]

            print(
                f"테스트 제한 적용: "
                f"{len(post_links)}"
            )

        posts = []

        for index, post in enumerate(
            post_links,
            start=1
        ):

            print(
                f"\n[{index}/"
                f"{len(post_links)}] "
                f"{post['title']}"
            )

            data = await crawl_post(
                crawler,
                post
            )

            posts.append(data)

            # 개별 저장
            # 중간에 프로그램이 종료돼도
            # 이미 성공한 게시글은 보존
            output = (
                POST_DIR /
                f"{post['post_id']}.json"
            )

            output.write_text(
                json.dumps(
                    data,
                    ensure_ascii=False,
                    indent=2
                ),
                encoding="utf-8"
            )

    # ========================================================
    # STEP 1-2
    # 브라우저 기반 첨부파일 다운로드
    # ========================================================

    if DOWNLOAD_ATTACHMENTS:

        print(
            "\n[STEP 1-2] "
            "첨부파일 다운로드"
        )

        async with async_playwright() as p:

            browser = await p.chromium.launch(
                headless=True
            )

            context = await browser.new_context(
                accept_downloads=True
            )

            page = await context.new_page()

            try:
                # 먼저 게시판에 접속해 브라우저 세션을 준비한다.
                await page.goto(
                    LIST_URL,
                    wait_until="domcontentloaded",
                    timeout=60000
                )

                print(
                    "공주대 브라우저 세션 준비 완료"
                )

                posts = await download_attachments(
                    posts,
                    page
                )

            finally:
                await context.close()
                await browser.close()

        extract_zip_files()

    posts_file = (
        ROOT_DIR /
        "posts.json"
    )

    posts_file.write_text(
        json.dumps(
            posts,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    # ========================================================
    # STEP 2
    # LlamaParse
    # ========================================================

    if RUN_LLAMAPARSE:

        print(
            "\n[STEP 2] "
            "LlamaParse"
        )

        parse_documents()

    # ========================================================
    # STEP 3
    # 게시글 + 문서 통합
    # ========================================================

    print(
        "\n[STEP 3] "
        "Document 통합"
    )

    documents = build_documents(
        posts
    )

    print(
        f"Document 수: "
        f"{len(documents)}"
    )

    # ========================================================
    # STEP 4
    # RecursiveCharacterTextSplitter
    # ========================================================

    print(
        "\n[STEP 4] "
        "Chunk 생성"
    )

    chunks = split_documents(
        documents
    )

    # ========================================================
    # STEP 5
    # HuggingFace Embedding
    # + FAISS
    # ========================================================

    if RUN_FAISS:

        print(
            "\n[STEP 5] "
            "Embedding + FAISS"
        )

        build_faiss(
            chunks
        )

    # ========================================================
    # 최종 검증 파일
    # ========================================================

    manifest = {

        "board_url":
            LIST_URL,

        "board_id":
            BOARD_ID,

        "site_total_count":
            total_count,

        "list_pages_crawled":
            page_count,

        "unique_post_links":
            len(post_links),

        "successful_posts":
            sum(
                1
                for post in posts
                if post.get("success")
            ),

        "failed_posts":
            sum(
                1
                for post in posts
                if not post.get("success")
            ),

        "attachment_count":
            sum(
                len(
                    post.get(
                        "attachments",
                        []
                    )
                )
                for post in posts
            ),

        "documents":
            len(documents),

        "chunks":
            len(chunks),

        "embedding_model":
            EMBEDDING_MODEL,

        "chunk_size":
            CHUNK_SIZE,

        "chunk_overlap":
            CHUNK_OVERLAP
    }

    manifest_file = (
        ROOT_DIR /
        "manifest.json"
    )

    manifest_file.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 80)
    print(
        "전체 파이프라인 완료"
    )
    print("=" * 80)

    print(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
