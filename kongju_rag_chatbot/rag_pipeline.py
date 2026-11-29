import asyncio
import json
import os
import re
import zipfile
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import unquote, urljoin

import numpy as np
import faiss
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

from crawl4ai import AsyncWebCrawler, CacheMode
from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
from playwright.async_api import async_playwright

load_dotenv()

# ============================================================
# 0. 기본 설정
# ============================================================

LIST_URL = "https://www.kongju.ac.kr/KNU/16909/subview.do"
BOARD_ID = "2132"

# 테스트할 때만 숫자로 제한하세요.
# 전체 수집은 None으로 설정합니다.
MAX_POSTS = None
MAX_PAGES = None
# MAX_POSTS = None
# MAX_PAGES = None

DOWNLOAD_ATTACHMENTS = True
RUN_LLAMAPARSE = True
RUN_FAISS = True

LLAMA_API_KEY = os.getenv("LLAMA_CLOUD_API_KEY")
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"

CHUNK_SIZE = 500    
CHUNK_OVERLAP = 80

# 실행 위치와 무관하게 프로젝트 루트(d:\산학과제)의 kongju_rag 폴더를 사용한다.
ROOT_DIR = Path(__file__).resolve().parent.parent / "kongju_rag"
POST_DIR = ROOT_DIR / "posts"
ATTACH_DIR = ROOT_DIR / "attachments"
PARSED_DIR = ROOT_DIR / "parsed"
INDEX_DIR = ROOT_DIR / "faiss_index"
LOG_DIR = ROOT_DIR / "logs"
PAGINATION_LOG = LOG_DIR / "pagination.jsonl"

for directory in [POST_DIR, ATTACH_DIR, PARSED_DIR, INDEX_DIR, LOG_DIR]:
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
# 공통 함수
# ============================================================

def write_pagination_log(record):
    """Append one structured pagination diagnostic record."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **record
    }
    with PAGINATION_LOG.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_pagination_candidates(result):
    """Describe pagination-like links visible in Crawl4AI's extracted links."""
    candidates = []
    for group in (getattr(result, "links", {}) or {}).values():
        for link in group or []:
            text = re.sub(r"\s+", " ", (link.get("text") or "").strip())
            href = (link.get("href") or "").strip()
            if re.search(r"다음|next|page|페이지|[0-9]", text + " " + href, re.I):
                candidates.append({"text": text, "href": href})
    return candidates

def get_markdown(result):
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
    text = re.sub(r"\[단축 url\]\(javascript:[^)]+\)", "", text)
    text = re.sub(r"\[미리보기\]\([^)]+\)", "", text)
    return text.strip()


# ============================================================
# STEP 1. Playwright/Crawl4AI 크롤링
# ============================================================

def extract_post_links(result):
    posts = []
    seen = set()

    for group in ("internal", "external"):
        for link in (result.links or {}).get(group, []):
            href = (link.get("href") or "").strip()
            if not href:
                continue

            href = urljoin(LIST_URL, href).split("#")[0]
            match = POST_URL_RE.match(href)
            if not match:
                continue

            post_id = match.group(1)
            if post_id in seen:
                continue

            seen.add(post_id)
            title = re.sub(r"\s+", " ", (link.get("text") or "").strip())

            posts.append({
                "post_id": post_id,
                "title": title,
                "url": href
            })

    return posts


def extract_total_count(result):
    text = getattr(result, "cleaned_html", "") or get_markdown(result)
    numbers = re.findall(r"([\d,]+)\s*개", text)

    if not numbers:
        return None

    return max(int(value.replace(",", "")) for value in numbers)


NEXT_PAGE_JS = """
(() => {
    const getPostLinks = () => {
        return [...document.querySelectorAll('a')]
            .filter(a =>
                /\\/bbs\\/KNU\\/2132\\/\\d+\\/artclView\\.do/
                .test(a.getAttribute('href') || '')
            );
    };

    const before = getPostLinks().map(a => a.href)[0] || "";
    window.__kongju_before_post = before;
    window.__kongju_no_next = false;

    const anchors = [...document.querySelectorAll('a')];

    const next = anchors.find(a => {
        const text = (a.innerText || a.textContent || "").trim();
        const aria = a.getAttribute("aria-label") || "";
        const title = a.getAttribute("title") || "";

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

    return first && first !== window.__kongju_before_post;
}
"""


async def crawl_all_post_links(crawler, log=print, known_ids=None):
    """목록 페이지를 순회하며 게시글 링크를 모은다.

    known_ids 가 주어지면(증분 수집) 한 페이지의 글이 모두 이미 수집된 글일 때 멈춘다.
    게시판은 최신순이므로 그 뒤 페이지는 전부 이미 가진 글이다.
    """
    known_ids = known_ids or set()
    session_id = "kongju_list_session"

    first_config = CrawlerRunConfig(
        session_id=session_id,
        cache_mode=CacheMode.BYPASS,
        word_count_threshold=1,
        delay_before_return_html=1.0
    )

    result = await crawler.arun(url=LIST_URL, config=first_config)

    if not result.success:
        raise RuntimeError(f"목록 페이지 실패: {result.error_message}")

    total_count = extract_total_count(result)
    all_posts = {}

    def collect(result, page):
        page_posts = extract_post_links(result)
        new_count = 0

        for post in page_posts:
            if post["post_id"] not in all_posts:
                all_posts[post["post_id"]] = post
                new_count += 1

        log(
            f"[목록 {page}페이지] 발견={len(page_posts)}, "
            f"신규={new_count}, 누적={len(all_posts)}"
        )
        return new_count

    collect(result, 1)
    page = 1
    first_page_posts = extract_post_links(result)
    first_page_all_known = bool(known_ids) and bool(first_page_posts) and all(
        post["post_id"] in known_ids for post in first_page_posts
    )

    while not first_page_all_known:
        if MAX_PAGES is not None and page >= MAX_PAGES:
            break

        before_posts = extract_post_links(result)
        before_first = before_posts[0]["post_id"] if before_posts else None
        before_candidates = get_pagination_candidates(result)

        config = CrawlerRunConfig(
            session_id=session_id,
            cache_mode=CacheMode.BYPASS,
            word_count_threshold=1,
            js_code_before_wait=NEXT_PAGE_JS,
            wait_for=WAIT_FOR_NEXT,
            js_only=True,
            delay_before_return_html=0.5
        )

        next_result = await crawler.arun(url=LIST_URL, config=config)

        if not next_result.success:
            write_pagination_log({
                "from_page": page,
                "to_page": page + 1,
                "status": "crawl_failed",
                "error": next_result.error_message,
                "before_first_post_id": before_first,
                "pagination_candidates_before": before_candidates
            })
            log(f"[목록 {page + 1}페이지 실패] {next_result.error_message}")
            break

        after_posts = extract_post_links(next_result)
        after_first = after_posts[0]["post_id"] if after_posts else None
        changed = bool(after_first and after_first != before_first)
        page += 1
        new_count = collect(next_result, page)

        stop_reason = None
        if new_count == 0:
            stop_reason = "no_new_posts"
        elif known_ids and after_posts and all(
            post["post_id"] in known_ids for post in after_posts
        ):
            stop_reason = "reached_already_collected_posts"

        write_pagination_log({
            "from_page": page - 1,
            "to_page": page,
            "status": "advanced" if changed else "same_first_post_or_empty",
            "before_first_post_id": before_first,
            "after_first_post_id": after_first,
            "first_post_changed": changed,
            "posts_found_on_result": len(after_posts),
            "new_posts": new_count,
            "cumulative_posts": len(all_posts),
            "detected_total_count": total_count,
            "pagination_candidates_before": before_candidates,
            "stop_reason": stop_reason
        })

        if stop_reason:
            log(f"[페이지 순회 중단] 사유={stop_reason}, 로그={PAGINATION_LOG}")
            break
        result = next_result

    try:
        await crawler.crawler_strategy.kill_session(session_id)
    except Exception:
        pass

    return list(all_posts.values()), total_count, page


def extract_metadata(markdown, url, fallback_title=""):
    def find(pattern):
        match = re.search(pattern, markdown, re.I | re.S)
        if not match:
            return ""
        return re.sub(r"\s+", " ", match.group(1)).strip()

    return {
        "post_id": get_post_id(url),
        "title": find(r"##\s+(.+?)(?:\n|$)") or fallback_title,
        "author": find(r"작성자\s*\n+\s*(.+?)(?:\n|$)"),
        "date": find(r"등록일\s*\n+\s*(.+?)(?:\n|$)"),
        "modified": find(r"수정일\s*\n+\s*(.+?)(?:\n|$)"),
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

            filename = re.sub(r"\s+", " ", filename).strip()
            filename = re.sub(r'[\\/:*?"<>|]', "_", filename)

            attachments.append({
                "filename": filename,
                "url": href
            })

    return attachments


async def crawl_post(crawler, post):
    config = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        word_count_threshold=1,
        excluded_tags=["script", "style", "nav", "footer"],
        remove_forms=True,
        remove_overlay_elements=True,
        delay_before_return_html=0.5
    )

    result = await crawler.arun(url=post["url"], config=config)

    if not result.success:
        return {
            **post,
            "success": False,
            "error": result.error_message,
            "markdown": "",
            "attachments": []
        }

    markdown = normalize_text(get_markdown(result))
    metadata = extract_metadata(markdown, post["url"], post.get("title", ""))
    attachments = extract_attachment_links(result)

    return {
        **metadata,
        "success": True,
        "markdown": markdown,
        "attachments": attachments
    }


def safe_filename(filename):
    filename = unquote(filename)
    filename = Path(filename).name
    filename = re.sub(r'[\\/:*?"<>|]', "_", filename)
    return filename[:180] or "attachment"


async def download_file_with_browser(page, url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)

    try:
        async with page.expect_download(timeout=60000) as download_info:
            try:
                await page.goto(
                    url,
                    wait_until="commit",
                    timeout=60000
                )
            except Exception as error:
                if "Download is starting" not in str(error):
                    raise

        download = await download_info.value
        await download.save_as(str(destination))

        if not destination.exists() or destination.stat().st_size == 0:
            raise RuntimeError("다운로드 파일이 없거나 0바이트입니다.")

        return True, ""

    except Exception as error:
        return False, str(error)


async def download_attachments(posts, page, log=print):
    total = sum(
        len(post.get("attachments", []))
        for post in posts
        if post.get("success")
    )

    current = 0

    for post in posts:
        if not post.get("success"):
            continue

        post_dir = ATTACH_DIR / str(post["post_id"])
        post_dir.mkdir(parents=True, exist_ok=True)

        for attachment in post.get("attachments", []):
            current += 1

            filename = safe_filename(
                attachment.get("filename", "attachment")
            )
            destination = post_dir / filename

            log(f"[DOWNLOAD {current}/{total}] {filename}")

            if destination.exists() and destination.stat().st_size > 0:
                attachment["local_path"] = str(destination)
                attachment["download_success"] = True
                continue

            success, error = await download_file_with_browser(
                page,
                attachment["url"],
                destination
            )

            attachment["local_path"] = str(destination)
            attachment["download_success"] = success

            if not success:
                attachment["download_error"] = error

            await asyncio.sleep(0.5)

    return posts


def extract_zip_files():
    for zip_path in ATTACH_DIR.rglob("*.zip"):
        target = zip_path.with_suffix("")
        target.mkdir(parents=True, exist_ok=True)

        try:
            with zipfile.ZipFile(zip_path) as archive:
                for member in archive.infolist():
                    target_path = (target / member.filename).resolve()

                    if not str(target_path).startswith(str(target.resolve())):
                        continue

                    archive.extract(member, target)

        except Exception as error:
            print(f"[ZIP FAIL] {zip_path}: {error}")


def load_existing_posts():
    posts_file = ROOT_DIR / "posts.json"
    if not posts_file.exists():
        return []
    return json.loads(posts_file.read_text(encoding="utf-8"))


async def run_crawling(log=print, incremental=False):
    browser_config = BrowserConfig(headless=True, verbose=False)

    existing = load_existing_posts() if incremental else []
    existing_by_id = {
        str(post["post_id"]): post for post in existing if post.get("success")
    }
    if incremental:
        log(f"[증분 수집] 기존 게시글 {len(existing_by_id)}건은 다시 크롤링하지 않습니다.")

    async with AsyncWebCrawler(config=browser_config) as crawler:
        post_links, total_count, page_count = await crawl_all_post_links(
            crawler, log, known_ids=set(existing_by_id)
        )

        post_links = [
            post for post in post_links
            if str(post["post_id"]) not in existing_by_id
        ]

        if MAX_POSTS is not None:
            post_links = post_links[:MAX_POSTS]

        posts = []

        for index, post in enumerate(post_links, start=1):
            log(
                f"[게시글 {index}/{len(post_links)}] "
                f"{post['title']}"
            )

            data = await crawl_post(crawler, post)
            posts.append(data)

            output = POST_DIR / f"{post['post_id']}.json"
            output.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )

    if DOWNLOAD_ATTACHMENTS:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(accept_downloads=True)
            page = await context.new_page()

            try:
                await page.goto(
                    LIST_URL,
                    wait_until="domcontentloaded",
                    timeout=60000
                )
                posts = await download_attachments(posts, page, log)
            finally:
                await context.close()
                await browser.close()

        extract_zip_files()

    if incremental:
        log(f"[증분 수집] 신규 게시글 {len(posts)}건")
        new_ids = {str(post["post_id"]) for post in posts}
        posts = posts + [
            post for post in existing if str(post.get("post_id")) not in new_ids
        ]

    posts_file = ROOT_DIR / "posts.json"
    posts_file.write_text(
        json.dumps(posts, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return posts, total_count, page_count


# ============================================================
# STEP 2. LlamaParse
# ============================================================

def collect_parse_targets():
    return sorted(
        path
        for path in ATTACH_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in PARSE_EXTENSIONS
    )


def parse_documents(log=print):
    if not LLAMA_API_KEY:
        raise RuntimeError(
            "LLAMA_CLOUD_API_KEY가 없습니다. .env 파일에 API Key를 설정하세요."
        )

    from llama_parse import LlamaParse

    parser = LlamaParse(
        api_key=LLAMA_API_KEY,
        result_type="markdown"
    )

    targets = collect_parse_targets()
    manifest = []

    for path in targets:
        relative = path.relative_to(ATTACH_DIR)
        output_dir = PARSED_DIR / relative.parent
        output_dir.mkdir(parents=True, exist_ok=True)

        output = output_dir / f"{path.stem}.md"

        if output.exists() and output.stat().st_size > 0:
            manifest.append({
                "file": str(path),
                "output": str(output),
                "success": True,
                "cached": True
            })
            continue

        try:
            documents = parser.load_data(str(path))

            text = "\n\n".join(
                getattr(document, "text", str(document))
                for document in documents
            )

            output.write_text(text, encoding="utf-8")

            manifest.append({
                "file": str(path),
                "output": str(output),
                "success": True
            })

            log(f"[PARSED] {path}")

        except Exception as error:
            manifest.append({
                "file": str(path),
                "success": False,
                "error": str(error)
            })

            log(f"[PARSE FAIL] {path}: {error}")

    (PARSED_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


# ============================================================
# STEP 3. Document 통합
# ============================================================

_POST_HEADER_RE = re.compile(
    r"^.*(?:수정일|등록일)\s*\n\s*\d{4}\.\d{2}\.\d{2}[^\n]*\n?",
    re.S,
)


def strip_post_header(text):
    """게시판 머리말(;) 글번호/제목/작성자/조회수/등록일/수정일)을 제거한다.

    제목·작성자·날짜는 metadata에 따로 저장되고, 머리말이 본문 임베딩에 섞이면
    모든 게시글의 첫 청크가 서로 비슷해져 검색 품질이 떨어진다.
    """
    head, tail = text[:700], text[700:]
    stripped = _POST_HEADER_RE.sub("", head, count=1)
    return (stripped + tail).strip() if stripped != head else text


def build_documents(posts):
    documents = []
    post_meta = {}

    for post in posts:
        if not post.get("success"):
            continue

        metadata = {
            "source_type": "post",
            "post_id": post["post_id"],
            "title": post.get("title", ""),
            "author": post.get("author", ""),
            "date": post.get("date", ""),
            "url": post["url"]
        }
        post_meta[str(post["post_id"])] = metadata

        text = strip_post_header(normalize_text(post.get("markdown", "")))

        if len(text) < 20:
            continue

        documents.append({"text": text, "metadata": metadata})

    for path in PARSED_DIR.rglob("*.md"):
        if path.name == "manifest.md":
            continue

        text = path.read_text(encoding="utf-8").strip()

        if len(text) < 20:
            continue

        relative = path.relative_to(PARSED_DIR)
        post_id = relative.parts[0] if relative.parts else ""
        parent = post_meta.get(post_id, {})

        # 첨부파일에도 부모 게시글의 제목/날짜/URL을 붙여야 출처 표시와 최신성 판단이 가능하다.
        documents.append({
            "text": text,
            "metadata": {
                "source_type": "attachment",
                "post_id": post_id,
                "title": parent.get("title", ""),
                "author": parent.get("author", ""),
                "date": parent.get("date", ""),
                "url": parent.get("url", ""),
                "file_name": path.stem,
                "file_path": str(path)
            }
        })

    (ROOT_DIR / "documents.json").write_text(
        json.dumps(documents, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return documents


# ============================================================
# STEP 4. RecursiveCharacterTextSplitter
# ============================================================

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "。", " ", ""]
    )

    chunks = []

    for document in documents:
        pieces = splitter.split_text(document["text"])
        metadata = document["metadata"]

        # 본문 중간 청크도 어떤 공지인지 알 수 있도록 제목을 앞에 붙여 임베딩한다.
        heading = metadata.get("title", "")
        if metadata.get("source_type") == "attachment":
            heading = f"{heading} (첨부: {metadata.get('file_name', '')})".strip()

        for index, piece in enumerate(pieces):
            piece = piece.strip()

            if not piece:
                continue

            if heading:
                piece = f"[{heading}]\n{piece}"

            chunks.append({
                "chunk_id": (
                    f"{document['metadata'].get('post_id', 'unknown')}"
                    f"_{len(chunks)}"
                ),
                "text": piece,
                "metadata": {
                    **document["metadata"],
                    "chunk_index": index
                }
            })

    output = ROOT_DIR / "chunks.json"
    output.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return chunks


# ============================================================
# STEP 5. HuggingFace Embedding + FAISS
# ============================================================

def build_faiss(chunks, log=print):
    if not chunks:
        raise RuntimeError("임베딩할 Chunk가 없습니다.")

    log(f"Embedding model: {EMBEDDING_MODEL}")

    model = SentenceTransformer(EMBEDDING_MODEL)

    texts = [f"passage: {chunk['text']}" for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    # faiss.write_index는 Windows에서 한글 경로(d:\산학과제 …)를 열지 못하므로
    # 직렬화한 바이트를 파이썬으로 저장한다.
    (INDEX_DIR / "kongju.index").write_bytes(
        faiss.serialize_index(index).tobytes()
    )

    (INDEX_DIR / "metadata.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    (INDEX_DIR / "config.json").write_text(
        json.dumps(
            {
                "embedding_model": EMBEDDING_MODEL,
                "dimension": dimension,
                "vector_count": int(index.ntotal)
            },
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    return index


# ============================================================
# 전체 파이프라인
# ============================================================

def parse_args():
    import argparse

    parser = argparse.ArgumentParser(description="공주대학교 학생소식 RAG 파이프라인")
    parser.add_argument(
        "--incremental", action="store_true",
        help="posts.json에 없는 새 게시글만 크롤링한다(최신 글 업데이트용).",
    )
    parser.add_argument(
        "--skip-crawl", action="store_true",
        help="크롤링 없이 기존 posts.json으로 문서/청크/FAISS만 다시 만든다.",
    )
    parser.add_argument(
        "--skip-parse", action="store_true",
        help="LlamaParse 단계를 건너뛴다(기존 parsed/*.md 사용).",
    )
    return parser.parse_args()


async def main():
    args = parse_args()

    print("=" * 80)
    print("공주대학교 학생소식 RAG 파이프라인")
    print("=" * 80)

    if args.skip_crawl:
        posts = load_existing_posts()
        total_count, page_count = None, 0
        print(f"[STEP 1] 크롤링 생략: 기존 게시글 {len(posts)}건 사용")
    else:
        posts, total_count, page_count = await run_crawling(
            incremental=args.incremental
        )

    if RUN_LLAMAPARSE and not args.skip_parse:
        print("\n[STEP 2] LlamaParse")
        parse_documents()

    print("\n[STEP 3] Document 통합")
    documents = build_documents(posts)
    print(f"Document 수: {len(documents)}")

    print("\n[STEP 4] Chunk 생성")
    chunks = split_documents(documents)
    print(f"Chunk 수: {len(chunks)}")

    if RUN_FAISS:
        print("\n[STEP 5] Embedding + FAISS")
        build_faiss(chunks)

    manifest = {
        "board_url": LIST_URL,
        "board_id": BOARD_ID,
        "site_total_count": total_count,
        "list_pages_crawled": page_count,
        "unique_post_links": len(posts),
        "successful_posts": sum(
            1 for post in posts if post.get("success")
        ),
        "failed_posts": sum(
            1 for post in posts if not post.get("success")
        ),
        "documents": len(documents),
        "chunks": len(chunks),
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP
    }

    (ROOT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n전체 파이프라인 완료")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())


