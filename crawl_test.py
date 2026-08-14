import asyncio
import json
import re
from pathlib import Path

from crawl4ai import AsyncWebCrawler
from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig


# ============================================================
# 기본 설정
# ============================================================

LIST_URL = "https://www.kongju.ac.kr/KNU/16909/subview.do"

# 학생소식 게시판 번호
BOARD_ID = "2132"

# 처음에는 10개만 테스트
MAX_POSTS = 10

# 결과 저장 폴더
OUTPUT_DIR = Path("crawl_result")
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 게시글 URL 추출
# ============================================================

def extract_post_links(result):

    post_links = []
    seen_urls = set()

    print("\n===== 발견된 링크 분석 =====")

    for link in result.links.get("internal", []):

        href = link.get("href", "")
        text = link.get("text", "").strip()

        if not href:
            continue

        # ----------------------------------------------------
        # 학생소식 게시글 URL 패턴
        #
        # /bbs/KNU/2132/430521/artclView.do
        # ----------------------------------------------------

        pattern = rf"^https://www\.kongju\.ac\.kr/bbs/KNU/{BOARD_ID}/\d+/artclView\.do$"

        if not re.match(pattern, href):
            continue

        # 중복 제거
        if href in seen_urls:
            continue

        seen_urls.add(href)

        post_links.append({
            "title": text,
            "url": href
        })

        print(f"[게시글] {text}")
        print(f"        {href}")

    return post_links


# ============================================================
# 게시글 상세 페이지 크롤링
# ============================================================

async def crawl_post(crawler, post, index):

    url = post["url"]

    print("\n" + "=" * 70)
    print(f"[{index}] 게시글 크롤링")
    print("=" * 70)

    print("제목:", post["title"])
    print("URL:", url)

    config = CrawlerRunConfig(
        word_count_threshold=1
    )

    result = await crawler.arun(
        url=url,
        config=config
    )

    if not result.success:

        print("❌ 크롤링 실패")
        print("ERROR:", result.error_message)

        return {
            "post_number": index,
            "title": post["title"],
            "url": url,
            "success": False,
            "error": result.error_message,
            "markdown": ""
        }

    markdown = result.markdown or ""

    print("✅ 크롤링 성공")
    print("Markdown 길이:", len(markdown))

    return {
        "post_number": index,
        "title": post["title"],
        "url": url,
        "success": True,
        "markdown": markdown
    }


# ============================================================
# 메인
# ============================================================

async def main():

    print("=" * 70)
    print("공주대학교 학생소식 크롤러")
    print("=" * 70)

    # --------------------------------------------------------
    # 브라우저 설정
    # --------------------------------------------------------

    browser_config = BrowserConfig(
        headless=True
    )

    list_config = CrawlerRunConfig(
        word_count_threshold=1
    )

    # --------------------------------------------------------
    # Crawl4AI 시작
    # --------------------------------------------------------

    async with AsyncWebCrawler(
        config=browser_config
    ) as crawler:

        # ====================================================
        # 1. 목록 페이지 크롤링
        # ====================================================

        print("\n[1단계]")
        print("학생소식 목록 페이지 크롤링")

        list_result = await crawler.arun(
            url=LIST_URL,
            config=list_config
        )

        if not list_result.success:

            print("❌ 목록 페이지 크롤링 실패")
            print(list_result.error_message)

            return

        print("✅ 목록 페이지 크롤링 성공")

        # ====================================================
        # 2. 게시글 링크 추출
        # ====================================================

        print("\n[2단계]")
        print("게시글 링크 추출")

        post_links = extract_post_links(
            list_result
        )

        print("\n" + "=" * 70)
        print(f"게시글 링크 발견: {len(post_links)}개")
        print("=" * 70)

        if not post_links:

            print("❌ 게시글을 찾지 못했습니다.")
            return

        # 처음에는 10개만
        post_links = post_links[:MAX_POSTS]

        print(f"실제 크롤링 대상: {len(post_links)}개")

        # ====================================================
        # 3. 게시글 하나씩 크롤링
        # ====================================================

        print("\n[3단계]")
        print("게시글 상세 페이지 크롤링")

        posts = []

        for index, post in enumerate(
            post_links,
            start=1
        ):

            data = await crawl_post(
                crawler,
                post,
                index
            )

            posts.append(data)

        # ====================================================
        # 4. JSON 저장
        # ====================================================

        json_file = (
            OUTPUT_DIR /
            "kongju_posts.json"
        )

        with open(
            json_file,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                posts,
                f,
                ensure_ascii=False,
                indent=4
            )

        print("\n✅ JSON 저장 완료")
        print(json_file.absolute())

        # ====================================================
        # 5. TXT 저장
        # ====================================================

        txt_file = (
            OUTPUT_DIR /
            "kongju_posts.txt"
        )

        with open(
            txt_file,
            "w",
            encoding="utf-8"
        ) as f:

            for post in posts:

                f.write("\n")
                f.write("#" * 100)
                f.write("\n")

                f.write(
                    f"게시글 {post['post_number']}\n"
                )

                f.write("#" * 100)
                f.write("\n\n")

                f.write("【제목】\n")
                f.write(
                    post["title"]
                )
                f.write("\n\n")

                f.write("【URL】\n")
                f.write(
                    post["url"]
                )
                f.write("\n\n")

                f.write("【크롤링 성공 여부】\n")
                f.write(
                    str(post["success"])
                )
                f.write("\n\n")

                f.write("【MARKDOWN】\n")
                f.write("-" * 100)
                f.write("\n\n")

                if post["success"]:

                    f.write(
                        post["markdown"].strip()
                    )

                else:

                    f.write(
                        post["error"]
                    )

                f.write("\n\n")

        print("✅ TXT 저장 완료")
        print(txt_file.absolute())

    print("\n")
    print("=" * 70)
    print("크롤링 종료")
    print("=" * 70)


# ============================================================
# 실행
# ============================================================

if __name__ == "__main__":
    asyncio.run(main())