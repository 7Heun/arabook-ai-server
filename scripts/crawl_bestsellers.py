#!/usr/bin/env python3
"""YES24 국내도서 종합 베스트셀러 메타데이터 스냅샷 크롤링.

무엇을 만드나
-------------
`docs/data/bestsellers_snapshot.json` — 최근 베스트셀러(기본 150권)의
제목·저자·출판사·출간월·표지·ISBN13·분야 경로·소개글을 담은 스냅샷.
`scripts/export_demo_data.py`가 이 파일과 `chroma_db`(30권)를 합쳐
데모용 `docs/data/books.json`을 만든다. 스냅샷을 저장소에 커밋해 두면
다음부터는 네트워크 없이도 데모 데이터를 다시 만들 수 있다.

수집 대상과 예절
----------------
- YES24 국내도서 종합 베스트(`/Product/Category/BestSeller?categoryNumber=001`).
  페이지 안내 기준 **최근 7일 판매량·주문 수** 랭킹이며, 수집 시점의 기준 기간을
  메타데이터에 함께 남긴다.
- 요청은 **한 번에 하나씩, 순차적으로** 보내고 요청 사이에 `--delay`(기본 0.35초)만큼
  쉽니다. 목록은 `pageSize=100`으로 가져와 요청 수를 줄이고, 상세 페이지는 ISBN13·
  분야 경로·소개글 때문에 1권당 1회씩만 엽니다.
- `robots.txt` 확인 결과 `User-agent: *`에서 이 두 경로(`/Product/Category/BestSeller`,
  `/product/goods/<번호>`)는 금지되어 있지 않습니다. 그래도 서점에 부담을 주지 않도록
  기본 상한(150권)을 넘겨 크롤링하지 않습니다.
- 429/5xx는 `app.services.http.build_session`의 GET 재시도(기본 2회, 지수 백오프)를
  씁니다. 한 권이 실패해도 전체를 버리지 않고 기록 후 계속합니다.

무엇을 하지 않나
----------------
- 상세 설명은 화면 표시·오프라인 TF-IDF 특징용으로 일부만 남깁니다
  (`MAX_DESCRIPTION_CHARS`에서 자름).
- OpenAI 임베딩이나 LLM 분류는 여기서 만들지 않습니다(키 없이 오프라인 재현 가능해야 함).
  분야 경로는 크롤링 당시의 서점 분류 그대로 저장합니다.

사용:
    python scripts/crawl_bestsellers.py                       # 150권 → docs/data/bestsellers_snapshot.json
    python scripts/crawl_bestsellers.py --limit 50 --delay 0.5
    python scripts/crawl_bestsellers.py --out /tmp/snapshot.json

종료 코드: 0 성공, 1 목록을 읽지 못함 / 0권.
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import logging
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import requests  # noqa: E402
from bs4 import BeautifulSoup, Tag  # noqa: E402

from app.services.http import build_session  # noqa: E402

logger = logging.getLogger("arabook.crawl_bestsellers")

DEFAULT_OUT = REPO_ROOT / "docs" / "data" / "bestsellers_snapshot.json"
BESTSELLER_URL = "https://www.yes24.com/Product/Category/BestSeller"
DEFAULT_CATEGORY_NUMBER = "001"  # 국내도서
DEFAULT_LIMIT = 150
DEFAULT_PAGE_SIZE = 100
DEFAULT_DELAY = 0.35
DEFAULT_TIMEOUT = 20.0
#: 소개글은 화면 표시와 TF-IDF 특징에만 쓰므로 이 길이에서 자른다.
MAX_DESCRIPTION_CHARS = 1500
#: 서점에 부담을 주지 않기 위한 기본 상한. `--limit`으로 줄일 수만 있고 늘리려면 명시해야 한다.
MAX_LIMIT = 300
KST = timezone(timedelta(hours=9))
USER_AGENT = (
    "AraBookDemoCrawler/1.0 (+https://github.com/7Heun/arabook-ai-server; "
    "one-off demo dataset; sequential, low rate)"
)

#: "최저가" 같은 배지나 저자 역할 표기 끝부분을 정리할 때 쓴다.
_AUTHOR_ROLE = re.compile(r"\s*(?:저|글|그림|역|편|감수|지음)\s*$")
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class ListItem:
    """베스트셀러 목록 페이지의 책 1권(상세 페이지를 열기 전의 정보)."""

    rank: int
    goods_no: str
    url: str
    title: str
    author: str
    publisher: str
    pub_date: str
    cover_url: str


@dataclass(frozen=True)
class DetailInfo:
    """상세 페이지에서 얻는 값."""

    isbn: str
    category_paths: tuple[tuple[str, ...], ...]
    description: str
    cover_url: str


@dataclass(frozen=True)
class CrawledBook:
    """목록 + 상세를 합친 최종 레코드(스냅샷 1권)."""

    isbn: str
    rank: int
    source: str
    url: str
    title: str
    author: str
    publisher: str
    pub_date: str
    cover_url: str
    category_paths: list[list[str]]
    description: str


def _clean_text(node: Tag | None) -> str:
    if node is None:
        return ""
    return _WHITESPACE.sub(" ", node.get_text(" ", strip=True)).strip()


def _clean_description(raw: str) -> str:
    """소개글 HTML(이스케이프 포함)을 표시용 평문으로 바꾼다."""
    text = html_lib.unescape(raw)
    text = re.sub(r"(?i)<\s*(?:br|/p|/div|/li)\s*/?\s*>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = html_lib.unescape(text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    if len(text) > MAX_DESCRIPTION_CHARS:
        text = text[:MAX_DESCRIPTION_CHARS].rstrip() + "…"
    return text


def parse_bestseller_list(html: str) -> list[ListItem]:
    """목록 페이지 HTML에서 베스트셀러 항목을 뽑는다(순위 순)."""
    soup = BeautifulSoup(html, "html.parser")
    items: list[ListItem] = []
    for unit in soup.select("div.itemUnit"):
        name_link = unit.select_one("a.gd_name")
        if name_link is None:
            continue
        href = str(name_link.get("href") or "")
        match = re.search(r"/product/goods/(\d+)", href)
        if not match:
            continue  # 도서가 아닌 상품(굿즈 등)은 건너뛴다
        rank_text = _clean_text(unit.select_one("em.ico.rank"))
        rank = int(rank_text) if rank_text.isdigit() else items[-1].rank + 1 if items else 1

        image = unit.select_one("img")
        cover = ""
        if image is not None:
            candidate = str(image.get("data-original") or image.get("src") or "")
            if candidate and "Noimg" not in candidate:
                cover = candidate

        author = _AUTHOR_ROLE.sub("", _clean_text(unit.select_one("span.info_auth"))).strip()
        items.append(
            ListItem(
                rank=rank,
                goods_no=match.group(1),
                url=(f"https://www.yes24.com{href}" if href.startswith("/") else href),
                title=_clean_text(name_link),
                author=author,
                publisher=_clean_text(unit.select_one("span.info_pub a")),
                pub_date=_clean_text(unit.select_one("span.info_date")),
                cover_url=cover,
            )
        )
    return items


def parse_period(html: str) -> str:
    """목록 페이지에 적힌 집계 기준(기간·집계 방식)을 문장으로 뽑는다."""
    soup = BeautifulSoup(html, "html.parser")
    standards = _clean_text(soup.select_one("span.standardsTxt"))
    etc = _clean_text(soup.select_one("div.bSGoodsSecEtc"))
    return " / ".join(part for part in (standards, etc) if part)


def parse_book_detail(html: str) -> DetailInfo:
    """상세 페이지 HTML에서 ISBN13·분야 경로·소개글·표지를 뽑는다."""
    soup = BeautifulSoup(html, "html.parser")

    isbn = ""
    for heading in soup.select("th"):
        if _clean_text(heading).upper() != "ISBN13":
            continue
        cell = heading.find_next_sibling("td")
        digits = re.sub(
            r"[^0-9Xx]", "", _clean_text(cell if isinstance(cell, Tag) else None)
        ).upper()
        if len(digits) == 13:
            isbn = digits
        break

    paths: list[tuple[str, ...]] = []
    for breadcrumb in soup.select("ul.yesAlertLi"):
        for entry in breadcrumb.select("li"):
            path = tuple(
                _clean_text(anchor)
                for anchor in entry.select("a[href*='/product/category/display/']")
                if _clean_text(anchor)
            )
            if path:
                paths.append(path)

    description = ""
    intro = soup.select_one("#infoset_introduce textarea.txtContentText")
    if intro is not None:
        description = _clean_description(intro.get_text())

    og_image = soup.select_one('meta[property="og:image"]')
    cover = str(og_image.get("content") or "") if og_image is not None else ""

    return DetailInfo(
        isbn=isbn,
        category_paths=tuple(paths),
        description=description,
        cover_url=cover,
    )


def _fetch(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> str:
    response = session.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    # 서점 HTML은 UTF-8인데 헤더에 charset이 빠지면 requests가 ISO-8859-1로 추측하는 경우가 있다.
    if not response.encoding or response.encoding.lower() == "iso-8859-1":
        response.encoding = "utf-8"
    return response.text


def crawl_bestsellers(
    session: requests.Session,
    *,
    limit: int = DEFAULT_LIMIT,
    page_size: int = DEFAULT_PAGE_SIZE,
    delay: float = DEFAULT_DELAY,
    timeout: float = DEFAULT_TIMEOUT,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[list[CrawledBook], dict[str, Any]]:
    """목록 페이지 → 상세 페이지 순으로 **순차** 크롤링한다.

    반환: (책 목록, 스냅샷 meta). 목록을 한 번도 못 읽으면 `( [], {} )`.
    """
    if limit < 1 or limit > MAX_LIMIT:
        raise ValueError(f"limit은 1~{MAX_LIMIT} 사이여야 합니다: {limit}")
    collected_at = datetime.now(KST).isoformat(timespec="seconds")

    list_items: list[ListItem] = []
    seen_goods: set[str] = set()
    period = ""
    page = 1
    pages_fetched = 0
    while len(list_items) < limit:
        params = {
            "categoryNumber": DEFAULT_CATEGORY_NUMBER,
            "pageNumber": page,
            "pageSize": min(page_size, 100),
        }
        html = _fetch(session, BESTSELLER_URL, params=params, timeout=timeout)
        pages_fetched += 1
        if page == 1:
            period = parse_period(html)
        page_items = parse_bestseller_list(html)
        if not page_items:
            break
        added = 0
        for item in page_items:
            if item.goods_no in seen_goods:
                continue
            seen_goods.add(item.goods_no)
            list_items.append(item)
            added += 1
        if added == 0:
            break
        if len(list_items) >= limit:
            break
        page += 1
        sleep(delay)

    if not list_items:
        return [], {}

    books: list[CrawledBook] = []
    seen_isbns: set[str] = set()
    failed = 0
    for index, item in enumerate(list_items[:limit]):
        if index > 0:
            sleep(delay)
        if index and index % 25 == 0:
            logger.info("상세 페이지 수집 중: %d/%d (성공 %d)", index, limit, len(books))
        try:
            detail_html = _fetch(session, item.url, timeout=timeout)
            detail = parse_book_detail(detail_html)
        except (requests.RequestException, ValueError) as exc:
            failed += 1
            logger.warning("상세 페이지를 건너뜁니다(%s, %s): %s", item.rank, item.title, exc)
            continue
        if not detail.isbn:
            failed += 1
            logger.warning("ISBN13을 찾지 못해 건너뜁니다(%s, %s)", item.rank, item.title)
            continue
        if detail.isbn in seen_isbns:
            continue  # 같은 책이 여러 판/세트로 중복 등장하면 먼저 나온 순위를 남긴다
        seen_isbns.add(detail.isbn)
        books.append(
            CrawledBook(
                isbn=detail.isbn,
                rank=item.rank,
                source="yes24_bestseller",
                url=item.url,
                title=item.title,
                author=item.author,
                publisher=item.publisher,
                pub_date=item.pub_date,
                cover_url=detail.cover_url or item.cover_url,
                category_paths=[list(path) for path in detail.category_paths],
                description=detail.description,
            )
        )

    meta: dict[str, Any] = {
        "source": "yes24_bestseller",
        "source_name": "YES24 국내도서 종합 베스트",
        "source_url": BESTSELLER_URL,
        "category_number": DEFAULT_CATEGORY_NUMBER,
        "period": period,
        "collected_at": collected_at,
        "n_items": len(books),
        "n_requested": limit,
        "n_failed": failed,
        "pages_fetched": pages_fetched,
        "note": (
            "YES24 공개 베스트셀러 페이지에서 순차·저속으로 수집한 스냅샷입니다. "
            "신규 도서의 임베딩은 없으며(OpenAI 키 없이 생성), 분야 경로는 서점 분류 원문입니다."
        ),
    }
    return books, meta


def build_snapshot(books: Sequence[CrawledBook], meta: dict[str, Any]) -> dict[str, Any]:
    return {"meta": meta, "items": [asdict(book) for book in books]}


def write_snapshot(path: Path, books: Sequence[CrawledBook], meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_snapshot(books, meta)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="YES24 국내도서 종합 베스트셀러 메타데이터 스냅샷을 만든다(순차·저속)."
    )
    parser.add_argument(
        "--limit", type=int, default=DEFAULT_LIMIT, help=f"최대 책 수 (기본 {DEFAULT_LIMIT})"
    )
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY, help="요청 사이 대기(초)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="요청 타임아웃(초)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="스냅샷 출력 경로")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    session = build_session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "ko-KR,ko;q=0.9"})

    books, meta = crawl_bestsellers(
        session, limit=args.limit, delay=args.delay, timeout=args.timeout
    )
    if not books:
        print("베스트셀러 목록을 읽지 못했거나 0권입니다.", file=sys.stderr)
        return 1

    write_snapshot(args.out, books, meta)
    print(
        f"저장: {args.out} — {len(books)}권 (실패 {meta.get('n_failed', 0)}건, "
        f"목록 {meta.get('pages_fetched', 0)}페이지) / 기준: {meta.get('period', '')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
