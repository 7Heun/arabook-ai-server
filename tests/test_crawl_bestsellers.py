"""베스트셀러 크롤링 스크립트(`scripts/crawl_bestsellers.py`) 테스트.

실제 YES24에 접속하지 않고, 고정 HTML 조각과 가짜 세션으로 파싱·순차 수집·예절
(요청 사이 대기)·중복/실패 처리를 확인한다.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import requests

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "crawl_bestsellers.py"
_spec = importlib.util.spec_from_file_location("crawl_bestsellers", _SCRIPT)
assert _spec and _spec.loader
crawl_bestsellers = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = crawl_bestsellers
_spec.loader.exec_module(crawl_bestsellers)

LIST_HTML = """
<html><body>
<div class="bSGoodsSecEtc">최근 7일간 판매량 기준</div>
<span class="standardsTxt">2026.12.18 ~ 2026.12.24 기준</span>
<div class="itemUnit">
  <em class="ico rank">1</em>
  <img data-original="https://image.yes24.com/goods/111/L" src="https://image.yes24.com/momo/Noimg_L.jpg">
  <div class="item_info">
    <div class="info_row info_name"><a class="gd_name" href="/product/goods/111">첫 번째 책</a></div>
    <div class="info_row info_pubGrp">
      <span class="info_auth"><a>홍길동</a> 저</span>
      <span class="info_pub"><a>가나출판</a></span>
      <span class="info_date">2026년 12월</span>
    </div>
  </div>
</div>
<div class="itemUnit">
  <em class="ico rank">2</em>
  <img src="https://image.yes24.com/momo/Noimg_L.jpg">
  <div class="item_info">
    <div class="info_row info_name"><a class="gd_name" href="/product/goods/222">두 번째 책</a></div>
    <div class="info_row info_pubGrp">
      <span class="info_auth">김작가 글</span>
      <span class="info_pub"><a>다라출판</a></span>
      <span class="info_date">2026년 11월</span>
    </div>
  </div>
</div>
<div class="itemUnit">
  <div class="item_info"><a class="gd_name" href="/event/123">상품이 아닌 링크</a></div>
</div>
</body></html>
"""


def _detail_html(isbn: str, title: str = "첫 번째 책") -> str:
    return f"""
<html><head><meta property="og:image" content="https://image.yes24.com/goods/111/xl"></head>
<body>
<h1>{title}</h1>
<table><tr><th class="txt">ISBN13</th><td class="txt lastCol">{isbn}</td></tr></table>
<ul class="yesAlertLi">
  <li>
    <a href="https://www.yes24.com/Main/Book.aspx?CategoryNumber=001">국내도서</a><em>&gt;</em>
    <a href="/product/category/display/001001019">인문</a><em>&gt;</em>
    <a href="/product/category/display/001001019001">인문/교양</a>
  </li>
  <li>
    <a href="https://www.yes24.com/Main/Book.aspx?CategoryNumber=001">국내도서</a><em>&gt;</em>
    <a href="/product/category/display/001001002">자연과학</a>
  </li>
</ul>
<div id="infoset_introduce">
  <textarea class="txtContentText">&lt;b&gt;첫 문장&lt;/b&gt;&lt;br/&gt;둘째 줄 &lt;i&gt;강조&lt;/i&gt;</textarea>
</div>
</body></html>
"""


class FakeResponse:
    def __init__(self, text: str, status_code: int = 200):
        self.text = text
        self.status_code = status_code
        self.encoding = "utf-8"

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} 오류")


class FakeSession:
    """URL·파라미터 기준으로 정해진 응답을 돌려주는 가짜 세션."""

    def __init__(self, routes):
        self.routes = routes
        self.calls: list[tuple[str, dict | None]] = []
        self.headers: dict[str, str] = {}

    def get(self, url: str, params=None, timeout=None) -> FakeResponse:
        self.calls.append((url, dict(params) if params else None))
        for predicate, response in self.routes:
            if predicate(url, params or {}):
                return response
        return FakeResponse("", 404)


class TestParsing:
    def test_parse_bestseller_list(self):
        items = crawl_bestsellers.parse_bestseller_list(LIST_HTML)
        assert [item.rank for item in items] == [1, 2]
        assert [item.goods_no for item in items] == ["111", "222"]
        first, second = items
        assert first.title == "첫 번째 책"
        assert first.author == "홍길동"  # "저" 표기 제거
        assert first.publisher == "가나출판"
        assert first.pub_date == "2026년 12월"
        assert first.url == "https://www.yes24.com/product/goods/111"
        assert first.cover_url == "https://image.yes24.com/goods/111/L"
        assert second.author == "김작가"
        assert second.cover_url == ""  # Noimg 이미지는 표지로 쓰지 않는다

    def test_parse_period(self):
        period = crawl_bestsellers.parse_period(LIST_HTML)
        assert "2026.12.18 ~ 2026.12.24 기준" in period
        assert "최근 7일간 판매량 기준" in period

    def test_parse_book_detail(self):
        detail = crawl_bestsellers.parse_book_detail(_detail_html("9791176833387"))
        assert detail.isbn == "9791176833387"
        assert detail.category_paths == (
            ("인문", "인문/교양"),
            ("자연과학",),
        )
        assert detail.description == "첫 문장\n둘째 줄 강조"
        assert detail.cover_url == "https://image.yes24.com/goods/111/xl"

    def test_parse_book_detail_without_isbn_returns_empty(self):
        detail = crawl_bestsellers.parse_book_detail("<html><body>없음</body></html>")
        assert detail.isbn == ""
        assert detail.category_paths == ()
        assert detail.description == ""

    def test_clean_description_truncates_and_collapses(self):
        raw = "가" * (crawl_bestsellers.MAX_DESCRIPTION_CHARS + 20)
        cleaned = crawl_bestsellers._clean_description(raw)
        assert len(cleaned) <= crawl_bestsellers.MAX_DESCRIPTION_CHARS + 1
        assert cleaned.endswith("…")
        assert crawl_bestsellers._clean_description("줄1<br/><br/>줄2  공백") == "줄1\n\n줄2 공백"


class TestCrawl:
    def _routes(self):
        return [
            (
                lambda url, params: url == crawl_bestsellers.BESTSELLER_URL
                and params.get("pageNumber") == 1,
                FakeResponse(LIST_HTML),
            ),
            (
                lambda url, params: url == crawl_bestsellers.BESTSELLER_URL
                and params.get("pageNumber") == 2,
                FakeResponse("<html></html>"),
            ),
            (
                lambda url, params: url.endswith("/product/goods/111"),
                FakeResponse(_detail_html("9791176833387", "첫 번째 책")),
            ),
            (
                lambda url, params: url.endswith("/product/goods/222"),
                FakeResponse(_detail_html("9791176833394", "두 번째 책")),
            ),
        ]

    def test_crawl_is_sequential_and_sleeps_between_requests(self):
        session = FakeSession(self._routes())
        sleeps: list[float] = []
        books, meta = crawl_bestsellers.crawl_bestsellers(
            session, limit=5, delay=0.25, sleep=sleeps.append
        )
        assert [book.isbn for book in books] == ["9791176833387", "9791176833394"]
        assert [book.rank for book in books] == [1, 2]
        assert books[0].source == "yes24_bestseller"
        assert books[0].category_paths == [["인문", "인문/교양"], ["자연과학"]]
        assert meta["n_items"] == 2
        assert meta["n_failed"] == 0
        assert "최근 7일간" in meta["period"]
        assert meta["pages_fetched"] == 2
        # 목록 1→2페이지 사이 1번, 상세 1→2번째 사이 1번 = 2번 대기
        assert sleeps == [0.25, 0.25]
        # 목록 2회 + 상세 2회, 순서는 목록 → 상세
        assert len(session.calls) == 4
        assert session.calls[0][1]["pageSize"] == 100
        assert session.calls[2][0].endswith("/product/goods/111")

    def test_duplicate_isbn_is_kept_once(self):
        routes = self._routes()
        routes[3] = (
            lambda url, params: url.endswith("/product/goods/222"),
            FakeResponse(_detail_html("9791176833387", "같은 책")),
        )
        books, meta = crawl_bestsellers.crawl_bestsellers(
            FakeSession(routes), limit=5, sleep=lambda _: None
        )
        assert len(books) == 1
        assert books[0].rank == 1
        assert meta["n_items"] == 1

    def test_detail_failure_is_counted_and_skipped(self):
        routes = self._routes()
        routes[2] = (
            lambda url, params: url.endswith("/product/goods/111"),
            FakeResponse("", 500),
        )
        books, meta = crawl_bestsellers.crawl_bestsellers(
            FakeSession(routes), limit=5, sleep=lambda _: None
        )
        assert [book.isbn for book in books] == ["9791176833394"]
        assert meta["n_failed"] == 1

    def test_missing_isbn_detail_is_skipped(self):
        routes = self._routes()
        routes[2] = (
            lambda url, params: url.endswith("/product/goods/111"),
            FakeResponse("<html><body>ISBN 없음</body></html>"),
        )
        books, meta = crawl_bestsellers.crawl_bestsellers(
            FakeSession(routes), limit=5, sleep=lambda _: None
        )
        assert [book.isbn for book in books] == ["9791176833394"]
        assert meta["n_failed"] == 1

    def test_empty_list_returns_empty(self):
        session = FakeSession([(lambda url, params: True, FakeResponse("<html></html>"))])
        books, meta = crawl_bestsellers.crawl_bestsellers(session, limit=5, sleep=lambda _: None)
        assert books == []
        assert meta == {}

    @pytest.mark.parametrize("limit", [0, crawl_bestsellers.MAX_LIMIT + 1])
    def test_limit_bounds(self, limit):
        with pytest.raises(ValueError):
            crawl_bestsellers.crawl_bestsellers(FakeSession([]), limit=limit, sleep=lambda _: None)

    def test_limit_caps_list_and_stops_paging(self):
        many = LIST_HTML.replace("첫 번째 책", "책").replace("두 번째 책", "책")
        session = FakeSession(
            [
                (
                    lambda url, params: url == crawl_bestsellers.BESTSELLER_URL,
                    FakeResponse(many),
                ),
                (
                    lambda url, params: "/product/goods/111" in url,
                    FakeResponse(_detail_html("9791176833387")),
                ),
                (
                    lambda url, params: "/product/goods/222" in url,
                    FakeResponse(_detail_html("9791176833394")),
                ),
            ]
        )
        books, meta = crawl_bestsellers.crawl_bestsellers(session, limit=1, sleep=lambda _: None)
        assert len(books) == 1
        assert meta["pages_fetched"] == 1
        assert [c[0] for c in session.calls].count(crawl_bestsellers.BESTSELLER_URL) == 1


class TestSnapshot:
    def test_build_and_write_snapshot(self, tmp_path):
        books, meta = crawl_bestsellers.crawl_bestsellers(
            FakeSession(TestCrawl()._routes()), limit=5, sleep=lambda _: None
        )
        out = tmp_path / "data" / "snapshot.json"
        crawl_bestsellers.write_snapshot(out, books, meta)
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["meta"]["n_items"] == 2
        assert payload["items"][0]["isbn"] == "9791176833387"
        assert payload["items"][0]["category_paths"][0] == ["인문", "인문/교양"]

    def test_main_returns_1_when_nothing_crawled(self, monkeypatch, tmp_path):
        monkeypatch.setattr(crawl_bestsellers, "build_session", lambda: FakeSession([]))
        monkeypatch.setattr(
            crawl_bestsellers, "crawl_bestsellers", lambda *args, **kwargs: ([], {})
        )
        code = crawl_bestsellers.main(
            ["--limit", "1", "--delay", "0", "--out", str(tmp_path / "out.json")]
        )
        assert code == 1

    def test_main_writes_snapshot(self, monkeypatch, tmp_path):
        books, meta = crawl_bestsellers.crawl_bestsellers(
            FakeSession(TestCrawl()._routes()), limit=5, sleep=lambda _: None
        )
        monkeypatch.setattr(crawl_bestsellers, "build_session", lambda: FakeSession([]))
        monkeypatch.setattr(
            crawl_bestsellers, "crawl_bestsellers", lambda *args, **kwargs: (books, meta)
        )
        out = tmp_path / "snapshot.json"
        code = crawl_bestsellers.main(["--limit", "5", "--delay", "0", "--out", str(out)])
        assert code == 0
        assert json.loads(out.read_text(encoding="utf-8"))["items"][0]["rank"] == 1
