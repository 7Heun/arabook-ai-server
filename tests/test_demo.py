"""데모 경로(`GET /demo`, `GET /demo/data/books.json`) 테스트.

GitHub Pages가 서빙하는 `docs/` 파일과 실제로 커밋된 `docs/data/books.json`의
구성(30권 임베딩 + 크롤링 베스트셀러, 재정렬 상수)을 함께 확인한다.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
BOOKS_JSON = DOCS_DIR / "data" / "books.json"


class TestDemoRoutes:
    def test_demo_page_is_served(self, client):
        response = client.get("/demo")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert "AraBook" in response.text
        assert "books.json" in response.text

    def test_demo_data_is_served(self, client):
        response = client.get("/demo/data/books.json")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/json")
        payload = response.json()
        meta = payload["meta"]
        assert meta["chromaCount"] == 30
        assert meta["bestsellerCount"] >= 100
        assert meta["total"] == meta["chromaCount"] + meta["bestsellerCount"]
        assert len(payload["books"]) == meta["total"]
        assert meta["rerank"] == {
            "categoryWeight": 0.15,
            "mmrLambda": 0.85,
            "poolSize": 20,
            "excludeRecentDays": 30,
        }

    def test_missing_demo_files_return_404(self, client, monkeypatch, tmp_path):
        from app.routers import demo

        monkeypatch.setattr(demo, "DEMO_DIR", tmp_path)
        for path in ("/demo", "/demo/data/books.json"):
            response = client.get(path)
            assert response.status_code == 404
            assert response.json() == {"detail": "데모 파일을 찾을 수 없습니다."}


class TestCommittedDemoData:
    """커밋된 docs/data/books.json이 내보내기 스키마와 실데이터 구성을 지키는지."""

    def test_schema_and_sources(self):
        payload = json.loads(BOOKS_JSON.read_text(encoding="utf-8"))
        meta = payload["meta"]
        books = payload["books"]

        assert [book["id"] for book in books] == list(range(len(books)))
        assert len(books) == meta["total"] == meta["chromaCount"] + meta["bestsellerCount"]

        chroma = [book for book in books if book["source"] == "chroma_db"]
        crawled = [book for book in books if book["source"] == "yes24_bestseller"]
        assert len(chroma) == meta["chromaCount"] == 30
        assert len(crawled) == meta["bestsellerCount"] >= 100

        # chroma_db 30권만 1536차원 임베딩을 가진다. 크롤링 도서에 가짜 임베딩이 없어야 한다.
        assert all(book["hasEmbedding"] for book in chroma)
        assert all(len(book["embedding"]) == 1536 for book in chroma)
        assert all(not book["hasEmbedding"] and "embedding" not in book for book in crawled)

        # 모든 책이 서브카테고리와 TF-IDF 벡터를 가진다.
        assert all(book["subCategories"] for book in books)
        assert all(book["tfidf"] for book in books)
        assert len(payload["vocabulary"]) == meta["tfidf"]["nTerms"] > 0

        # 베스트셀러는 ISBN13·출처·순위를 갖고, chroma_db와 ISBN이 겹치지 않는다.
        assert all(len(book["isbn"]) == 13 and book["isbn"].isdigit() for book in crawled)
        assert all(isinstance(book["bestsellerRank"], int) for book in crawled)
        chroma_isbns = {book["isbn"] for book in chroma}
        assert not (chroma_isbns & {book["isbn"] for book in crawled})
        assert len({book["isbn"] for book in books}) == len(books)

    def test_embedding_diagnostics_match_catalog_report(self):
        payload = json.loads(BOOKS_JSON.read_text(encoding="utf-8"))
        diag = payload["meta"]["diagnostics"]["chroma"]
        assert diag["nItems"] == 30
        assert diag["dimension"] == 1536
        # eval/catalog_diagnostics.md의 실측값(0.839 / 0.865 / 0.931)과 같은 진단이다.
        assert round(diag["nearestSimilarity"]["min"], 3) == 0.839
        assert round(diag["nearestSimilarity"]["median"], 3) == 0.865
        assert round(diag["nearestSimilarity"]["max"], 3) == 0.931
