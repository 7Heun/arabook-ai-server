#!/usr/bin/env python3
"""데모용 도서 데이터(`docs/data/books.json`) 내보내기.

무엇을 만드나
-------------
`docs/data/books.json` — 브라우저 데모(`docs/index.html`, FastAPI `GET /demo`)가
그대로 불러와 정렬·재정렬을 계산하는 자기완결 데이터 파일.

데이터 구성(두 출처, 섞지 않고 각각 표시)
----------------------------------------
1. **chroma_db 30권** — 저장소에 커밋된 `chroma_db/books` 컬렉션의 실제 도서 30권.
   OpenAI `text-embedding-ada-002` 1536차원 임베딩(실측)과 LLM 분류 카테고리·해시태그·
   소개글을 그대로 담는다. 임베딩은 `eval.catalog.load_catalog_from_chroma`로
   **임시 복사본을 읽어** 원본 `chroma_db`를 건드리지 않는다.
2. **YES24 베스트셀러 스냅샷**(`docs/data/bestsellers_snapshot.json`, 기본 148권) —
   `scripts/crawl_bestsellers.py`가 수집한 최근 베스트셀러. **OpenAI 임베딩은 없다.**
   - 카테고리는 서점 분야 경로 + 키워드 규칙으로 매핑한다(LLM 분류 아님).
   - 유사도는 제목+소개글+카테고리+해시태그의 문자 2·3-gram + 단어 TF-IDF 코사인으로 계산한다.
   chroma_db의 30권도 같은 TF-IDF 특징을 함께 담아, "확장 카탈로그" 모드에서는
   178권 전체를 같은 척도(TF-IDF)로 비교한다. 반대로 "chroma_db 30권" 모드에서는
   저장된 1536차원 임베딩 코사인만 쓴다.

두 유사도는 척도가 다르다(임베딩 코사인은 0.84~0.93에 몰리고, TF-IDF 코사인은 더 넓게 퍼짐).
그래서 한 화면에서 섞지 않고 모드로 나눠 보여 준다. 어떤 모드든 재정렬 규칙은
`app/services/reranking.py`와 같은 식이다.

    관련도 = 코사인 유사도 + 0.15 × 선호 서브카테고리 일치율
    MMR   = 0.85 × 관련도 − 0.15 × max(이미 뽑힌 책과의 서브카테고리 Jaccard)

사용:
    python scripts/export_demo_data.py
    python scripts/export_demo_data.py --out /tmp/books.json --bestsellers /tmp/snapshot.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.services.recommendation import DEFAULT_EXCLUDE_RECENT_DAYS  # noqa: E402
from app.services.reranking import (  # noqa: E402
    DEFAULT_CATEGORY_WEIGHT,
    DEFAULT_MMR_LAMBDA,
    DEFAULT_POOL_SIZE,
)
from eval.catalog import CatalogItem, load_catalog_from_chroma  # noqa: E402

DEFAULT_CHROMA = REPO_ROOT / "chroma_db"
DEFAULT_BESTSELLERS = REPO_ROOT / "docs" / "data" / "bestsellers_snapshot.json"
DEFAULT_OUT = REPO_ROOT / "docs" / "data" / "books.json"

KST = timezone(timedelta(hours=9))
#: TF-IDF 어휘 조건: 두 권 이상에 나오는 용어만 남기고, 문서빈도 상위 N개로 자른다.
TFIDF_MIN_DF = 2
TFIDF_MAX_TERMS = 2500
#: 설명 전체를 쓰면 어휘가 커지므로 TF-IDF에는 앞부분만 쓰지 않고 전부 쓴다(이미 1500자 제한).
MAX_TFIDF_DESCRIPTION_CHARS = 1500
#: 크롤링 도서의 서브카테고리 태그 상한.
MAX_SUB_CATEGORIES = 4

#: YES24 분야 경로 중 실제 분야가 아닌 추천·수상 코너. 대분류를 정할 때 건너뛴다.
PSEUDO_CATEGORY_ROOTS = frozenset(
    {
        "미디어 추천",
        "YES24 올해의 책",
        "해외문학상 수상작",
        "국내문학상 수상작",
        "유아/어린이 추천도서",
        "행복한아침독서/책둥이 추천",
        "한국과학창의재단 우수과학도서",
        "세종도서",
        "청소년 추천도서",
        "독서교실 추천도서",
    }
)

#: YES24 상위 분야 → AraBook 대분류 이름. 30권의 LLM 분류 라벨과 같은 낱말을 쓴다.
MAIN_CATEGORY_RULES: tuple[tuple[str, str], ...] = (
    ("소설/시/희곡", "소설"),
    ("장르소설", "소설"),
    ("에세이", "시/에세이"),
    ("시/에세이", "시/에세이"),
    ("인문", "인문"),
    ("자연과학", "과학"),
    ("과학", "과학"),
    ("경제 경영", "경제"),
    ("경제경영", "경제"),
    ("자기계발", "자기계발"),
    ("역사", "역사"),
    ("사회 정치", "사회"),
    ("사회과학", "사회"),
    ("청소년", "청소년"),
    ("어린이", "어린이"),
    ("유아", "어린이"),
    ("만화/라이트노벨", "만화"),
    ("IT 모바일", "컴퓨터"),
    ("컴퓨터/IT", "컴퓨터"),
    ("국어 외국어 사전", "외국어"),
    ("외국어", "외국어"),
    ("수험서 자격증", "수험/학습"),
    ("수험서/자격증", "수험/학습"),
    ("초등참고서", "수험/학습"),
    ("중/고등참고서", "수험/학습"),
    ("예술", "예술"),
    ("가정 살림", "생활"),
    ("가정/요리/뷰티", "생활"),
    ("건강 취미", "건강"),
    ("건강/취미/레저", "건강"),
    ("종교", "종교"),
    ("여행", "여행"),
)

#: 서점 분야만으로는 드러나지 않는 주제를 제목·소개글에서 찾아 30권 라벨 어휘로 붙인다.
#: LLM 분류가 아니라 고정 규칙이며, 문서화된 한계로 README·데모에 밝힌다.
KEYWORD_TAG_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("사랑", re.compile(r"사랑|연애|로맨스|첫사랑|이별|결혼|설렘")),
    ("추리/스릴러", re.compile(r"추리|스릴러|미스터리|살인|범인|수사|탐정|사건의 진실")),
    ("역사", re.compile(r"역사|근현대|조선|고려|일제|한국전쟁|근대사|민주화")),
    ("세계사", re.compile(r"세계사|문명사|로마|중세|유럽사")),
    ("청소년", re.compile(r"청소년|중학생|고등학생|입시|진로")),
    ("물리학/공학", re.compile(r"물리|양자|상대성|전자기|공학|로봇|반도체")),
    ("생명과학", re.compile(r"생명|유전|세포|진화|생물|면역|바이러스|백신")),
    ("천문학/지구과학", re.compile(r"천문|은하|태양계|지구온난화|기후위기|지질|우주")),
    ("인체/뇌", re.compile(r"뇌과학|뇌가|신체|인체|호르몬|뉴런")),
    ("건강", re.compile(r"건강|질병|다이어트|수면|영양")),
    ("과학 매거진", re.compile(r"과학잡학|과학사|과학 이야기|과학이야기|과학 교양")),
    ("과학", re.compile(r"과학")),
    ("인문학", re.compile(r"인문학|철학|사상|고전")),
    ("인문", re.compile(r"인문")),
    ("문화", re.compile(r"문화|풍속|생활사")),
    ("여행", re.compile(r"여행|답사|기행")),
    ("신화", re.compile(r"신화|그리스로마")),
    ("인간/인류", re.compile(r"인류|인간의")),
    ("사회문제", re.compile(r"사회문제|불평등|빈곤|복지|정책|사회 이슈")),
    ("사고법", re.compile(r"사고법|생각법|집중력|창의력|지능")),
    ("습관", re.compile(r"습관|루틴|미라클 모닝")),
    ("시간관리", re.compile(r"시간관리|생산성|스케줄")),
    ("독서", re.compile(r"독서|책읽기|책 읽기")),
    ("리더십", re.compile(r"리더십|조직 관리|팀장")),
    ("직장인", re.compile(r"직장인|커리어|이직|회사생활")),
    ("기획", re.compile(r"기획|전략")),
    ("자존감/가치관", re.compile(r"자존감|가치관|자기이해|자신감")),
    ("일상", re.compile(r"일상|에세이")),
    ("위로", re.compile(r"위로|힐링|치유|위안")),
    ("시", re.compile(r"시집|서정시|현대시")),
    ("말하기/협상/프레젠테이션", re.compile(r"말하기|협상|프레젠테이션|화술|스피치")),
)

#: TF-IDF 토큰: 한글·영숫자 덩어리.
_WORD_RE = re.compile(r"[0-9a-z가-힣]+")


def _dedupe(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        key = item.strip()
        if key and key not in seen:
            seen.add(key)
            result.append(key)
    return result


def main_category_for_path(path: Sequence[str]) -> str:
    """서점 분야 경로 하나에서 대분류 이름을 고른다."""
    if not path:
        return "기타"
    root = path[0]
    if root == "소설/시/희곡" and len(path) > 1 and ("시" in path[1] or "희곡" in path[1]):
        return "시/에세이"
    for prefix, mapped in MAIN_CATEGORY_RULES:
        if root == prefix or root.startswith(prefix):
            return mapped
    return "기타"


def map_store_categories(
    category_paths: Sequence[Sequence[str]],
    title: str,
    description: str,
) -> tuple[str, list[str]]:
    """YES24 분야 경로 + 키워드 규칙 → (대분류, 서브카테고리 목록).

    - 대분류: 실제 분야 경로(추천·수상 코너 제외)의 첫 번째 경로에서 고른다.
    - 서브카테고리: 그 경로의 잎·중간 분야를 먼저 넣고, 제목·소개글에서 걸린
      키워드 태그(30권 라벨 어휘)를 뒤에 붙인다. 최대 `MAX_SUB_CATEGORIES`개.
    """
    real_paths = [list(p) for p in category_paths if p and p[0] not in PSEUDO_CATEGORY_ROOTS]
    fallback_paths = [list(p) for p in category_paths if p]
    chosen = real_paths or fallback_paths
    main_category = main_category_for_path(chosen[0]) if chosen else "기타"

    store_tags: list[str] = []
    for path in chosen[:2]:
        if len(path) >= 2:
            store_tags.append(path[-1])
            if len(path) >= 3:
                store_tags.append(path[-2])

    haystack = f"{title}\n{description[:600]}"
    keyword_tags = [tag for tag, pattern in KEYWORD_TAG_RULES if pattern.search(haystack)]
    sub_categories = _dedupe(store_tags + keyword_tags)[:MAX_SUB_CATEGORIES]
    return main_category, sub_categories


# ------------------------------------------------------------------ TF-IDF


def tokenize(text: str) -> list[str]:
    """문자 2·3-gram + 단어 토큰. 소문자로 맞추고 1글자 낱말은 버린다."""
    tokens: list[str] = []
    for word in _WORD_RE.findall(text.lower()):
        if len(word) < 2:
            continue
        tokens.append(f"w:{word}")
        for n in (2, 3):
            for start in range(len(word) - n + 1):
                tokens.append(f"c{n}:{word[start : start + n]}")
    return tokens


def _tfidf_text(book: Mapping[str, Any]) -> str:
    """임베딩 대상 텍스트(`BookVectorStore._embed_text`)와 같은 재료를 쓴다.

    제목은 두 번 넣어 제목 일치에 조금 더 무게를 준다(고정 규칙).
    """
    title = str(book.get("title") or "")
    parts = [
        title,
        title,
        str(book.get("mainCategory") or ""),
        ", ".join(book.get("subCategories") or []),
        ", ".join(book.get("hashtags") or []),
        str(book.get("description") or "")[:MAX_TFIDF_DESCRIPTION_CHARS],
    ]
    return "\n".join(part for part in parts if part)


def build_tfidf(
    books: Sequence[Mapping[str, Any]],
    *,
    min_df: int = TFIDF_MIN_DF,
    max_terms: int = TFIDF_MAX_TERMS,
) -> tuple[list[str], list[list[list[float]]]]:
    """모든 책의 TF-IDF 벡터(희소, L2 정규화)를 만든다.

    반환: (어휘 목록, 책별 `[[term_idx, weight], ...]` — term_idx 오름차순).
    결정적이다: 어휘는 (-문서빈도, 용어) 순으로 정렬해 상위 `max_terms`개만 남긴다.
    """
    n_docs = len(books)
    if n_docs == 0:
        return [], []

    doc_tokens: list[list[str]] = [tokenize(_tfidf_text(book)) for book in books]
    document_frequency: Counter[str] = Counter()
    for tokens in doc_tokens:
        document_frequency.update(set(tokens))

    eligible = [term for term, df in document_frequency.items() if df >= min_df]
    eligible.sort(key=lambda term: (-document_frequency[term], term))
    vocabulary = eligible[:max_terms]
    term_index = {term: index for index, term in enumerate(vocabulary)}

    vectors: list[list[list[float]]] = []
    for tokens in doc_tokens:
        term_frequency: Counter[int] = Counter()
        for token in tokens:
            index = term_index.get(token)
            if index is not None:
                term_frequency[index] += 1
        pairs: list[list[float]] = []
        norm_squared = 0.0
        weighted: list[tuple[int, float]] = []
        for index, count in term_frequency.items():
            df = document_frequency[vocabulary[index]]
            weight = (1.0 + math.log(count)) * (math.log((1.0 + n_docs) / (1.0 + df)) + 1.0)
            weighted.append((index, weight))
            norm_squared += weight * weight
        norm = math.sqrt(norm_squared) if norm_squared > 0 else 1.0
        for index, weight in sorted(weighted):
            pairs.append([float(index), round(weight / norm, 5)])
        vectors.append(pairs)
    return vocabulary, vectors


# ------------------------------------------------------------------ 임베딩 진단


def chroma_embedding_diagnostics(
    embedded_books: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """30권 임베딩 공간 진단(읽기 전용).

    `scripts/catalog_diagnostics.py`와 같은 정의의 핵심 값만 담는다:
    최근접 이웃과 서브카테고리를 공유하는 비율, 우연 기대값과 lift,
    최근접 이웃 유사도의 최소·중앙·최대, 최근접 이웃으로 가장 많이 뽑힌 책(hub).
    """
    import numpy as np

    if not embedded_books:
        return {}
    matrix = np.asarray([book["embedding"] for book in embedded_books], dtype="float64")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    unit = matrix / np.maximum(norms, 1e-12)
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -np.inf)

    n = len(embedded_books)
    cat_sets = [set(book.get("subCategories") or []) for book in embedded_books]

    def shares(left: int, right: int) -> bool:
        return bool(cat_sets[left] & cat_sets[right])

    order = np.argsort(-similarity, axis=1, kind="stable")
    hit_at_1 = sum(1 for i in range(n) if shares(i, int(order[i, 0])))
    hit_at_k = sum(1 for i in range(n) if any(shares(i, int(j)) for j in order[i, :top_k]))

    expected: list[float] = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        if others:
            expected.append(sum(1 for j in others if shares(i, j)) / len(others))
    expected_mean = float(np.mean(expected)) if expected else 0.0

    nearest_index = order[:, 0]
    hub_counts = np.bincount(nearest_index, minlength=n)
    nearest_sims = [float(similarity[i, int(nearest_index[i])]) for i in range(n)]

    hub = [
        {
            "isbn": str(embedded_books[int(i)].get("isbn") or ""),
            "title": str(embedded_books[int(i)].get("title") or ""),
            "count": int(hub_counts[int(i)]),
        }
        for i in np.argsort(-hub_counts)[:5]
        if hub_counts[int(i)] > 0
    ]
    return {
        "nItems": n,
        "dimension": int(matrix.shape[1]),
        "topK": top_k,
        "shareAt1": round(hit_at_1 / n, 4),
        "shareAtK": round(hit_at_k / n, 4),
        "expectedAt1": round(expected_mean, 4),
        "liftAt1": round((hit_at_1 / n) / expected_mean, 3) if expected_mean else None,
        "nearestSimilarity": {
            "min": round(float(np.min(nearest_sims)), 4),
            "median": round(float(np.median(nearest_sims)), 4),
            "max": round(float(np.max(nearest_sims)), 4),
        },
        "hub": hub,
    }


# ------------------------------------------------------------------ 조립


def chroma_books_from_catalog(items: Sequence[CatalogItem]) -> list[dict[str, Any]]:
    """chroma_db의 30권을 데모 레코드로 바꾼다(임베딩 포함)."""
    books: list[dict[str, Any]] = []
    for item in items:
        if item.embedding is None:
            continue
        books.append(
            {
                "isbn": item.isbn,
                "title": item.title,
                "author": item.author,
                "publisher": "",
                "pubDate": "",
                "mainCategory": item.main_category,
                "subCategories": list(item.sub_categories),
                "hashtags": list(item.hashtags),
                "description": item.description,
                "source": "chroma_db",
                "bestsellerRank": None,
                "coverUrl": "",
                "hasEmbedding": True,
                "embedding": [round(float(x), 6) for x in item.embedding],
            }
        )
    return books


def crawled_books_from_snapshot(
    snapshot_items: Sequence[Mapping[str, Any]],
    existing_isbns: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """크롤링 스냅샷 항목을 데모 레코드로 바꾼다(임베딩 없음, 규칙 기반 카테고리).

    반환: (레코드 목록, chroma_db 30권과 겹치는 ISBN → 베스트셀러 순위).
    """
    overlap_ranks: dict[str, int] = {}
    books: list[dict[str, Any]] = []
    for raw in snapshot_items:
        isbn = str(raw.get("isbn") or "").strip()
        if not isbn:
            continue
        rank = raw.get("rank")
        title = str(raw.get("title") or "")
        description = str(raw.get("description") or "")
        paths = [list(p) for p in (raw.get("category_paths") or []) if isinstance(p, (list, tuple))]
        if isbn in existing_isbns:
            # 이미 임베딩이 있는 30권에 같은 책이 있으면 한 항목만 남긴다(임베딩 쪽 유지).
            if isinstance(rank, int):
                overlap_ranks[isbn] = rank
            continue
        main_category, sub_categories = map_store_categories(paths, title, description)
        books.append(
            {
                "isbn": isbn,
                "title": title,
                "author": str(raw.get("author") or ""),
                "publisher": str(raw.get("publisher") or ""),
                "pubDate": str(raw.get("pub_date") or ""),
                "mainCategory": main_category,
                "subCategories": sub_categories,
                "hashtags": [],
                "description": description,
                "source": "yes24_bestseller",
                "bestsellerRank": rank if isinstance(rank, int) else None,
                "coverUrl": str(raw.get("cover_url") or ""),
                "hasEmbedding": False,
                "storeCategoryPaths": paths,
                "url": str(raw.get("url") or ""),
            }
        )
    return books, overlap_ranks


def export_demo_data(
    chroma_path: Path,
    snapshot_path: Path,
) -> dict[str, Any]:
    """chroma_db + 베스트셀러 스냅샷 → books.json 페이로드."""
    catalog = load_catalog_from_chroma(chroma_path)
    chroma_books = chroma_books_from_catalog(catalog.items)
    if not chroma_books:
        raise SystemExit("chroma_db에 임베딩이 있는 책이 없습니다.")

    snapshot_meta: dict[str, Any] = {}
    snapshot_items: list[Mapping[str, Any]] = []
    if snapshot_path.exists():
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
        snapshot_meta = dict(payload.get("meta") or {})
        snapshot_items = list(payload.get("items") or [])

    crawled_books, overlap_ranks = crawled_books_from_snapshot(
        snapshot_items, {str(book["isbn"]) for book in chroma_books}
    )
    for book in chroma_books:
        if book["isbn"] in overlap_ranks:
            book["bestsellerRank"] = overlap_ranks[book["isbn"]]

    books: list[dict[str, Any]] = [*chroma_books, *crawled_books]
    for index, book in enumerate(books):
        book["id"] = index

    vocabulary, vectors = build_tfidf(books)
    for book, vector in zip(books, vectors, strict=True):
        book["tfidf"] = vector

    diagnostics = chroma_embedding_diagnostics([book for book in books if book.get("hasEmbedding")])

    generated_at = datetime.now(KST).isoformat(timespec="seconds")
    meta: dict[str, Any] = {
        "generatedAt": generated_at,
        "total": len(books),
        "chromaCount": len(chroma_books),
        "bestsellerCount": len(crawled_books),
        "chroma": {
            "source": "chroma_db (books 컬렉션)",
            "count": len(chroma_books),
            "embeddingModel": "text-embedding-ada-002",
            "dimension": int(diagnostics.get("dimension", 0)) or None,
        },
        "bestseller": {
            "source": snapshot_meta.get("source_name", "YES24 국내도서 종합 베스트"),
            "sourceUrl": snapshot_meta.get("source_url", ""),
            "period": snapshot_meta.get("period", ""),
            "collectedAt": snapshot_meta.get("collected_at", ""),
            "count": len(crawled_books),
            "duplicatesWithChroma": len(overlap_ranks),
        },
        "rerank": {
            "categoryWeight": DEFAULT_CATEGORY_WEIGHT,
            "mmrLambda": DEFAULT_MMR_LAMBDA,
            "poolSize": DEFAULT_POOL_SIZE,
            "excludeRecentDays": DEFAULT_EXCLUDE_RECENT_DAYS,
        },
        "tfidf": {
            "description": (
                "제목(2회)+대분류+서브카테고리+해시태그+소개글의 문자 2·3-gram + 단어 토큰 TF-IDF "
                "(sublinear tf, smooth idf, L2 정규화, 어휘는 문서빈도 상위 N개)"
            ),
            "nTerms": len(vocabulary),
            "minDf": TFIDF_MIN_DF,
            "maxTerms": TFIDF_MAX_TERMS,
        },
        "crawledCategories": {
            "method": "규칙 기반 매핑",
            "description": (
                "YES24 분야 경로(잎·중간 분야) + 제목·소개글 키워드 규칙으로 30권 라벨 어휘에 "
                "맞춘 태그를 붙입니다. LLM 분류가 아니며, 크롤링 도서에는 해시태그가 없습니다."
            ),
        },
        "diagnostics": {"chroma": diagnostics},
        "disclaimer": (
            "이 데모는 두 순위 규칙이 같은 입력에서 어떻게 달라지는지 보여 주는 시각화이며 "
            "추천 정확도 수치가 아닙니다. 신규 크롤링 도서에는 OpenAI 임베딩이 없어(키 없이 "
            "재현) 로컬 TF-IDF 코사인을 사용하며, 임베딩 코사인과 척도가 달라 모드를 분리했습니다."
        ),
    }
    return {"meta": meta, "vocabulary": vocabulary, "books": books}


def write_demo_data(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="데모용 books.json 내보내기")
    parser.add_argument("--chroma", type=Path, default=DEFAULT_CHROMA, help="chroma_db 폴더")
    parser.add_argument(
        "--bestsellers", type=Path, default=DEFAULT_BESTSELLERS, help="베스트셀러 스냅샷 JSON"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="출력 경로")
    args = parser.parse_args(argv)

    payload = export_demo_data(args.chroma, args.bestsellers)
    write_demo_data(args.out, payload)
    meta = payload["meta"]
    print(
        f"저장: {args.out} — 전체 {meta['total']}권 "
        f"(chroma_db {meta['chromaCount']} + 베스트셀러 {meta['bestsellerCount']}), "
        f"TF-IDF 어휘 {meta['tfidf']['nTerms']}개"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
