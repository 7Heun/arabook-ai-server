#!/usr/bin/env python3
"""재정렬 파라미터(category_weight, mmr_lambda) **읽기 전용 스윕** (정확도 아님).

무엇을 하는가
-------------
`app/services/reranking.py`의 **운영과 같은 함수**로 순위를 만들면서
`category_weight`(카테고리 가중)와 `mmr_lambda`(다양성 강도)만 바꿔, Top-k가
어떻게 달라지는지 30권 카탈로그의 **저장된 실제 임베딩**으로 잰다. 외부 API는
부르지 않고, `chroma_db`는 임시 복사본만 연다(`eval.catalog`).

기본값(`category_weight=0.15`, `mmr_lambda=0.85`)은 **평가셋으로 튜닝한 값이 아니라
사전 고정값**이다. 이 스크립트는 "튜닝 도구"가 아니라, 그 고정값이 어떤
trade-off 위에 서 있는지 보여 주는 진단 도구다.

지표 (전부 카탈로그·임베딩만으로 계산)
------------------------------------
- `distinct@k`: Top-k에 등장하는 서브카테고리 종류 수 (평균)
- `entropy@k`: Top-k 서브카테고리 분포의 정규화 엔트로피 (평균)
- `mean_sim@k`: 질의-도서 코사인 유사도의 Top-k 평균 (관련도 대리값)
- `cat_hit@k`: Top-k 중 선호 서브카테고리와 하나라도 겹치는 책의 비율 (평균)
- `coverage@k`: 모든 질의의 Top-k 합집합 / 카탈로그 전체
- `jaccard_vs_current`: 현재 운영값(0.15, 0.85)의 Top-k와의 평균 Jaccard

**정확도가 아니다.**
- 사람이 붙인 정답 라벨이 없으므로 Recall·Precision·MRR·nDCG는 계산하지 않는다.
- `cat_hit`는 `category_weight`가 커지면 **구조적으로** 올라간다(가중치가 그 값을
  직접 더하므로). 이 지표만 보고 가중치를 고르면 순환 논리다. 여기서는
  "관련도를 얼마나 포기하는지"를 보는 대리값으로만 쓴다.
- 질의는 대리 질의다(`scripts/diversity_benchmark.py`와 같은 생성 방식):
  책 1권의 임베딩(자기 자신 제외)과 서브카테고리 소속 책들의 평균 임베딩.
  운영 질의는 서브카테고리 **이름 텍스트**의 임베딩이라 조건이 다르다.
  따라서 절대값이 아니라 **설정 사이의 상대 비교**로만 읽어야 한다.
- 카탈로그가 30권이라 커버리지·다양성 수치는 표본이 작다.

사용:
    python scripts/rerank_sweep.py
    python scripts/rerank_sweep.py --lambdas 0.5,0.7,0.85,1.0 --weights 0,0.15,0.3 --k 5
    python scripts/rerank_sweep.py --out eval/rerank_sweep.md --csv eval/rerank_sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.services.reranking import RankingWeights, cosine_similarity  # noqa: E402
from eval.catalog import Catalog, load_catalog_from_chroma  # noqa: E402
from eval.metrics import category_entropy, coverage, distinct_category_count  # noqa: E402
from eval.recommenders import ProductionHybridRecommender, QueryContext, VectorIndex  # noqa: E402
from scripts.diversity_benchmark import (  # noqa: E402
    QUERY_MODES,
    QueryCase,
    build_queries,
    file_md5,
)

#: 현재 운영 기본값 (app/services/reranking.py)
CURRENT_WEIGHT = 0.15
CURRENT_LAMBDA = 0.85
DEFAULT_LAMBDAS = (0.6, 0.75, 0.85, 0.95, 1.0)
DEFAULT_WEIGHTS = (0.0, 0.15, 0.3)


@dataclass(frozen=True)
class Setting:
    category_weight: float
    mmr_lambda: float


@dataclass
class SettingResult:
    mode: str
    setting: Setting
    distinct: float
    entropy: float
    mean_similarity: float
    category_hit: float
    coverage: float
    jaccard_vs_current: float = 0.0

    @property
    def is_current(self) -> bool:
        return (
            abs(self.setting.category_weight - CURRENT_WEIGHT) < 1e-9
            and abs(self.setting.mmr_lambda - CURRENT_LAMBDA) < 1e-9
        )


def parse_floats(text: str) -> tuple[float, ...]:
    """`0,0.15,0.3` → (0.0, 0.15, 0.3). 잘못된 값은 사용법 오류로 끝낸다."""
    values: list[float] = []
    for piece in text.replace(" ", "").split(","):
        if not piece:
            continue
        try:
            value = float(piece)
        except ValueError as exc:
            raise SystemExit(f"숫자가 아닙니다: {piece!r}") from exc
        if not 0.0 <= value <= 1.0:
            raise SystemExit(f"0~1 사이 값이어야 합니다: {value}")
        if value not in values:
            values.append(value)
    if not values:
        raise SystemExit("값이 비어 있습니다.")
    return tuple(values)


def _subset(catalog: Catalog, allowed: frozenset[str] | None) -> Catalog:
    if allowed is None:
        return catalog
    return Catalog(
        items=[item for item in catalog.items if item.isbn in allowed],
        source=catalog.source,
        collection=catalog.collection,
        dimension=catalog.dimension,
    )


def _category_hit(ranked: Sequence[str], preferences: Sequence[str], catalog: Catalog) -> float:
    """Top-k 중 선호 서브카테고리와 겹치는 책의 비율."""
    if not ranked:
        return 0.0
    preferred = set(preferences)
    hits = 0
    for isbn in ranked:
        item = catalog.get(isbn)
        if item and preferred & set(item.sub_categories):
            hits += 1
    return hits / len(ranked)


def evaluate_setting(
    catalog: Catalog,
    queries: Sequence[QueryCase],
    mode: str,
    setting: Setting,
    k: int,
) -> tuple[SettingResult, dict[str, list[str]]]:
    """한 설정으로 모든 질의를 돌려 지표 평균과 질의별 순위를 낸다."""
    categories = catalog.categories_by_isbn()
    weights = RankingWeights(
        category_weight=setting.category_weight,
        mmr_lambda=setting.mmr_lambda,
        pool_size=max(1, len(catalog.items)),
    )
    rankings: dict[str, list[str]] = {}
    distinct: list[float] = []
    entropy: list[float] = []
    similarity: list[float] = []
    hits: list[float] = []

    for query in queries:
        pool = _subset(catalog, query.allowed_isbns)
        index = VectorIndex(pool)
        recommender = ProductionHybridRecommender(index, weights=weights)
        context = QueryContext(
            member_id=query.name,
            preferences=query.preferences,
            query_text=" ".join(query.preferences),
            query_embedding=list(query.embedding),
        )
        ranked = recommender.rank(context, k)
        rankings[query.name] = ranked
        distinct.append(float(distinct_category_count(ranked, categories)))
        entropy.append(category_entropy(ranked, categories, k))
        hits.append(_category_hit(ranked, query.preferences, pool))
        similarities = []
        for isbn in ranked:
            item = pool.get(isbn)
            if item is not None and item.embedding is not None:
                similarities.append(cosine_similarity(query.embedding, item.embedding))
        similarity.append(sum(similarities) / len(similarities) if similarities else 0.0)

    def mean(values: Sequence[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    result = SettingResult(
        mode=mode,
        setting=setting,
        distinct=mean(distinct),
        entropy=mean(entropy),
        mean_similarity=mean(similarity),
        category_hit=mean(hits),
        coverage=coverage(list(rankings.values()), catalog.isbns),
    )
    return result, rankings


def _jaccard(left: Sequence[str], right: Sequence[str]) -> float:
    left_set, right_set = set(left), set(right)
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 1.0


def _compare_to_current(
    result: SettingResult,
    rankings: dict[str, list[str]],
    current: dict[str, list[str]],
) -> float:
    overlaps = [_jaccard(rankings[name], current[name]) for name in rankings if name in current]
    return sum(overlaps) / len(overlaps) if overlaps else 0.0


def sweep(
    catalog: Catalog,
    queries: Sequence[QueryCase],
    mode: str,
    settings: Sequence[Setting],
    k: int,
) -> list[SettingResult]:
    """모든 설정을 돌리고, 현재 운영값 대비 순위 차이까지 채운다."""
    computed: list[tuple[SettingResult, dict[str, list[str]]]] = [
        evaluate_setting(catalog, queries, mode, setting, k) for setting in settings
    ]

    current: dict[str, list[str]] | None = next(
        (rankings for result, rankings in computed if result.is_current), None
    )
    if current is None:
        # 스윕 목록에 현재값이 없으면 따로 돌려 비교 기준으로만 쓴다(표에는 추가하지 않는다).
        _, current = evaluate_setting(
            catalog, queries, mode, Setting(CURRENT_WEIGHT, CURRENT_LAMBDA), k
        )

    for result, rankings in computed:
        result.jaccard_vs_current = _compare_to_current(result, rankings, current)
    return [result for result, _ in computed]


def _display_source(source: str) -> str:
    """리포트에 적을 카탈로그 위치. 작업 머신의 절대 경로는 저장소 기준으로 줄인다."""
    prefix = f"{REPO_ROOT}/"
    return source.replace(prefix, "") if prefix in source else source


def _direction(value: float, reference: float) -> str:
    if abs(value - reference) < 1e-9:
        return "="
    return "▲" if value > reference else "▼"


def render_markdown(
    *,
    catalog: Catalog,
    results_by_mode: dict[str, list[SettingResult]],
    k: int,
    lambdas: Sequence[float],
    weights: Sequence[float],
    md5_before: dict[str, str],
    md5_after: dict[str, str],
    command: str,
) -> str:
    lines: list[str] = []
    lines.append("# 재정렬 파라미터 스윕 (category_weight × mmr_lambda)")
    lines.append("")
    lines.append(
        "> **정확도 수치가 아닙니다.** 정답 라벨이 없어 Recall/Precision/MRR/nDCG는 계산하지 "
        "않았습니다. 30권 카탈로그의 저장된 임베딩과 대리 질의만으로 잰 상대 비교입니다."
    )
    lines.append("")
    lines.append(f"- 실행: `{command}`")
    lines.append(
        f"- 카탈로그: `{_display_source(catalog.source)}` / {len(catalog.items)}권 "
        f"/ 컬렉션 `{catalog.collection}`"
    )
    lines.append(f"- k = {k}, mmr_lambda ∈ {list(lambdas)}, category_weight ∈ {list(weights)}")
    lines.append(
        f"- 현재 운영값: category_weight={CURRENT_WEIGHT}, mmr_lambda={CURRENT_LAMBDA} (표에서 `*`)"
    )
    lines.append(
        "- `chroma_db` 원본 불변: "
        + ("파일 md5 실행 전후 동일" if md5_before == md5_after else "**변경 감지됨**")
    )
    lines.append("")
    lines.append("## 읽는 법")
    lines.append("")
    lines.append(
        "- `distinct`·`entropy`는 다양성, `mean_sim`은 질의-도서 코사인(관련도 대리값)이다."
    )
    lines.append(
        "- `cat_hit`는 선호 서브카테고리와 겹치는 책의 비율이다. `category_weight`가 커지면 "
        "**구조적으로** 올라가므로, 이 값만으로 가중치를 고르면 순환 논리다."
    )
    lines.append(
        "- `jaccard_vs_current`가 1.0이면 현재 운영값과 Top-k가 같다는 뜻이다(설정을 바꿔도 결과가 같음)."
    )
    lines.append("- 질의는 대리 질의이므로 절대값이 아니라 설정 사이의 상대 비교로만 읽는다.")
    lines.append("")

    for mode in QUERY_MODES:
        results = results_by_mode.get(mode)
        if not results:
            continue
        title = (
            "책 임베딩 질의 (자기 자신 제외)" if mode == "book" else "서브카테고리 평균 임베딩 질의"
        )
        lines.append(f"## 질의 모드 `{mode}` — {title}")
        lines.append("")
        lines.append(
            f"| category_weight | mmr_lambda | distinct@{k} | entropy@{k} | mean_sim@{k} "
            f"| cat_hit@{k} | coverage@{k} | jaccard_vs_current |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        baseline = next((item for item in results if item.is_current), None)
        for result in results:
            mark = " *" if result.is_current else ""
            sim_direction = (
                _direction(result.mean_similarity, baseline.mean_similarity) if baseline else ""
            )
            lines.append(
                f"| {result.setting.category_weight:.2f}{mark} | {result.setting.mmr_lambda:.2f} "
                f"| {result.distinct:.2f} | {result.entropy:.3f} "
                f"| {result.mean_similarity:.4f} {sim_direction} "
                f"| {result.category_hit * 100:.1f}% | {result.coverage * 100:.1f}% "
                f"| {result.jaccard_vs_current:.3f} |"
            )
        lines.append("")

    lines.append("## 한계")
    lines.append("")
    lines.append(
        "- 라벨이 없어 '어느 설정이 더 좋은 추천인가'는 이 표로 답할 수 없다. trade-off의 위치만 보여 준다."
    )
    lines.append("- 카탈로그 30권: 커버리지·다양성은 표본이 작아 1~2권 차이도 크게 보인다.")
    lines.append(
        "- 대리 질의(책 임베딩/카테고리 평균)는 운영 질의(서브카테고리 이름 임베딩)와 조건이 다르다."
    )
    lines.append(
        "- `pool_size`는 카탈로그 전체(30)로 두었다. 운영 기본값 20과 다르다(30권에서는 차이가 없다)."
    )
    lines.append("")
    return "\n".join(lines)


def write_csv(path: Path, results_by_mode: dict[str, list[SettingResult]], k: int) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "mode",
                "category_weight",
                "mmr_lambda",
                f"distinct@{k}",
                f"entropy@{k}",
                f"mean_sim@{k}",
                f"cat_hit@{k}",
                f"coverage@{k}",
                "jaccard_vs_current",
                "is_current",
            ]
        )
        for mode, results in results_by_mode.items():
            for result in results:
                writer.writerow(
                    [
                        mode,
                        result.setting.category_weight,
                        result.setting.mmr_lambda,
                        f"{result.distinct:.4f}",
                        f"{result.entropy:.4f}",
                        f"{result.mean_similarity:.6f}",
                        f"{result.category_hit:.4f}",
                        f"{result.coverage:.4f}",
                        f"{result.jaccard_vs_current:.4f}",
                        result.is_current,
                    ]
                )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="재정렬 파라미터 읽기 전용 스윕 (정확도 아님)")
    parser.add_argument("--chroma-dir", default=str(REPO_ROOT / "chroma_db"))
    parser.add_argument("--collection", default="books")
    parser.add_argument("--query-mode", default="both", choices=["book", "category", "both"])
    parser.add_argument("--lambdas", default=",".join(str(v) for v in DEFAULT_LAMBDAS))
    parser.add_argument("--weights", default=",".join(str(v) for v in DEFAULT_WEIGHTS))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--out", default=str(REPO_ROOT / "eval" / "rerank_sweep.md"))
    parser.add_argument("--csv", default=str(REPO_ROOT / "eval" / "rerank_sweep.csv"))
    args = parser.parse_args(argv)

    if args.k < 1:
        raise SystemExit("--k는 1 이상이어야 합니다.")
    lambdas = parse_floats(args.lambdas)
    weights = parse_floats(args.weights)

    chroma_path = Path(args.chroma_dir)
    md5_before = file_md5(chroma_path) if chroma_path.exists() else {}
    catalog = load_catalog_from_chroma(chroma_path, collection_name=args.collection)
    md5_after = file_md5(chroma_path)

    modes = list(QUERY_MODES) if args.query_mode == "both" else [args.query_mode]
    settings = [
        Setting(category_weight=weight, mmr_lambda=lambda_value)
        for lambda_value in lambdas
        for weight in weights
    ]

    results_by_mode: dict[str, list[SettingResult]] = {}
    for mode in modes:
        queries = build_queries(catalog, mode)
        print(f"[{mode}] 질의 {len(queries)}건 × 설정 {len(settings)}개")
        results_by_mode[mode] = sweep(catalog, queries, mode, settings, args.k)

    command = "python scripts/rerank_sweep.py " + " ".join(sys.argv[1:])
    markdown = render_markdown(
        catalog=catalog,
        results_by_mode=results_by_mode,
        k=args.k,
        lambdas=lambdas,
        weights=weights,
        md5_before=md5_before,
        md5_after=md5_after,
        command=command.strip(),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown + "\n", encoding="utf-8")
    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(csv_path, results_by_mode, args.k)

    print(markdown)
    print(f"\n리포트: {out_path}")
    print(f"CSV: {csv_path}")
    print(
        "chroma_db 원본 불변: "
        + ("예 (md5 동일)" if md5_before == md5_after else "아니오 (md5 변경)")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
