"""재정렬 파라미터 스윕 스크립트(`scripts/rerank_sweep.py`) 테스트.

수치의 타당성을 주장하는 테스트가 아니라, 설정 목록 파싱·지표 연결·현재값 대비
비교·리포트 고지 문구가 깨지지 않는지 보는 회귀 테스트다.
"""

from __future__ import annotations

import csv

import pytest

from eval.catalog import Catalog, CatalogItem
from scripts.diversity_benchmark import build_queries
from scripts.rerank_sweep import (
    CURRENT_LAMBDA,
    CURRENT_WEIGHT,
    Setting,
    _category_hit,
    _subset,
    evaluate_setting,
    main,
    parse_floats,
    render_markdown,
    sweep,
    write_csv,
)


def _item(isbn: str, title: str, subs: tuple[str, ...], embedding: tuple[float, ...]):
    return CatalogItem(
        isbn=isbn,
        title=title,
        author="저자",
        main_category="소설",
        sub_categories=subs,
        hashtags=(),
        description="설명",
        embedding=embedding,
    )


def _catalog() -> Catalog:
    """2개 카테고리 × 3권. 카테고리 안 유사도가 카테고리 간 유사도보다 높게."""
    return Catalog(
        items=[
            _item("a1", "A1", ("가",), (1.0, 0.30, 0.00)),
            _item("a2", "A2", ("가",), (1.0, 0.34, 0.02)),
            _item("a3", "A3", ("가",), (1.0, 0.38, 0.04)),
            _item("b1", "B1", ("나",), (1.0, 0.02, 0.30)),
            _item("b2", "B2", ("나",), (1.0, 0.00, 0.34)),
            _item("b3", "B3", ("나",), (1.0, 0.04, 0.38)),
        ],
        source="test",
        dimension=3,
    )


class TestParseFloats:
    def test_parses_and_dedupes_keeping_order(self):
        assert parse_floats("0.3, 0,0.15,0.3") == (0.3, 0.0, 0.15)

    @pytest.mark.parametrize("text", ["", "  ", ","])
    def test_empty_is_usage_error(self, text):
        with pytest.raises(SystemExit):
            parse_floats(text)

    @pytest.mark.parametrize("text", ["abc", "0.5,x"])
    def test_non_numeric_is_usage_error(self, text):
        with pytest.raises(SystemExit):
            parse_floats(text)

    @pytest.mark.parametrize("text", ["-0.1", "1.5"])
    def test_out_of_range_is_usage_error(self, text):
        with pytest.raises(SystemExit):
            parse_floats(text)


class TestEvaluateSetting:
    def test_metrics_are_in_range(self):
        catalog = _catalog()
        queries = build_queries(catalog, "book")
        result, rankings = evaluate_setting(
            catalog, queries, "book", Setting(0.15, 0.85), k=3
        )
        assert len(rankings) == len(queries)
        assert all(len(ranking) == 3 for ranking in rankings.values())
        assert 0.0 <= result.coverage <= 1.0
        assert 0.0 <= result.entropy <= 1.0
        assert 0.0 <= result.category_hit <= 1.0
        assert result.distinct >= 1.0
        assert -1.0 <= result.mean_similarity <= 1.0
        assert result.is_current is True

    def test_query_book_is_never_recommended_to_itself(self):
        catalog = _catalog()
        queries = build_queries(catalog, "book")
        _, rankings = evaluate_setting(catalog, queries, "book", Setting(0.0, 1.0), k=5)
        for query in queries:
            assert query.name.split(":", 1)[1] not in rankings[query.name]

    def test_stronger_diversity_penalty_never_reduces_distinct_categories(self):
        """같은 가중치에서 mmr_lambda가 작을수록(다양성↑) 다양성 지표가 줄지 않는다."""
        catalog = _catalog()
        queries = build_queries(catalog, "book")
        diverse, _ = evaluate_setting(catalog, queries, "book", Setting(0.15, 0.5), k=3)
        greedy, _ = evaluate_setting(catalog, queries, "book", Setting(0.15, 1.0), k=3)
        assert diverse.distinct >= greedy.distinct
        assert diverse.mean_similarity <= greedy.mean_similarity + 1e-9

    def test_category_hit_ignores_categories_no_one_asked_for(self):
        catalog = _catalog()
        # 선호가 "가"이고 top-k가 전부 "가"면 1.0
        assert _category_hit(["a1", "a2"], ["가"], catalog) == 1.0
        assert _category_hit(["b1", "b2"], ["가"], catalog) == 0.0
        assert _category_hit([], ["가"], catalog) == 0.0
        assert _category_hit(["a1", "b1"], ["가"], catalog) == 0.5


class TestSweep:
    def test_current_setting_matches_itself(self):
        catalog = _catalog()
        queries = build_queries(catalog, "category")
        settings = [
            Setting(0.0, 0.85),
            Setting(CURRENT_WEIGHT, CURRENT_LAMBDA),
            Setting(0.3, 1.0),
        ]
        results = sweep(catalog, queries, "category", settings, k=3)
        current = next(result for result in results if result.is_current)
        assert current.jaccard_vs_current == pytest.approx(1.0)
        assert all(0.0 <= result.jaccard_vs_current <= 1.0 for result in results)

    def test_current_setting_is_compared_even_when_absent(self):
        catalog = _catalog()
        queries = build_queries(catalog, "book")
        results = sweep(catalog, queries, "book", [Setting(0.0, 0.7)], k=3)
        assert len(results) == 1
        assert 0.0 <= results[0].jaccard_vs_current <= 1.0
        assert results[0].is_current is False


class TestSubset:
    def test_filters_catalog(self):
        catalog = _catalog()
        subset = _subset(catalog, frozenset({"a1", "b1"}))
        assert subset.isbns == ["a1", "b1"]

    def test_no_filter_returns_same_catalog(self):
        catalog = _catalog()
        assert _subset(catalog, None) is catalog


class TestReport:
    def _results(self):
        catalog = _catalog()
        queries = build_queries(catalog, "book")
        settings = [Setting(0.15, 0.85), Setting(0.3, 0.6)]
        return catalog, sweep(catalog, queries, "book", settings, k=3)

    def test_markdown_states_it_is_not_accuracy(self):
        catalog, results = self._results()
        markdown = render_markdown(
            catalog=catalog,
            results_by_mode={"book": results},
            k=3,
            lambdas=(0.85, 0.6),
            weights=(0.15, 0.3),
            md5_before={"chroma.sqlite3": "a"},
            md5_after={"chroma.sqlite3": "a"},
            command="python scripts/rerank_sweep.py",
        )
        assert "정확도 수치가 아닙니다" in markdown
        assert "순환 논리" in markdown
        assert "파일 md5 실행 전후 동일" in markdown
        assert "| category_weight | mmr_lambda | distinct@3" in markdown
        # 현재 운영값 행에 표시가 붙는다.
        assert "| 0.15 * | 0.85 |" in markdown

    def test_md5_change_is_reported(self):
        catalog, results = self._results()
        markdown = render_markdown(
            catalog=catalog,
            results_by_mode={"book": results},
            k=3,
            lambdas=(0.85,),
            weights=(0.15,),
            md5_before={"chroma.sqlite3": "a"},
            md5_after={"chroma.sqlite3": "b"},
            command="cmd",
        )
        assert "변경 감지됨" in markdown

    def test_csv_has_header_and_rows(self, tmp_path):
        _, results = self._results()
        path = tmp_path / "sweep.csv"
        write_csv(path, {"book": results}, k=3)
        rows = list(csv.reader(path.open(encoding="utf-8")))
        assert rows[0][:3] == ["mode", "category_weight", "mmr_lambda"]
        assert len(rows) == 1 + len(results)


def test_main_writes_report_and_csv(tmp_path, capsys):
    catalog = _catalog()
    md5 = {"chroma.sqlite3": "a" * 32}

    class FakeLoad:
        def __call__(self, *args, **kwargs):
            return catalog

    import scripts.rerank_sweep as module

    original_load = module.load_catalog_from_chroma
    original_md5 = module.file_md5
    module.load_catalog_from_chroma = FakeLoad()  # type: ignore[assignment]
    module.file_md5 = lambda path: dict(md5)  # type: ignore[assignment]
    try:
        out = tmp_path / "report.md"
        csv_path = tmp_path / "report.csv"
        code = main(
            [
                "--chroma-dir",
                str(tmp_path),
                "--query-mode",
                "book",
                "--lambdas",
                "0.85",
                "--weights",
                "0.15",
                "--k",
                "3",
                "--out",
                str(out),
                "--csv",
                str(csv_path),
            ]
        )
    finally:
        module.load_catalog_from_chroma = original_load  # type: ignore[assignment]
        module.file_md5 = original_md5  # type: ignore[assignment]

    assert code == 0
    assert out.read_text(encoding="utf-8").startswith("# 재정렬 파라미터 스윕")
    assert csv_path.exists()
    printed = capsys.readouterr().out
    assert "chroma_db 원본 불변: 예" in printed


def test_main_rejects_invalid_k(tmp_path):
    with pytest.raises(SystemExit):
        main(["--k", "0", "--chroma-dir", str(tmp_path)])
