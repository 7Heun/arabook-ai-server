"""임베딩 공간 진단(scripts/catalog_diagnostics.py) 테스트."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from eval.catalog import Catalog, CatalogItem

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "catalog_diagnostics.py"
_spec = importlib.util.spec_from_file_location("catalog_diagnostics", _SCRIPT)
assert _spec and _spec.loader
diagnostics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diagnostics)


def _catalog(items):
    return Catalog(items=items, source="test", dimension=2)


def _item(isbn, subs, embedding):
    return CatalogItem(
        isbn=isbn,
        title=isbn,
        author="a",
        main_category="소설",
        sub_categories=subs,
        hashtags=(),
        embedding=embedding,
    )


def test_neighbors_share_category_when_clustered():
    catalog = _catalog(
        [
            _item("a", ("x",), (1.0, 0.0)),
            _item("b", ("x",), (0.99, 0.01)),
            _item("c", ("y",), (0.0, 1.0)),
        ]
    )
    result = diagnostics.diagnose(catalog)
    assert result["n_items"] == 3
    assert result["hit_at_1"] == 2  # a<->b 는 서로 같은 카테고리, c는 다름
    assert result["share_at_1"] == pytest.approx(2 / 3)
    assert result["lift_at_1"] > 1


def test_expected_rate_reflects_category_frequency():
    # 모두 같은 카테고리면 우연 기대값도 100% → lift 1
    catalog = _catalog(
        [
            _item("a", ("x",), (1.0, 0.0)),
            _item("b", ("x",), (0.0, 1.0)),
        ]
    )
    result = diagnostics.diagnose(catalog)
    assert result["expected_at_1"] == pytest.approx(1.0)
    assert result["lift_at_1"] == pytest.approx(1.0)


def test_lists_books_without_shared_category():
    catalog = _catalog(
        [
            _item("a", ("x",), (1.0, 0.0)),
            _item("b", ("y",), (0.99, 0.01)),
        ]
    )
    result = diagnostics.diagnose(catalog)
    assert result["hit_at_1"] == 0
    assert len(result["no_shared_category"]) == 2


# ---------------------------------------------------------------- 리포트/CLI
def test_format_markdown_reports_shares_lift_and_worst_books():
    catalog = _catalog(
        [
            _item("a", ("x",), (1.0, 0.0)),
            _item("b", ("x",), (0.99, 0.01)),
            _item("c", ("y",), (0.0, 1.0)),
        ]
    )
    result = diagnostics.diagnose(catalog)

    text = diagnostics.format_markdown(result, "test")

    assert text.startswith("# 카탈로그 임베딩 진단 (정확도 아님)")
    assert "- 출처: `test`" in text
    assert "최근접 1권이 서브카테고리를 공유 | 2/3 (66.7%)" in text
    assert "lift (관측 / 우연) |" in text
    assert "**추천 정확도로 인용하면 안 됩니다.**" in text
    assert "최근접 이웃과 서브카테고리가 전혀 겹치지 않는 책 (1권)" in text


def test_format_markdown_without_lift_and_without_mismatches():
    one = _catalog([_item("a", ("x",), (1.0, 0.0))])
    result = diagnostics.diagnose(one)

    text = diagnostics.format_markdown(result, "test")

    assert result["lift_at_1"] is None
    assert "| lift | – |" in text
    # 최근접 이웃이 없는 1권 카탈로그는 "겹치지 않는 책" 목록도 비어 있다
    assert "없음" in text


def test_main_reads_catalog_json_and_writes_report(tmp_path, capsys):
    import json

    payload = {
        "meta": {"dimension": 2},
        "items": [
            {
                "isbn": "a",
                "title": "A",
                "sub_categories": ["x"],
                "embedding": [1.0, 0.0],
            },
            {
                "isbn": "b",
                "title": "B",
                "sub_categories": ["x"],
                "embedding": [0.9, 0.1],
            },
        ],
    }
    source = tmp_path / "catalog.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    out = tmp_path / "out" / "diagnostics.md"

    assert diagnostics.main(["--catalog-json", str(source), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# 카탈로그 임베딩 진단")
    assert "카탈로그 임베딩 진단" in capsys.readouterr().out


def test_main_rejects_catalog_without_embeddings(tmp_path):
    import json

    source = tmp_path / "no_vec.json"
    source.write_text(
        json.dumps({"items": [{"isbn": "a", "title": "A", "sub_categories": ["x"]}]}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as caught:
        diagnostics.main(["--catalog-json", str(source)])
    assert "임베딩이 없습니다" in str(caught.value)
