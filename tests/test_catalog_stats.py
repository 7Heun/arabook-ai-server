"""카탈로그 통계 스크립트(`scripts/catalog_stats.py`) 테스트.

chromadb를 쓰지 않고 `chroma.sqlite3`를 읽기 전용으로 연다. 여기서는 실제와 같은
최소 스키마(`embeddings` + `embedding_metadata`)를 임시 sqlite 파일로 만들어
집계·출력·종료 코드를 확인한다.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "catalog_stats.py"
_spec = importlib.util.spec_from_file_location("catalog_stats", _SCRIPT)
assert _spec and _spec.loader
catalog_stats = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = catalog_stats
_spec.loader.exec_module(catalog_stats)

ROWS = {
    "e1": {
        "isbn": "9788954682152",
        "mainCategory": "소설",
        "subCategory": "한국 근현대사, 사랑",
        "hashtags": "노벨문학상",
        "chroma:document": "설명1",
    },
    "e2": {
        "isbn": "9788936434120",
        "mainCategory": "소설, 역사",
        "subCategory": "한국 근현대사",
        "hashtags": "노벨문학상, 소설",
        "chroma:document": "",
    },
}


def _make_db(path: Path, rows: dict[str, dict[str, str]]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path / "chroma.sqlite3")
    try:
        connection.execute("CREATE TABLE embeddings (id TEXT PRIMARY KEY)")
        connection.execute("CREATE TABLE embedding_metadata (id TEXT, key TEXT, string_value TEXT)")
        for embedding_id, metadata in rows.items():
            connection.execute("INSERT INTO embeddings (id) VALUES (?)", (embedding_id,))
            for key, value in metadata.items():
                connection.execute(
                    "INSERT INTO embedding_metadata (id, key, string_value) VALUES (?, ?, ?)",
                    (embedding_id, key, value),
                )
        # 값이 NULL인 메타데이터도 실제 DB에 있을 수 있다(집계에서 빠져야 한다).
        connection.execute(
            "INSERT INTO embedding_metadata (id, key, string_value) VALUES ('e1', 'publisher', NULL)"
        )
        connection.commit()
    finally:
        connection.close()
    return path


@pytest.fixture
def db_dir(tmp_path):
    return _make_db(tmp_path / "chroma_db", ROWS)


def test_connect_read_only_reports_missing_database(tmp_path):
    with pytest.raises(SystemExit) as caught:
        catalog_stats.connect_read_only(tmp_path / "nope")
    assert "chroma.sqlite3를 찾을 수 없습니다" in str(caught.value)


def test_connect_read_only_accepts_sqlite_file_path(db_dir):
    connection = catalog_stats.connect_read_only(db_dir / "chroma.sqlite3")
    try:
        assert connection.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 2
    finally:
        connection.close()


def test_load_items_groups_metadata_and_skips_null_values(db_dir):
    connection = catalog_stats.connect_read_only(db_dir)
    try:
        items = catalog_stats.load_items(connection)
    finally:
        connection.close()

    assert len(items) == 2
    by_isbn = {item["isbn"]: item for item in items}
    assert by_isbn["9788954682152"]["subCategory"] == "한국 근현대사, 사랑"
    assert "publisher" not in by_isbn["9788954682152"]


def test_statistics_counts_categories_and_data_quality():
    items = [dict(metadata) for metadata in ROWS.values()]
    stats = catalog_stats.statistics(items)

    assert stats["n_items"] == 2
    assert stats["n_main_labels"] == 2  # "소설"과 "소설, 역사"
    assert stats["multi_valued_main"] == ["9788936434120"]
    assert stats["no_description"] == ["9788936434120"]
    assert stats["n_sub_labels"] == 2
    assert stats["n_hashtags"] == 2
    assert stats["avg_sub_per_book"] == pytest.approx(1.5)
    assert stats["top_sub_categories"][0] == ("한국 근현대사", 2)


def test_statistics_handles_empty_input():
    stats = catalog_stats.statistics([])
    assert stats["n_items"] == 0
    assert stats["avg_sub_per_book"] == 0.0


def test_format_markdown_lists_findings():
    text = catalog_stats.format_markdown(catalog_stats.statistics(list(ROWS.values())), "chroma_db")
    assert text.startswith("# 카탈로그 구성 통계")
    assert "- 도서 수: **2권**" in text
    assert "| 소설 | 1 |" in text
    assert "대분류 필드에 값이 2개 이상 들어간 책: 1권" in text
    assert "  - ISBN: 9788936434120" in text
    assert "설명이 비어 있는 책: 1권" in text
    assert "| 한국 근현대사 | 2 |" in text


def test_format_markdown_omits_isbn_line_when_clean():
    text = catalog_stats.format_markdown(
        {
            "n_items": 1,
            "main_categories": [("소설", 1)],
            "n_main_labels": 1,
            "multi_valued_main": [],
            "n_sub_labels": 0,
            "top_sub_categories": [],
            "n_hashtags": 0,
            "top_hashtags": [],
            "no_description": [],
            "avg_sub_per_book": 0.0,
        },
        "test",
    )
    assert "  - ISBN:" not in text


def test_main_prints_markdown(db_dir, capsys):
    assert catalog_stats.main(["--db", str(db_dir)]) == 0
    out = capsys.readouterr().out
    assert "# 카탈로그 구성 통계" in out
    assert "도서 수: **2권**" in out


def test_main_json_and_out_file(db_dir, tmp_path, capsys):
    target = tmp_path / "out" / "stats.json"
    assert catalog_stats.main(["--db", str(db_dir), "--json", "--out", str(target)]) == 0
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["n_items"] == 2
    assert json.loads(capsys.readouterr().out)["n_items"] == 2


def test_main_reports_empty_collection(tmp_path, capsys):
    empty = _make_db(tmp_path / "empty", {})
    assert catalog_stats.main(["--db", str(empty)]) == 2
    assert "메타데이터가 없습니다" in capsys.readouterr().err
