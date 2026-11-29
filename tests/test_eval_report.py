"""평가 리포트 생성(`eval/report.py`) 테스트.

리포트는 "측정하지 않은 값을 0으로 채우지 않는다"는 규칙을 지켜야 한다. 그래서
(1) 수치가 있을 때 표가 실제 값으로 채워지는지, (2) 수치가 없을 때 `미산출`과
사유가 남는지를 나눠 확인한다.
"""

from __future__ import annotations

import csv
import re

import pytest

from eval.harness import ValidationReport, VariantResult
from eval.report import RunContext, _metric_header, render_markdown, write_csv, write_markdown

KS = [1, 3]


def _aggregate(value: float | None = 0.5) -> dict:
    pair = {"value": value, "n": 2}
    return {
        "n_users": 2,
        "recall": {k: dict(pair) for k in KS},
        "precision": {k: dict(pair) for k in KS},
        "mrr": dict(pair),
        "ndcg": {k: {"value": None, "n": 0} for k in KS},
        "distinct_categories": {k: {"value": 2.0, "n": 2} for k in KS},
        "entropy": {k: {"value": 0.75, "n": 2} for k in KS},
    }


def _result(key: str = "baseline_vector", notes: str = "") -> VariantResult:
    return VariantResult(
        key=key,
        label="벡터 유사도만",
        notes=notes,
        aggregate=_aggregate(),
        coverage={1: 0.1, 3: 0.25},
        ranked={"u1": ["a", "b", "c"], "u2": ["d"]},
    )


def _context(**overrides) -> RunContext:
    values = dict(
        labels_path="eval/labels.json",
        label_source="manual",
        n_users=2,
        catalog_source="chroma:chroma_db",
        n_items=30,
        embedder="openai",
        ks=KS,
        alpha=0.15,
        command="python scripts/eval_recommend.py --labels eval/labels.json",
    )
    values.update(overrides)
    return RunContext(**values)


def test_metric_header_order():
    assert _metric_header([1, 3]) == [
        "Recall@1",
        "Recall@3",
        "Precision@1",
        "Precision@3",
        "MRR",
        "nDCG@1",
        "nDCG@3",
    ]


def test_render_markdown_contains_measured_values():
    text = render_markdown(_context(), {"baseline_vector": _result(notes="비고")})

    assert text.startswith("# 추천 품질 평가 결과")
    assert "- 실행 명령: `python scripts/eval_recommend.py --labels eval/labels.json`" in text
    assert "- 라벨 파일: `eval/labels.json` (label_source: `manual`)" in text
    assert "- 평가 사용자 수: 2" in text
    assert "- 카탈로그: `chroma:chroma_db` (30권)" in text
    # 요약 표: 값이 있으면 소수 3자리, 없으면 미산출
    assert "| `baseline_vector` | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 미산출 | 미산출 |" in text
    # 커버리지 표는 소수 3자리, 종류 수는 소수 2자리
    assert "| `baseline_vector` | 0.100 | 0.250 | 2.00 | 2.00 | 0.750 | 0.750 |" in text
    assert "| `baseline_vector` | 벡터 유사도만 | 비고 |" in text
    assert "## 수치 미산출" not in text


def test_render_markdown_uses_dash_for_missing_notes():
    text = render_markdown(_context(), {"v": _result(key="v")})
    assert "| `v` | 벡터 유사도만 | - |" in text


def test_render_markdown_without_results_keeps_reason_and_validation():
    validation = ValidationReport(
        n_users=1,
        n_users_without_preferences=["u2"],
        n_users_without_relevant=[],
        unknown_relevant_isbns={"u1": ["x", "y"]},
        unknown_preference_labels={"u2": ["없는 라벨"]},
        n_relevant_values=[2],
    )
    text = render_markdown(
        _context(
            warnings=["fake 임베더입니다."], validation=validation, not_run_reason="라벨 없음"
        ),
        None,
    )
    assert "## 수치 미산출" in text
    assert "라벨 없음" in text
    assert "측정하지 않은 수치를 채워 넣지 않습니다." in text
    assert "> - fake 임베더입니다." in text
    assert "- 카탈로그에 없는 정답 ISBN: 2건 (1명)" in text
    # 수치 표는 만들지 않는다
    assert "Recall@1" not in text


def test_render_markdown_without_results_uses_default_reason():
    text = render_markdown(_context(), None)
    assert "평가를 실행하지 않았습니다." in text


def test_render_validation_skips_empty_sections():
    validation = ValidationReport(
        n_users=1,
        n_users_without_preferences=[],
        n_users_without_relevant=[],
        unknown_relevant_isbns={},
        unknown_preference_labels={},
        n_relevant_values=[],
    )
    text = render_markdown(_context(validation=validation), None)
    assert "사용자당 정답 수" not in text
    assert "카탈로그에 없는 정답 ISBN" not in text
    assert "카탈로그 서브카테고리에 없는 선호 라벨" not in text
    assert "- 사용자 수: 1" in text


def test_write_csv_has_one_row_per_metric_and_keeps_none_empty(tmp_path):
    results = {"v": _result(key="v")}
    path = tmp_path / "out" / "results.csv"

    write_csv(results, path, KS)

    rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    # 변형 1개 × (k 2개 × 6지표 + MRR 1행) = 13행
    assert len(rows) == 13
    assert rows[0] == {
        "variant": "v",
        "metric": "recall",
        "k": "1",
        "value": "0.500000",
        "n": "2",
    }
    ndcg = [row for row in rows if row["metric"] == "ndcg" and row["k"] == "1"][0]
    assert ndcg["value"] == ""  # 미산출은 빈 셀
    assert ndcg["n"] == "0"
    mrr = [row for row in rows if row["metric"] == "mrr"]
    assert len(mrr) == 1 and mrr[0]["k"] == ""
    coverage = [row for row in rows if row["metric"] == "coverage"]
    assert [row["value"] for row in coverage] == ["0.100000", "0.250000"]
    assert coverage[0]["n"] == "2"  # 커버리지의 n은 순위 목록(사용자) 수


def test_write_markdown_creates_parent_directory(tmp_path):
    path = tmp_path / "nested" / "results.md"
    write_markdown("# 제목\n", path)
    assert path.read_text(encoding="utf-8") == "# 제목\n"


@pytest.mark.parametrize("value, expected", [(None, "미산출"), (1.0, "1.000"), (0.12345, "0.123")])
def test_format_metric(value, expected):
    from eval.metrics import format_metric

    assert format_metric(value) == expected


def test_generated_timestamp_has_date_and_timezone():
    text = render_markdown(_context(), None)
    generated = [line for line in text.splitlines() if line.startswith("- 생성 시각: ")][0]
    stamp = generated.split(": ", 1)[1]
    # `YYYY-MM-DD HH:MM:SS TZ` — 타임존 약어는 실행 환경에 따라 다르다.
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \S+", stamp)
