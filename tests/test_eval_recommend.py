"""평가 CLI(`scripts/eval_recommend.py`) 테스트.

이 스크립트의 핵심 계약은 **"측정할 수 없으면 수치를 만들지 않고, 사유를 남기고,
종료 코드 2로 끝난다"**이다. 실제 OpenAI 호출 없이 `--embedder fake`와 합성
라벨로 파이프라인만 돌린다(그 수치는 품질 지표가 아니다).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = REPO_ROOT / "scripts" / "eval_recommend.py"
_spec = importlib.util.spec_from_file_location("eval_recommend", _SCRIPT)
assert _spec and _spec.loader
eval_recommend = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = eval_recommend
_spec.loader.exec_module(eval_recommend)

DIM = 1536  # FakeHashEmbedder의 기본 차원


def _embedding(seed: float, dim: int = DIM) -> list[float]:
    vector = [0.0] * dim
    vector[0] = 1.0
    vector[1] = seed
    return vector


def _write_catalog(path: Path, embedded: bool = True, dim: int = DIM) -> Path:
    items = []
    for isbn, title, subs in [
        ("a", "사랑 소설", ["사랑"]),
        ("b", "역사 소설", ["역사"]),
        ("c", "추리 소설", ["추리"]),
    ]:
        item = {
            "isbn": isbn,
            "title": title,
            "author": "저자",
            "main_category": "소설",
            "sub_categories": subs,
            "hashtags": [],
            "description": title,
        }
        if embedded:
            item["embedding"] = _embedding(0.1, dim)
        items.append(item)
    path.write_text(
        json.dumps(
            {"meta": {"collection": "books", "dimension": dim}, "items": items}, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    return path


def _write_labels(path: Path, source: str = "synthetic-format-example") -> Path:
    path.write_text(
        json.dumps(
            {
                "meta": {"label_source": source},
                "users": [
                    {
                        "member_id": "1",
                        "preferences": ["사랑"],
                        "relevant_isbns": ["a"],
                        "graded_relevance": {"a": 2},
                    },
                    {
                        "member_id": "2",
                        "preferences": ["역사"],
                        "relevant_isbns": ["b"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def catalog_json(tmp_path):
    return _write_catalog(tmp_path / "catalog.json")


@pytest.fixture
def labels_json(tmp_path):
    return _write_labels(tmp_path / "labels.json")


def _args(tmp_path, catalog, labels, *extra):
    return [
        "--catalog-json",
        str(catalog),
        "--labels",
        str(labels),
        "--out",
        str(tmp_path / "results.md"),
        "--csv",
        str(tmp_path / "results.csv"),
        "--cache",
        str(tmp_path / "cache.json"),
        *extra,
    ]


def test_defaults_and_command_line():
    args = eval_recommend.parse_args([])
    assert args.embedder == "openai"
    assert args.ks == "1,3,5,10"
    assert args.alpha == pytest.approx(0.15)
    assert args.allow_synthetic is False
    assert eval_recommend.command_line(["--dry-run"]) == (
        "python scripts/eval_recommend.py --dry-run"
    )


def test_missing_catalog_returns_2(tmp_path, capsys):
    code = eval_recommend.main(_args(tmp_path, tmp_path / "nope.json", tmp_path / "labels.json"))
    assert code == eval_recommend.EXIT_NOT_MEASURED
    assert "카탈로그를 읽지 못했습니다" in capsys.readouterr().err


def test_missing_labels_writes_not_measured_report(tmp_path, catalog_json, capsys):
    out = tmp_path / "results.md"
    code = eval_recommend.main(
        [
            "--catalog-json",
            str(catalog_json),
            "--labels",
            str(tmp_path / "nope.json"),
            "--out",
            str(out),
            "--csv",
            str(tmp_path / "results.csv"),
        ]
    )

    assert code == eval_recommend.EXIT_NOT_MEASURED
    text = out.read_text(encoding="utf-8")
    assert "## 수치 미산출" in text
    assert "라벨 파일이 없습니다" in text
    assert "label_source: `missing`" in text
    assert "수치 미산출" in capsys.readouterr().out


def test_dry_run_validates_and_does_not_measure(tmp_path, catalog_json, labels_json):
    out = tmp_path / "results.md"
    code = eval_recommend.main(_args(tmp_path, catalog_json, labels_json, "--dry-run"))

    assert code == eval_recommend.EXIT_NOT_MEASURED
    text = out.read_text(encoding="utf-8")
    assert "--dry-run: 라벨/카탈로그 검증만 수행했습니다." in text
    assert "## 라벨 검증" in text
    assert "- 사용자 수: 2" in text
    assert not (tmp_path / "results.csv").exists()


def test_synthetic_labels_need_explicit_flag(tmp_path, catalog_json, labels_json):
    code = eval_recommend.main(_args(tmp_path, catalog_json, labels_json))

    assert code == eval_recommend.EXIT_NOT_MEASURED
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "--allow-synthetic" in text
    assert "라벨 출처가 'synthetic-format-example'" in text
    assert not (tmp_path / "results.csv").exists()


def test_fake_embedder_pipeline_produces_report_and_csv(tmp_path, catalog_json, labels_json):
    code = eval_recommend.main(
        _args(tmp_path, catalog_json, labels_json, "--embedder", "fake", "--allow-synthetic")
    )

    assert code == eval_recommend.EXIT_OK
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "fake 임베더는 의미 기반 유사도가 아닙니다" in text
    assert "## 요약" in text
    assert "| `baseline_vector` |" in text
    assert (tmp_path / "results.csv").exists()
    # 캐시는 openai 임베더에만 쓰인다
    assert not (tmp_path / "cache.json").exists()


def test_variants_and_ks_are_respected(tmp_path, catalog_json, labels_json):
    code = eval_recommend.main(
        _args(
            tmp_path,
            catalog_json,
            labels_json,
            "--embedder",
            "fake",
            "--allow-synthetic",
            "--variants",
            "baseline_vector",
            "--ks",
            "1,3",
        )
    )

    assert code == eval_recommend.EXIT_OK
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "`production_hybrid`" not in text
    assert "Recall@5" not in text
    assert "Recall@3" in text


def test_print_stats(tmp_path, catalog_json, labels_json, capsys):
    eval_recommend.main(_args(tmp_path, catalog_json, labels_json, "--dry-run", "--print-stats"))
    out = capsys.readouterr().out
    assert "카탈로그: " in out
    assert f"3권, 임베딩 차원 {DIM}" in out
    assert "대분류 라벨 1종" in out
    assert "대분류 필드에 값이 2개 이상 들어간 책" not in out


def test_export_catalog_without_embeddings(tmp_path, catalog_json, labels_json, capsys):
    target = tmp_path / "snapshot" / "catalog.json"
    eval_recommend.main(
        _args(
            tmp_path,
            catalog_json,
            labels_json,
            "--dry-run",
            "--export-catalog",
            str(target),
        )
    )

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["meta"]["n_items"] == 3
    assert payload["meta"]["includes_embeddings"] is False
    assert "embedding" not in payload["items"][0]
    assert "카탈로그 스냅샷 저장" in capsys.readouterr().out


def test_export_catalog_with_embeddings(tmp_path, catalog_json, labels_json):
    target = tmp_path / "catalog_full.json"
    eval_recommend.main(
        _args(
            tmp_path,
            catalog_json,
            labels_json,
            "--dry-run",
            "--export-catalog",
            str(target),
            "--include-embeddings",
        )
    )
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["meta"]["includes_embeddings"] is True
    assert len(payload["items"][0]["embedding"]) == DIM


def test_openai_embedder_without_key_is_not_measured(
    tmp_path, catalog_json, labels_json, monkeypatch
):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    code = eval_recommend.main(_args(tmp_path, catalog_json, labels_json, "--allow-synthetic"))

    assert code == eval_recommend.EXIT_NOT_MEASURED
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "OPENAI_API_KEY" in text


def test_catalog_without_embeddings_is_not_measured(tmp_path, labels_json):
    catalog = _write_catalog(tmp_path / "no_vec.json", embedded=False)
    code = eval_recommend.main(
        _args(tmp_path, catalog, labels_json, "--embedder", "fake", "--allow-synthetic")
    )

    assert code == eval_recommend.EXIT_NOT_MEASURED
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "카탈로그 임베딩이 없어" in text


def test_embedding_dimension_mismatch_is_not_measured(tmp_path, labels_json):
    """카탈로그를 다른 차원의 임베더로 만들어 두면 트레이스백 대신 사유를 남긴다."""
    catalog = _write_catalog(tmp_path / "dim8.json", dim=8)
    code = eval_recommend.main(
        _args(tmp_path, catalog, labels_json, "--embedder", "fake", "--allow-synthetic")
    )

    assert code == eval_recommend.EXIT_NOT_MEASURED
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "질의 임베딩 차원(1536)이 카탈로그 임베딩 차원(8)과 다릅니다" in text
