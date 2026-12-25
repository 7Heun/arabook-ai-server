"""인터랙티브 웹 데모 (`GET /demo`).

GitHub Pages가 저장소의 `docs/`를 그대로 서빙하므로, 같은 파일을 FastAPI에서도
열 수 있게 두 경로만 연결한다.

- `GET /demo` → `docs/index.html` (CSS·JS·계산 로직은 이 HTML 안에 들어 있다)
- `GET /demo/data/books.json` → `docs/data/books.json` (chroma_db 30권 + 크롤링 베스트셀러)

파일 경로는 사용자 입력을 받지 않는다(고정 경로 두 개뿐). 파일이 없는 배포(예:
`docs/`를 뺀 이미지)에서는 404로 이유를 알려 준다.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response

router = APIRouter(tags=["demo"])

#: 저장소 루트의 `docs/`. `app/routers/demo.py`에서 두 단계 위가 저장소 루트다.
DEMO_DIR = Path(__file__).resolve().parents[2] / "docs"

INDEX_FILE_NAME = "index.html"
BOOKS_FILE_NAME = "books.json"


def _demo_file(relative_path: str) -> Path:
    path = DEMO_DIR / relative_path
    if not path.is_file():
        raise HTTPException(status_code=404, detail="데모 파일을 찾을 수 없습니다.")
    return path


@router.get(
    "/demo",
    response_class=HTMLResponse,
    summary="인터랙티브 웹 데모 (GitHub Pages와 같은 docs/index.html)",
)
async def demo_page() -> Response:
    return HTMLResponse(
        _demo_file(INDEX_FILE_NAME).read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-cache"},
    )


@router.get(
    "/demo/data/books.json",
    response_class=FileResponse,
    summary="데모 데이터 (chroma_db 30권 + 크롤링 베스트셀러, TF-IDF 특징 포함)",
)
async def demo_books() -> Response:
    return FileResponse(
        _demo_file(f"data/{BOOKS_FILE_NAME}"),
        media_type="application/json; charset=utf-8",
        headers={"Cache-Control": "public, max-age=300"},
    )
