# AraBook AI Server

> 사용자가 고른 관심 분야를 바탕으로 **매일 책 1권을 추천**하는 독서 앱, AraBook의 AI 서버입니다.
> ISBN 하나로 도서 메타데이터·해시태그·카테고리를 모아 MySQL과 벡터 DB(Chroma)에 저장하고,
> 사용자의 취향과 가장 가까운 책을 골라 추천합니다.

- Python 3.10 · FastAPI · OpenAI · Chroma · MySQL
- API 8개 + 헬스체크 3개 + 웹 데모 2개
- 테스트 559개 (외부 API/DB 없이 실행, CI 포함)

---

## 🔗 Interactive Web Demo

- **GitHub Pages**: <https://7heun.github.io/arabook-ai-server/> — 저장소의 `docs/`를 그대로 서빙합니다.
  (Pages 설정: Settings → Pages → Deploy from a branch → 기본 브랜치 `develop` / `/docs`)
- **로컬 FastAPI**: `uvicorn app.main:app` 실행 후 <http://127.0.0.1:8000/demo> — GitHub Pages와 **같은 `docs/index.html`** 을 서빙하고, 데이터는 `GET /demo/data/books.json`으로 받습니다.

화면에서 할 수 있는 것:

- 읽은 책 1~3권을 고르면 **벡터 최근접 top-k**와 **하이브리드 재정렬 top-k**
  (관련도 = 코사인 + `0.15` × 카테고리 일치율, MMR `λ=0.85`, 후보 풀 상위 20권)를 나란히 비교합니다.
  질의 벡터는 고른 책 벡터의 평균, 선호 서브카테고리는 고른 책 서브카테고리의 합집합입니다.
- 추천 권수 `k`(3·5), 최근 30일 추천 이력 제외(`exclude_isbns`)를 켜고 끄며, 후보가 전부 제외될 때의
  `exclusion_relaxed` 정책까지 시연합니다.
- 후보 유사도 분포와 두 순위가 고른 책의 위치를 보여 줍니다. 30권 모드에서는 실측 최근접 이웃
  코사인 `0.839~0.931`(중앙 `0.865`) 군집을 그대로 확인할 수 있습니다.

데이터는 두 출처를 **섞지 않고** 모드로 나눠 보여 줍니다.

| 모드 | 도서 | 유사도 신호 | 비고 |
|---|---|---|---|
| chroma_db 30권 | `chroma_db/books` 실데이터 30권 | 저장된 OpenAI `text-embedding-ada-002` 1536차원 코사인(실측) | 운영과 같은 임베딩·LLM 분류 라벨·해시태그 |
| 확장 카탈로그 178권 | chroma_db 30권 + YES24 국내도서 종합 베스트 148권 (`2026.12.18~24`, 최근 7일 · 수집 `2026-12-25`) | 로컬 TF-IDF 코사인 (제목+소개글+카테고리, 문자 2·3-gram + 단어) | 크롤링 도서에는 OpenAI 임베딩이 없어 TF-IDF로 대체. 카테고리는 서점 분야 경로+키워드 규칙 매핑(LLM 아님), 해시태그 없음 |

> **정확도 수치가 아닙니다.** 사람이 붙인 정답 라벨이 없어, 이 데모는 같은 입력에서 두 순위 규칙이
> 만든 목록과 점수 분포만 보여 줍니다. 질의도 운영처럼 서브카테고리 이름 텍스트를 임베딩한 것이 아니라
> 읽은 책의 벡터 평균이라 조건이 다릅니다. 크롤링 도서는 데모용이며 `chroma_db`·MySQL에는 넣지 않았습니다
> (OpenAI 키로 재임베딩한 뒤 `/add-book`으로 적재해야 합니다).

데이터 재생성(네트워크 → 이후 오프라인 재현 가능):

```bash
python scripts/crawl_bestsellers.py     # YES24 베스트셀러 150권 → docs/data/bestsellers_snapshot.json (순차·요청 사이 0.35s)
python scripts/export_demo_data.py      # chroma_db 30권 + 스냅샷 → docs/data/books.json (임베딩 30권 + TF-IDF 178권)
```

---

## 1. 무엇을 하는 서버인가

AraBook은 사용자가 회원가입할 때 관심 서브카테고리(예: `추리/스릴러`, `SF`, `과학 매거진`)를
고르면, 그 취향에 맞는 책을 하루 1권 추천합니다.

이 저장소는 앱과 DB 사이에서 **"책을 이해하는"** 일을 맡습니다.

| 하는 일 | 왜 필요한가 |
|---|---|
| ISBN → 도서 메타데이터 수집 (알라딘) | 앱에는 ISBN만 들어오고, 화면에 보여줄 제목·저자·표지·설명이 필요하다 |
| 해시태그 수집 (교보문고 검색) | 카테고리 분류의 근거를 늘린다 |
| LLM 카테고리 분류 (대분류 1 + 소분류 N) | 신간마다 사람이 분류하지 않아도 카탈로그가 쌓이게 한다 |
| MySQL + Chroma 이중 저장 | 관계형 조회(서점/관리 화면)와 의미 기반 추천을 동시에 하기 위해 |
| 취향 기반 추천 | 사용자가 고른 서브카테고리와 책을 같은 벡터 공간에서 비교한다 |
| 주기 작업 | 매일 전체 회원 추천 생성, 매월 베스트셀러 카탈로그 갱신 |

### 전체 구조에서의 위치

```mermaid
flowchart LR
    subgraph Client["사용자"]
        IOS["iOS 앱"]
    end

    subgraph Backend["팀 서버"]
        SPRING["Spring API 서버<br/>회원·서재·대여"]
        AI["AraBook AI Server<br/>이 저장소"]
    end

    subgraph Data["데이터"]
        MYSQL[("MySQL")]
        CHROMA[("Chroma<br/>books 컬렉션")]
    end

    subgraph External["외부"]
        ALADIN["알라딘 도서 API"]
        KYOBO["교보문고 검색"]
        OPENAI["OpenAI API"]
    end

    IOS --> SPRING
    SPRING -- "ISBN 등록 / 추천 요청" --> AI
    AI --> ALADIN
    AI --> KYOBO
    AI --> OPENAI
    AI --> MYSQL
    AI --> CHROMA
    SPRING --> MYSQL
```

앱은 Spring 서버와 통신하고, Spring 서버가 이 AI 서버의 API를 호출합니다.
그래서 **API 경로와 응답 형태는 하위 호환이 필수**입니다(요청 필드 이름·camelCase 응답 키 유지).

---

## 2. 데이터 흐름

### (A) 도서 적재 — `POST /add-book`

```mermaid
sequenceDiagram
    participant S as Spring 서버
    participant A as AI 서버
    participant AL as 알라딘 API
    participant KY as 교보문고
    participant LLM as OpenAI
    participant DB as MySQL
    participant V as Chroma

    S->>A: POST /add-book {isbn}
    A->>AL: ItemLookUp (ISBN)
    AL-->>A: 제목·저자·출판사·표지·설명
    A->>KY: 검색 페이지 (ISBN)
    KY-->>A: 해시태그
    A->>LLM: 분류 프롬프트 (제목·저자·설명·해시태그)
    LLM-->>A: "대분류 - 소분류1, 소분류2"
    A->>DB: books / hashtags / 매핑 테이블 저장
    A->>LLM: 임베딩 (제목+저자+설명+카테고리+해시태그)
    LLM-->>A: 1536차원 벡터
    A->>V: books 컬렉션에 문서+메타데이터+벡터 저장
    A-->>S: {message}
```

### (B) 추천 — `POST /recommend` (1권) · `POST /recommendations` (상위 k권)

1. `member_sub_category_selections`에서 회원이 고른 서브카테고리 이름을 읽습니다.
2. 그 이름들을 공백으로 이어 붙인 문자열을 임베딩합니다. (예: `"추리/스릴러 SF"`)
3. Chroma `books` 컬렉션에서 가까운 **후보 20권**(`n_results=20`)을 거리·임베딩과 함께 가져옵니다.
4. **이미 추천한 책을 뺍니다**(`exclude_isbns`). `books` 테이블과
   `daily_book_id_recommendations`를 조인해 최근 `RECOMMEND_EXCLUDE_RECENT_DAYS`(기본 30일)
   안에 이 회원에게 추천한 ISBN을 후보에서 제외합니다.
   - 후보가 **전부** 제외되면 제외를 풀고 같은 규칙으로 추천합니다(30권 카탈로그에서 하루 1권이면
     한 달이면 소진될 수 있어, "추천 없음"보다 낫다고 판단). 이 경우 `/recommendations` 응답의
     `exclusion_relaxed`가 `true`입니다.
   - 제외 이력을 읽지 못해도(테이블·권한 문제) 추천은 계속합니다. 로그만 남깁니다.
   - 읽은 책(대여·서재)은 이 저장소가 스키마를 모르므로 아직 반영하지 않았습니다.
5. 남은 후보를 **하이브리드 재정렬**합니다(`app/services/reranking.py`).
   - 관련도 = 코사인 유사도 + `0.15` × 선호 서브카테고리 일치율
   - 다양성 = MMR: `0.85 × 관련도 − 0.15 × max(이미 뽑힌 책과의 서브카테고리 Jaccard)`
6. `/recommend`는 1순위 ISBN으로 MySQL `books`에서 `book_id`를 얻고,
   `daily_book_id_recommendations`에 **다음 날 날짜**로 저장한 뒤 `{"message": "Recommended book ID: 42"}`로 응답합니다.
   `/recommendations`는 상위 k권을 순위·점수와 함께 응답하며 **이력을 저장하지 않습니다**
   (하루 1권 이력은 Spring 서버가 읽는 계약이라 목록 조회가 채우면 안 됩니다).

> 왜 1위를 바로 쓰지 않는가: 카탈로그 진단에서 책끼리의 최근접 코사인 유사도가
> **0.839~0.931**에 몰려 있었습니다. 상위 후보의 벡터 점수 차이가 0.01~0.05 수준이라,
> 벡터 순위만으로는 선호 카테고리 신호가 거의 반영되지 않습니다. 그래서 카테고리
> 일치율을 더하고, 같은 카테고리 후보가 반복 선택되는 것을 MMR로 눌러 줍니다.
> 가중치는 평가셋으로 튜닝한 값이 아니라 **사전에 고정한 값**입니다(아래 7절).

> 재정렬은 후보 목록 전체의 순위를 만듭니다. `/recommend`는 "하루 1권"이라 그중 1권만
> 응답하므로 다양성 항은 2순위 이하에서만 드러납니다. 그래서 상위 k권을 그대로 주는
> `/recommendations`를 추가했고(1권 응답 스키마는 그대로), 같은 함수를 평가 하네스가
> `production_hybrid` 변형으로 불러 순위 전체의 효과를 잽니다.

---

## 3. API

| 메서드 | 경로 | 요청 | 응답 | 설명 |
|---|---|---|---|---|
| POST | `/generate` | `{prompt, model="gpt-4", max_tokens=100}` | `{generated_text}` | 프롬프트로 텍스트 생성 |
| POST | `/classify` | `{title, author, isbn, description}` | `{title, main_category, sub_category[]}` | 도서 카테고리 분류 (내부에서 해시태그 수집) |
| POST | `/crawl` | `{isbn, max_tokens=100}` | `{isbn, hashtags[]}` | 교보문고 해시태그 수집 |
| POST | `/add-book` | `{isbn}` | `{message}` | 조회·분류·저장 파이프라인 전체 실행 |
| POST | `/delete-book` | `{isbn}` | `{message}` | Chroma에서 도서 삭제 |
| GET | `/get-book?isbn=...` | 쿼리 파라미터 | `{title, author, isbn, description, hashtags, mainCategory, subCategory}` | Chroma에서 도서 조회 |
| POST | `/recommend` | `{member_id}` | `{message}` | 회원 취향 기반 추천 1권 (기존 응답 유지) |
| POST | `/recommendations` | `{member_id, limit=5}` | `{member_id, limit, preferences[], recommendations[], excluded_isbn_count, excluded_candidate_count, exclusion_relaxed, message}` | 회원 취향 기반 상위 k권 (순위·점수 포함) |
| GET | `/demo` | – | `docs/index.html` (HTML) | 인터랙티브 웹 데모 (GitHub Pages와 같은 파일) |
| GET | `/demo/data/books.json` | – | `docs/data/books.json` | 데모 데이터 (chroma_db 30권 + 크롤링 베스트셀러 + TF-IDF) |
| GET | `/health` | – | `{status: "ok"}` | 헬스체크 (기존 경로, liveness와 같은 의미) |
| GET | `/health/live` | – | `{status: "ok"}` | liveness: 프로세스 생존만 확인 (외부 의존성 미확인) |
| GET | `/health/ready` | – | `{status, checks{vector_store, database}}` | readiness: 벡터 저장소를 읽을 수 있는지 확인. 실패 시 `503` |

`/get-book`의 `hashtags`, `subCategory`는 **쉼표로 구분된 문자열**입니다(기존 응답 형태 유지).
ISBN을 받는 모든 엔드포인트는 앞뒤 공백을 지우고, 20자 초과·제어문자가 섞인 값은 `422`로
거절합니다(외부 크롤러·알라딘 URL로 그대로 나가는 값이라 먼저 막습니다). LLM으로 넘어가는
`prompt`·`description`은 20,000자로 상한을 두었습니다.
`/delete-book`은 없는 책이어도 기존과 같이 `200`과 `"존재하지 않는 책 정보입니다."`를 반환합니다.
`/recommend`의 요청·응답과 메시지 문자열(`No preferences found for the member.` 등)도
기존과 같습니다. 내부 추천 알고리즘과 중복 제외만 추가되었습니다(요청/응답 스키마 변경 없음).

### `/recommendations` 응답

```json
{
  "member_id": 1001,
  "limit": 5,
  "preferences": ["추리/스릴러"],
  "recommendations": [
    {
      "rank": 1,
      "book_id": 42,
      "isbn": "9791131963746",
      "title": "유토피아",
      "author": "김유진 (지은이)",
      "main_category": "소설",
      "sub_categories": ["추리/스릴러"],
      "score": 0.987,
      "similarity": 0.837,
      "category_overlap": 1.0
    }
  ],
  "excluded_isbn_count": 12,
  "excluded_candidate_count": 11,
  "exclusion_relaxed": false,
  "message": null
}
```

- `score` = 코사인 유사도 + 가중치 × 카테고리 일치율 (MMR은 앞선 선택과의 중복으로 **순서**만 바꾸므로 점수에 섞지 않았습니다).
- `book_id`는 MySQL `books`에 없으면 `null`입니다(카탈로그와 DB는 별도 적재라 어긋날 수 있음).
- `limit`은 1~20입니다(422로 검증). 선호 카테고리가 없으면 `recommendations`가 빈 배열이고
  기존과 같은 문구가 `message`에 담깁니다.

### 요청 추적 — `X-Request-ID`

모든 HTTP 응답에는 요청 식별자가 `X-Request-ID` 헤더로 붙고, 서버 로그의 **모든 줄**에도
같은 값이 `[req=...]`로 찍힙니다. 클라이언트/프록시가 `X-Request-ID`를 보내면 그 값을 그대로
잇고(영숫자·`._:-`만 남기고 64자로 자름), 없으면 16자리를 새로 만듭니다.

```
2026-11-30 02:10:11 INFO [arabook.access] [req=8f3c1a9e0b2d4c6f] POST /recommendations -> 200 (42.3ms)
2026-11-30 02:10:11 INFO [arabook.errors] [req=8f3c1a9e0b2d4c6f] POST /recommend -> service_unavailable(503): ...
```

- 요청 본문·쿼리 스트링은 접근 로그에 남기지 않습니다(검색어·회원 식별자 노출 방지).
- `asyncio.to_thread`로 넘긴 DB/Chroma 경로의 로그에도 같은 ID가 붙습니다(contextvars 전파).
- 접근 로그는 앱 미들웨어가 남기므로 컨테이너 실행 시 uvicorn 접근 로그는 끕니다(`--no-access-log`).
- 스케줄러·스크립트처럼 요청 밖에서 난 로그는 `[req=-]`입니다.

### 준비 상태(readiness)

`GET /health/ready`는 **벡터 저장소를 실제로 읽어** 봅니다(`collection.count()`). 응답은
`{"status": "ready", "checks": {"vector_store": "ok (30 documents)", "database": "configured"}}`
형태이고, 벡터 저장소를 열지 못하면 `503` + `"vector_store": "unavailable"`입니다(내부 예외
문자열은 응답에 넣지 않고 로그에만 남김).

- DB 상태는 **참고 정보**입니다. DB가 잠깐 느려질 때 컨테이너가 통째로 트래픽에서 빠지는 것을
  피하려고 readiness 판정에는 넣지 않았습니다.
- liveness(`/health/live`)는 외부 의존성을 건드리지 않으므로 재시작 판단에 씁니다.

### 에러 응답

모든 에러는 `{"detail": "사람이 읽을 수 있는 메시지"}` 형태입니다(FastAPI 기본 형태 유지).

| 상태 코드 | 언제 | 예시 |
|---|---|---|
| 404 | 알라딘에서 책을 못 찾음, Chroma에 없는 ISBN 조회 | `존재하지 않는 책 정보입니다.` |
| 422 | 요청 필드 누락/빈 값·형식 위반 (Pydantic 검증) | `prompt`가 빈 문자열, `isbn`이 20자 초과·제어문자 포함, `limit`이 0 또는 21, `prompt`/`description`이 20,000자 초과 |
| 502 | 알라딘·교보·OpenAI 호출 실패, LLM 응답 형식 오류 | `OpenAI 텍스트 생성에 실패했습니다: ...` |
| 503 | MySQL/Chroma 사용 불가 | `데이터베이스에 연결하지 못했습니다: ...` |
| 500 | 서버 설정 오류(`OPENAI_API_KEY` 없음 등), 예상하지 못한 오류 (내부 문자열은 응답에 노출하지 않고 로그에만 남김) | `OPENAI_API_KEY가 설정되어 있지 않습니다.` |

### 예시

```bash
curl -X POST http://localhost:8000/add-book \
  -H "Content-Type: application/json" -d '{"isbn": "9791131963746"}'
# {"message": "책 정보가 성공적으로 추가되었습니다."}

curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" -d '{"member_id": 1}'
# {"message": "Recommended book ID: 42"}
```

서버를 띄우면 `http://localhost:8000/docs`에서 Swagger UI로 바로 호출해 볼 수 있습니다.

---

## 4. 기술 스택과 선택 이유

| 기술 | 쓰는 곳 | 선택 이유 |
|---|---|---|
| **FastAPI** | API | async 지원(외부 API를 여러 개 부르는 파이프라인), Pydantic 검증, OpenAPI 문서 자동 생성 |
| **Pydantic v2** | 요청/응답 스키마 | 필드 검증을 선언적으로. 잘못된 입력이 500이 아니라 422로 떨어짐 |
| **OpenAI (AsyncOpenAI)** | 카테고리 분류, 임베딩, 텍스트 생성 | 분류 규칙을 프롬프트로 관리할 수 있고, 임베딩으로 취향-도서 유사도를 계산 |
| **Chroma** | 벡터 저장소 | 별도 서버 없이 파일 기반으로 동작(`chroma_db/`). 팀 규모에서 인프라 부담이 가장 적음 |
| **MySQL** | 도서·회원·대여·추천 이력 | Spring 서버가 이미 쓰는 스키마와 같은 DB를 공유해야 함 |
| **SSH 터널 (sshtunnel)** | MySQL 접속 | DB를 공인망에 열지 않기 위해. 접속 정보는 환경 변수로만 |
| **APScheduler** | 주기 작업 | 별도 큐/워커 없이 앱 안에서 cron 작업 2개를 돌리기에 충분 |
| **Docker** | 배포 | 기존 팀 배포 흐름(Docker Hub 이미지) 유지 |
| **pytest + httpx** | 테스트 | `TestClient`로 실제 라우팅·검증·에러 핸들러까지 확인 |
| **ruff** | 린트 | 실수(F/E9)와 import 정렬·명백한 버그 패턴(B)까지. 줄 길이는 `ruff format`에 맡김(E501 미선택) |

임베딩 모델은 `text-embedding-ada-002`를 그대로 씁니다. 기존 카탈로그가 이 모델로
만들어져 있어, 모델을 바꾸면 **저장된 벡터와 호환되지 않습니다**(재색인이 필요).

---

## 5. 로컬 실행

### 준비물
- Python 3.10+
- OpenAI API 키 (분류/임베딩/생성에 필요)
- 알라딘 TTB 키 (도서 조회/베스트셀러)
- MySQL 접속 정보 (SSH 터널) — 추천·저장 기능을 쓸 때
- (선택) `chroma_db/` — 없으면 빈 컬렉션으로 시작하고 `/add-book`으로 채웁니다

```bash
git clone https://github.com/TeamAraBook/AraBook-AI-Server.git
cd AraBook-AI-Server

python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt      # 런타임 + 테스트 도구

cp .env.example .env                     # 값을 채워 넣기
uvicorn app.main:app --reload            # http://127.0.0.1:8000/docs · 데모 http://127.0.0.1:8000/demo
```

> `uvicorn main:app`도 계속 동작합니다(하위 호환 shim). 새 코드는 `app.main:app`을 씁니다.

### 테스트 · 정적 검사

```bash
pytest                                       # 559 passed
pytest --cov                                # app + eval + scripts, branch 포함 97%
pytest --cov=app                            # 앱 코드만: 99% (1333 statement 중 3줄 미커버)
ruff check .                                 # 린트
ruff format --check .                        # 포맷
mypy                                         # 정적 타입 검사 (app, eval, scripts — 오류 0)
```

- `pytest-cov`·`mypy`·타입 스텁은 `requirements-dev.txt`에 있습니다. 커버리지 범위
  (`source`, `branch`, `skip_covered`)와 mypy 설정은 `pyproject.toml`의
  `[tool.coverage]`·`[tool.mypy]`에 있으므로 인자 없이 실행해도 됩니다.
- `pytest --cov`는 앱뿐 아니라 오프라인 평가(`eval/`)와 운영 스크립트(`scripts/`)까지
  잰다. 2026-12-25 기준 `eval/`·`scripts/`만 96%, 세 범위 합계 97%다. 남은 미커버는 각 CLI의
  방어적 오류 분기(예: 존재하지 않는 Chroma 폴더, 스키마 검증 실패)와
  `--apply` 경로 일부다.
- `mypy`는 `app/`·`eval/`·`scripts/` 46개 파일을 검사하며 현재 오류 0이다. 스텁이 없는
  `sshtunnel`·`apscheduler`·`chromadb`는 `[tool.mypy.overrides]`에서 명시적으로 제외했다
  (검사 대상에서 빼는 것이지 오류를 가리는 것이 아니다).
- 테스트는 `asyncio.to_thread`로 넘긴 동기 I/O가 **실제로 다른 스레드에서 돌고 그동안
  이벤트 루프가 살아 있는지**까지 확인한다(`tests/test_async_offloading.py`).

테스트는 OpenAI·Chroma·MySQL·크롤링을 모두 가짜 객체로 대체하므로 **API 키도 DB도 필요 없습니다**
(`app.deps`의 `dependency_overrides` 사용). CI(`.github/workflows/tests.yml`)도 secrets 없이 돕니다.

### Docker

```bash
docker build -t arabookai .
docker run --env-file .env -p 8000:8000 -v $(pwd)/chroma_db:/app/chroma_db arabookai
```

`chroma_db/`는 git에 포함되지 않으므로, 컨테이너에서는 **볼륨으로 마운트**해 데이터를 유지합니다.
이미지에는 `HEALTHCHECK`가 붙어 `/health/live`를 30초마다 확인합니다(slim 이미지에 `curl`이 없어
파이썬 `urllib`로 확인). 접근 로그는 앱이 요청 ID·소요 시간과 함께 남기므로 uvicorn 접근 로그는 끕니다.

### 환경 변수

| 변수 | 필수 | 의미 |
|---|---|---|
| `OPENAI_API_KEY` | O | LLM 분류/생성·임베딩 |
| `OPENAI_CHAT_MODEL` | – | 기본 `gpt-4` |
| `OPENAI_EMBEDDING_MODEL` | – | 기본 `text-embedding-ada-002` (기존 벡터와 호환되는 값) |
| `OPENAI_TIMEOUT_SECONDS` | – | OpenAI 호출 타임아웃(초), 기본 `20`. 응답이 없을 때 워커가 묶이지 않게 함 |
| `OPENAI_MAX_RETRIES` | – | OpenAI 429/5xx 재시도 횟수, 기본 `2` |
| `ALADIN_TTBKEY` | O | 알라딘 도서 조회/베스트셀러 |
| `CHROMA_PERSIST_DIRECTORY` | – | 기본 `./chroma_db` |
| `CHROMA_COLLECTION_NAME` | – | 기본 `books` |
| `CATEGORIES_PATH` | – | 해시태그에서 제외할 표준 카테고리 목록, 기본 `categories.txt` |
| `HTTP_TIMEOUT_SECONDS` | – | 외부 HTTP 타임아웃, 기본 10 |
| `HTTP_RETRY_TOTAL` | – | 외부 GET 재시도 횟수, 기본 `2`. 429·500·502·503·504에서 지수 백오프(0.3s·0.6s). `0`이면 끔 |
| `SCHEDULER_ENABLED` | – | 기본 `true`. 워커가 2개 이상이면 `false`로 두고 한 곳에서만 켜기 |
| `LOG_LEVEL` | – | 기본 `INFO` |
| `RECOMMEND_POOL_SIZE` | – | 재정렬할 후보 수, 기본 `20` |
| `RECOMMEND_CATEGORY_WEIGHT` | – | 카테고리 일치율 가중치, 기본 `0.15` |
| `RECOMMEND_MMR_LAMBDA` | – | MMR lambda(1이면 다양성 항 끔), 기본 `0.85` |
| `RECOMMEND_EXCLUDE_RECENT_DAYS` | – | 최근 추천 이력을 후보에서 빼는 기간(일), 기본 `30`. `0`이면 제외 안 함 |
| `SSH_TUNNEL_HOST_ADDRESS` / `SSH_TUNNEL_HOST_PORT` | O(DB) | DB 접속용 SSH 점프 호스트 |
| `SSH_USERNAME` / `SSH_PRIVATE_KEY` | O(DB) | SSH 사용자/개인 키 경로 |
| `MYSQL_SERVER_HOST` | O(DB) | 터널 너머 MySQL 호스트 |
| `DB_USERNAME` / `DB_PASSWORD` / `DB_DATABASE_NAME` | O(DB) | MySQL 계정/스키마 |
| `DB_CONNECT_TIMEOUT_SECONDS` / `DB_READ_TIMEOUT_SECONDS` | – | DB 접속/읽기 타임아웃, 기본 `10` / `30`. DB가 응답하지 않을 때 무한 대기 방지 |

숫자·범위 환경 변수는 **시작 시점에 검증**합니다. `RECOMMEND_MMR_LAMBDA=1.5`나
`RECOMMEND_POOL_SIZE=abc`는 앱이 뜨지 않으면서 변수 이름을 알려 줍니다(기존에는 요청마다 500이거나
원인을 알 수 없는 `ValueError`였음). 빈 값(`VAR=`)은 "설정하지 않음"으로 보고 기본값을 씁니다.

---

## 6. 디렉터리 구조

```
.
├── app/
│   ├── main.py              # 앱 조립, lifespan(스케줄러), 라우터 등록
│   ├── deps.py              # 의존성 주입 (테스트에서 통째로 교체 가능)
│   ├── schemas.py           # 요청/응답 Pydantic 모델
│   ├── domain.py            # Book, BestSeller
│   ├── core/
│   │   ├── config.py        # 환경 변수 → Settings (시작 시점 검증)
│   │   ├── context.py       # 요청 ID contextvar
│   │   ├── errors.py        # 도메인 예외 + HTTP 매핑
│   │   ├── logging.py       # 로그 포맷 + 요청 ID 필터
│   │   └── middleware.py    # 요청 ID 부여 + 접근 로그
│   ├── routers/             # generate, classify, crawl, books, recommend, health, demo
│   └── services/
│       ├── aladin.py        # 알라딘 도서 API
│       ├── kyobo.py         # 교보문고 해시태그 수집
│       ├── classifier.py    # LLM 카테고리 분류 (프롬프트/파싱)
│       ├── llm.py           # OpenAI 텍스트 생성·임베딩
│       ├── database.py      # MySQL (SSH 터널)
│       ├── vector_store.py  # Chroma
│       ├── recommendation.py# 추천 로직 조합
│       ├── library.py       # 적재 파이프라인
│       └── scheduler.py     # 주기 작업
├── eval/                    # 추천 품질 오프라인 평가 (지표·하네스·리포트)
├── scripts/
│   ├── eval_recommend.py    # 평가 실행 CLI
│   ├── diversity_benchmark.py # Top-5 다양성·커버리지 실측 (30권, 정확도 아님)
│   ├── rerank_sweep.py      # category_weight×mmr_lambda 스윕 실측 (30권, 정확도 아님)
│   ├── export_labels.py     # MySQL 행동 로그 → eval/labels.json (라벨 추출)
│   ├── clean_catalog.py     # 카탈로그 메타데이터 점검·정규화 (기본 dry-run)
│   ├── catalog_stats.py     # 카탈로그 통계 (읽기 전용)
│   ├── catalog_diagnostics.py # 임베딩 공간 진단 (읽기 전용)
│   ├── crawl_bestsellers.py # YES24 베스트셀러 메타데이터 스냅샷 (순차·저속)
│   └── export_demo_data.py  # chroma_db + 스냅샷 → docs/data/books.json
├── docs/                    # GitHub Pages 소스이자 로컬 GET /demo 소스
│   ├── index.html           # 인터랙티브 웹 데모 (CSS·JS·재정렬 계산 포함, 외부 CDN 없음)
│   └── data/
│       ├── bestsellers_snapshot.json # YES24 베스트셀러 크롤링 스냅샷 (150권)
│       └── books.json       # 데모 데이터 (chroma_db 30권 + 베스트셀러 148권)
├── tests/                   # pytest 559개 (API 38, 서비스·추천 60여, 재정렬 33, 저장소 SQL 23,
│                            #  설정 15, LLM 13, 벡터 저장소 21, 적재·스케줄러 9,
│                            #  앱 조립 13, 관측성 20, 비동기 오프로딩 4, 엣지 23,
│                            #  평가 지표·하네스·카탈로그·리포트, 스크립트 CLI, 데모 경로·크롤링·데이터 내보내기)
├── categories.txt           # 표준 카테고리 사전 (해시태그 필터)
├── main.py                  # 하위 호환 shim (`uvicorn main:app`)
├── requirements.txt         # 런타임 직접 의존성
├── requirements-dev.txt     # + pytest/httpx/ruff/mypy/타입 스텁
├── requirements-lock.txt    # 과거 pip freeze (환경 재현용)
├── Dockerfile               # HEALTHCHECK 포함
├── pyproject.toml           # ruff·coverage·mypy 설정
└── .env.example
```

---

## 7. 추천 품질은 어떻게 검증하는가

"추천이 좋아졌다"를 말하려면 근거가 있어야 합니다. 이 저장소에는 **오프라인 평가 하네스**가
들어 있습니다. 자세한 설계는 [`eval/README.md`](eval/README.md), 실행 결과는
[`eval/results.md`](eval/results.md)에 있습니다.

### 지표와 선택 이유

| 지표 | 정의 | 왜 이 지표인가 |
|---|---|---|
| Recall@k | top-k 중 정답 비율 / 전체 정답 수 | 읽을 만한 책을 놓치지 않는가 |
| Precision@k | top-k 중 정답 비율 / k | 추천한 것이 얼마나 맞는가 |
| MRR | 첫 정답의 역순위 | 하루 1권 서비스라 **첫 순위**가 사용자 경험을 좌우 |
| nDCG@k | 등급 라벨 기반 순위 품질 | "매우 관련"을 위에 놓았는가 (등급 라벨이 있을 때) |
| Coverage@k | 모든 사용자의 top-k 합집합 / 카탈로그 | 특정 책만 반복 추천되는가 |
| 다양성 | top-k 서브카테고리 분포의 정규화 엔트로피 | 한 장르에 몰리는가 |

k는 1·3·5·10을 씁니다.

### 비교 대상 (이전 운영 + 개선 후보 3개)

| variant | 내용 | 상태 |
|---|---|---|
| `baseline_vector` | **이전** 운영 로직: 선호 텍스트 임베딩 → L2 최근접 | 비교 기준(과거) |
| `category_filter` | 선호 서브카테고리와 겹치는 책만 후보 → 벡터 정렬 | 가설 |
| `hybrid_category_boost` | `cosine + 0.15 × 카테고리 일치율` | 가설 |
| `production_hybrid` | **현재** 운영 로직: 코사인 + 카테고리 가중 + MMR 다양성 | 현행(운영 코드와 같은 함수) |

`production_hybrid`는 운영 코드(`app/services/reranking.py`)를 그대로 import해 순위를
만듭니다. 평가용으로 다시 구현하지 않았기 때문에, 오프라인 순위와 배포 순위가
같은 규칙임을 보장합니다.

`alpha=0.15`와 `lambda=0.85`는 평가셋으로 튜닝한 값이 아니라 **사전에 고정한 값**입니다. 평가셋으로
튜닝하면 그 평가셋에서만 좋아져 비교가 무의미해지기 때문에, 튜닝은 별도 dev split에서
해야 한다는 것을 코드와 리포트에 명시했습니다.

### 데이터를 어떻게 만들 것인가

라벨 형식은 [`eval/labels.schema.json`](eval/labels.schema.json)에 정의되어 있고, 예시는
[`eval/labels.example.json`](eval/labels.example.json)입니다.

```json
{
  "meta": { "format_version": 1, "label_source": "mysql-loans-2026-09..11" },
  "users": [
    { "member_id": 1001, "preferences": ["추리/스릴러"], "relevant_isbns": ["9791131963746"] }
  ]
}
```

실제 라벨은 MySQL의 양성 행동(대여·구매·좋아요·서재 추가)에서 만듭니다.
`python scripts/export_labels.py`가 이 일을 합니다(바로 아래 "라벨 만들기" 참고).
이때 **노출 편향**을 피해야 합니다. 추천으로 노출된 책만 정답으로 쓰면 "추천기가 추천한 책을
추천기가 맞혔다"는 순환이 되므로, 사용자가 스스로 찾아 읽은 책을 포함하는 방식으로
모으는 것을 원칙으로 했습니다. 스크립트의 `--exclude-recommended`가 노출 이력
(`daily_book_id_recommendations`)에 있는 책을 정답에서 빼는 역할을 합니다.

### 라벨 만들기 — `scripts/export_labels.py`

행동 테이블 이름·컬럼은 이 저장소에 없으므로 **인자로 받습니다**(잘못된 이름이면
조용히 0건이 아니라 SQL 오류로 바로 드러납니다).

```bash
python scripts/export_labels.py \
  --since 2026-09-01 --until 2026-12-01 \
  --action "table=rentals,member=member_id,book=book_id,time=rented_at,weight=2" \
  --action "table=book_likes,member=member_id,book=book_id,time=created_at,weight=1" \
  --exclude-recommended --out eval/labels.json
```

- `book=`은 `book_id`(→ `books` 조인), `isbn=`은 ISBN을 직접 든 컬럼입니다.
- 결과는 실행 시 `eval/labels.schema.json`으로 검증하고, 통과해야 파일을 씁니다.
- 사용자별 정답 수·카탈로그 밖 ISBN 제거 건수 같은 요약을 함께 출력합니다.
- `eval/labels.json`은 실제 사용자 데이터라 `.gitignore`에 넣었습니다(커밋 금지).

### 현재 상태: 정확도 지표는 미산출 (`eval/results.md`)

이 작업 환경에서는 운영 DB(`eval/labels.json`)에 접근할 수 없어 **라벨을 실제로
추출하지는 못했습니다.** 예시 라벨은 형식 예시(합성)이고, 하네스는
`label_source`가 `example`/`synthetic`이면 측정을 거부합니다(합성 수치가 커밋되는 것을
막기 위한 장치). 그래서 `eval/results.md`에는 사유와 함께 **"수치 미산출"**로 기록되어
있고, 표를 0으로 채우지 않았습니다. 추천 정확도(Recall·MRR·nDCG)는 여전히 측정되지
않았습니다 — 아래의 다양성·커버리지 실측은 그것과 다른 지표입니다.

측정은 다음 한 줄로 실행합니다.

```bash
python scripts/eval_recommend.py --labels eval/labels.json   # OPENAI_API_KEY 필요
```

### 지금 확인할 수 있는 사실 — 카탈로그 실측

측정은 못 해도, **무엇을 평가하려는지**는 셀 수 있습니다.
`python scripts/catalog_stats.py --db chroma_db` 실행 결과(2026-11-26, 읽기 전용):

| 항목 | 값 |
|---|---|
| 도서 수 | 30권 |
| 임베딩 차원 | 1536 (ada-002, 단위 벡터) |
| 대분류 라벨 | 8종 — 소설 12, 과학 7, 인문 3, `소설, 역사` 2, 자기계발 2, 시/에세이 2, `자기계발, 사회` 1, 역사 1 |
| 서브카테고리 라벨 | 32종 |
| 해시태그 | 113종 |
| 책당 평균 서브카테고리 | 2.1개 |

이 수치는 "정확도"가 아니라 **평가의 한계**를 보여줍니다. 30권은 Recall@10이 카탈로그의
1/3을 반환하는 크기라 지표가 쉽게 포화됩니다. 그래서 지표 구현은 합성 카탈로그로 단위
테스트(손 계산 값)해 두고, 실제 수치는 카탈로그가 수백 권 이상 쌓인 뒤 측정하는 것을
전제로 했습니다.

### 라벨 없이 지금 할 수 있는 점검 — 임베딩 공간 진단

정답 라벨이 없어도, 지금 저장된 벡터로 "카테고리가 벡터 공간에서 뭉쳐 있는가"는 볼 수
있습니다. `python scripts/catalog_diagnostics.py --db chroma_db` 실행 결과(2026-11-26):

| 항목 | 값 |
|---|---|
| 최근접 1권이 서브카테고리를 공유 | 17/30 (56.7%) |
| 같은 카테고리일 우연 기대값 | 14.7% |
| lift (관측 / 우연) | 3.85× |
| 상위 5권 중 하나라도 공유 | 26/30 (86.7%) |
| 최근접 이웃 유사도 (최소/중앙/최대) | 0.839 / 0.865 / 0.931 |

**이것은 정확도가 아닙니다.** 책 벡터에는 카테고리·해시태그가 이미 포함되어 있어
이웃이 같은 카테고리인 것은 부분적으로 당연하고, 실제 질의는 서브카테고리 이름만
임베딩한 짧은 문자열이라 조건이 다릅니다. 읽는 법은 두 가지입니다.

- 카테고리 신호가 벡터에 실려 있다(lift 3.85×) → 현재 임베딩 텍스트 구성이 완전히
  무의미하지는 않다는 근거.
- 최근접 이웃 유사도가 0.84~0.93에 몰려 있다 → ada-002에서 책끼리 유사도가 전반적으로
  높아 **순위 변별력이 크지 않을 수 있다**는 신호. 변별력은 라벨이 있는 평가에서 확인해야 합니다.
- 카테고리가 전혀 다른 최근접 이웃 13권은 `eval/catalog_diagnostics.md`에 ISBN과 함께 남겼습니다.

### 실측: Top-5의 다양성·커버리지 (정확도 아님, 2026-11-26)

라벨 없이도 **"두 순위 규칙이 만드는 목록이 30권 안에서 얼마나 퍼지는가"** 는 잴 수 있습니다.
`python scripts/diversity_benchmark.py`가 외부 API 호출 없이 `chroma_db`의 실제 임베딩으로
`baseline_vector`(이전 운영: L2 최근접)와 `production_hybrid`(현재 운영)의 Top-5를 비교합니다.
전체 리포트는 [`eval/diversity_benchmark.md`](eval/diversity_benchmark.md).

질의는 저장된 책 임베딩으로 만든 **대리 질의** 2종입니다.
`book`(책 1권 임베딩을 질의로, 그 책만 후보에서 제외, 30건)과
`category`(서브카테고리 책들의 평균 벡터, 13건).

| 질의 | variant | 고유 서브카테고리@5 | 정규화 엔트로피@5 | 커버리지@3 | 커버리지@5 |
|---|---|---|---|---|---|
| `book` (30건) | `baseline_vector` | 7.03 | 0.937 | 80.0% | 93.3% |
| `book` (30건) | `production_hybrid` | **7.83** | **0.954** | **100.0%** | **100.0%** |
| `category` (13건) | `baseline_vector` | 7.15 | 0.911 | 80.0% | 83.3% |
| `category` (13건) | `production_hybrid` | **7.69** | **0.917** | 80.0% | **90.0%** |

두 변형의 Top-5는 실제로 꽤 다릅니다(같은 책으로 겹치는 정도 평균 Jaccard 0.535(`book`)·0.696(`category`),
top-1 일치 46.7%·76.9%). 즉 재정렬이 1위도 자주 바꾸고, 2~5위는 더 많이 바꿉니다.

**이것도 정확도가 아닙니다.** 읽어야 할 것과 읽으면 안 될 것을 구분한 것입니다.

- 커버리지·고유 카테고리·엔트로피는 하이브리드(MMR)가 더 높습니다. 의도한 대로 "같은 카테고리 반복"이 줄었습니다.
- 그러나 k=3 엔트로피는 `book` 질의에서 0.950 → 0.939로 **조금 낮아졌습니다.** 이득이 단조롭지 않습니다.
- 목록 예시를 보면 하이브리드의 2~5위가 **관련도가 낮은 다른 장르로 건너뛰는 경우**가 있습니다
  (예: 추리/스릴러 질의 → 우주·노화 책). 다양성을 얻는 대신 관련도를 포기하는 trade-off이며,
  어느 쪽이 나은지는 라벨(`eval/labels.json`)이 있어야 판단할 수 있습니다.
- 30권·대리 질의·중복 제외 미적용 조건이라, 운영 성능 수치로 인용하면 안 됩니다.

### 라벨 없이 지금 할 수 있는 정비 — 카탈로그 정제

`python scripts/clean_catalog.py --db chroma_db`는 메타데이터 결함을 **고치기 전에**
무엇이 어떻게 바뀔지 보여 줍니다(기본 dry-run). 위 통계의 `소설, 역사` 같은 다중
대분류는 3권에서 나왔고, 첫 값만 남기는 것을 제안합니다.

```bash
python scripts/clean_catalog.py --db chroma_db                       # 리포트만
python scripts/clean_catalog.py --db chroma_db --apply --out-db chroma_db_clean
```

- 원본 `chroma_db/`는 읽기조차 임시 사본으로 한다(Chroma가 폴더를 열며 파일을 쓸 수 있음).
- `--apply`는 `--out-db` 사본에만 쓰고, 원본과 같은 경로면 거부한다. 교체는 사람이 한다.
- 설명·해시태그·서브카테고리가 비어 있는 책은 **고치지 않고 리포트에만** 남긴다(내용을
  지어낼 수 없으므로).

### 실측: 재정렬 파라미터 스윕 (정확도 아님, 2026-11-30)

`category_weight`(`0.15`)와 `mmr_lambda`(`0.85`)를 바꾸면 순위가 실제로 어떻게 달라지는지
`python scripts/rerank_sweep.py`로 쟀습니다. 운영과 **같은 함수**(`app/services/reranking.py`)로
순위를 만들고, `chroma_db`의 저장된 임베딩 30권만 씁니다(외부 API 없음, 임시 사본만 열고
원본 파일 md5 불변 확인). 전체 표: [`eval/rerank_sweep.md`](eval/rerank_sweep.md),
CSV: [`eval/rerank_sweep.csv`](eval/rerank_sweep.csv).

`book` 질의 30건 (책 1권 임베딩을 질의로, 자기 자신 제외):

| category_weight | mmr_lambda | 고유 서브카테고리@5 | 엔트로피@5 | 평균 코사인@5 | 카테고리 적중@5 | 커버리지@5 | 현재값 대비 Jaccard |
|---|---|---|---|---|---|---|---|
| 0.00 | 0.85 | 8.67 | 0.969 | 0.8538 | 22.0% | 83.3% | 0.607 |
| **0.15** | **0.85** | **7.83** | **0.954** | **0.8554** | **48.7%** | **100.0%** | **1.000** |
| 0.30 | 0.85 | 7.20 | 0.917 | 0.8515 | 59.3% | 100.0% | 0.787 |
| 0.15 | 1.00 | 6.00 | 0.912 | 0.8531 | 62.7% | 100.0% | 0.535 |
| 0.00 | 1.00 | 7.03 | 0.937 | 0.8610 | 37.3% | 93.3% | 0.535 |

`category` 질의 13건 (서브카테고리 소속 책들의 평균 임베딩):

| category_weight | mmr_lambda | 고유 서브카테고리@5 | 엔트로피@5 | 평균 코사인@5 | 카테고리 적중@5 | 커버리지@5 | 현재값 대비 Jaccard |
|---|---|---|---|---|---|---|---|
| 0.00 | 0.85 | 9.00 | 0.961 | 0.9132 | 32.3% | 76.7% | 0.647 |
| **0.15** | **0.85** | **7.69** | **0.917** | **0.9225** | **58.5%** | **90.0%** | **1.000** |
| 0.30 | 0.85 | 7.62 | 0.914 | 0.9224 | 60.0% | 93.3% | 0.974 |
| 0.15 | 1.00 | 6.92 | 0.887 | 0.9246 | 60.0% | 93.3% | 0.678 |

읽은 것 (전부 **상대 비교**이고 정확도가 아닙니다):

- **다양성 항은 실제로 순위를 바꿉니다.** 같은 가중치에서 `mmr_lambda` 0.85 → 1.00(다양성 끔)이면
  Top-5가 절반 가까이 달라집니다(Jaccard 0.535(`book`)·0.678(`category`)).
- **가중치를 끄면 코사인은 오르고 카테고리 적중은 내려갑니다.** `weight=0`에서 lambda를 1.0으로
  올리면 평균 코사인 0.8530 → 0.8610, 고유 서브카테고리 8.73 → 7.03(`book`).
- **현재값(0.15, 0.85)은 `weight=0.15` 안에서 평균 코사인이 가장 높은 행입니다**(0.8554).
  즉 이 카탈로그에서 다양성 단계는 임베딩 유사도를 거의 잃지 않고, 대신 카테고리 적중을
  48.7%↔62.7% 선에서 맞바꿉니다(lambda 1.0 대비).
- **가중치를 0.30으로 올리면** 카테고리 적중이 48.7% → 59.3%로 오르지만(구조적으로 오르는 값),
  고유 서브카테고리 7.83 → 7.20, 평균 코사인 0.8554 → 0.8515로 내려갑니다. 라벨이 없어
  이 맞바꿈이 이득인지 판단할 수 없습니다.
- **설정 공간이 거칩니다.** `weight=0.15`와 `0.30`이 lambda ≥ 0.95에서, `weight=0`이 lambda
  0.6과 0.75에서 **완전히 같은** 순위를 냅니다. 중복 억제가 관련도 차이보다 항상 크기 때문입니다.
- `category_hit`는 `category_weight`가 커지면 구조적으로 올라가는 지표라, 이 값만으로 가중치를
  고르면 순환 논리입니다(리포트에도 그렇게 적었습니다).
- **기본값은 바꾸지 않았습니다.** 이 스윕은 진단이고, 값을 바꾸려면 라벨 평가가 먼저입니다.

### 재정렬 가중치는 검증된 값이 아니다

`RECOMMEND_CATEGORY_WEIGHT`(`0.15`)와 `RECOMMEND_MMR_LAMBDA`(`0.85`)는 진단 결과
(유사도 압축)를 근거로 **사전에 고른 값**입니다. 단위 테스트는 "가중치가 순위를
바꾸는가"를 고정 픽스처로 확인하지만, "이 값이 0.3보다 낫다"는 것은 라벨이 있어야
말할 수 있습니다. 그래서 README 어디에도 정확도 개선 수치를 쓰지 않았습니다.

### 한계와 다음 실험

1. **실제 라벨 없음** → 수치 없음. 라벨 추출 스크립트(`scripts/export_labels.py`)는 준비됐고,
   운영 DB에 붙여 실행하는 것이 바로 다음 작업입니다.
2. 카탈로그 30권 → 지표 포화·분산 큼. 사용자 수십 명으로는 변형 간 차이를 주장할 수 없음.
3. 라벨이 이진(관련/비관련)이라 만족도(별점·완독)를 담지 못함.
4. 오프라인 지표와 온라인 지표(클릭·대여 전환)는 다를 수 있음 → 마지막에 A/B로 확인.
5. 콜드 스타트(선호 카테고리 없는 회원)는 평가에서 제외됨.
6. `/recommendations`로 top-k가 열렸지만 앱(Spring)은 아직 1권만 쓰므로, 온라인 지표는
   당분간 1권 기준입니다. 오프라인 Recall@k는 라벨이 생기면 바로 계산됩니다.

다음 순서: ① 라벨 추출 실행 → ② dev/test split에서 alpha·lambda 튜닝 → ③ 사용자 단위 부트스트랩으로
신뢰구간 → ④ 카탈로그 확장 후 `category_filter`의 Recall 상한 문제 재검토 → ⑤ 온라인 A/B.

---

## 8. 트러블슈팅 · 알려진 한계

실제로 겪었거나 코드에서 확인한 문제들입니다.

### 해결한 것

| 문제 | 원인 | 조치 |
|---|---|---|
| 대분류 필드에 `소설, 역사`처럼 값이 2개 | 모델이 대분류를 2개 반환해도 첫 번째만 쓰도록 파싱하지 않음 | `CategoryClassifier.parse`에서 첫 대분류만 채택 + `scripts/clean_catalog.py`로 기존 3권 점검·정규화(사본에 적용, 원본 불변) |
| 이미 있는 책을 다시 저장하면 매핑이 `book_id=0` | `ON DUPLICATE KEY UPDATE` 뒤 `lastrowid`가 0인데 이를 book_id로 사용 | 저장 후 ISBN으로 `book_id` 재조회 (해시태그도 동일하게 수정) |
| 알라딘 조회가 실패하면 베스트셀러 테이블이 비워짐 | 실패를 빈 목록으로 바꿔 `DELETE`만 수행 | 빈 목록이면 갱신을 건너뛰고 작업을 실패로 종료 |
| 새 환경에서 서버가 바로 죽음 | `get_collection`은 컬렉션이 없으면 예외 | `get_or_create_collection`으로 변경 |
| 워커를 늘리면 스케줄러가 중복 실행 | lifespan에서 무조건 스케줄러 시작 | `SCHEDULER_ENABLED` 스위치 + `max_instances=1`/`coalesce` |
| 에러 응답에 내부 문자열(접속 정보 등) 노출 | 모든 핸들러가 `except Exception as e: HTTPException(500, str(e))` | 도메인 예외로 분류, 5xx는 일반 메시지만 응답하고 상세는 로그로 |
| OpenAI v0.x API 사용 | `openai.ChatCompletion.create` | `AsyncOpenAI` + `chat.completions.create` (모델·토큰 기본값 유지) |
| async 핸들러가 동기 호출로 이벤트 루프를 막음 | 크롤링/DB/Chroma를 그대로 호출 | `asyncio.to_thread`로 오프로드 (임베딩은 async) |
| 월간 베스트셀러 갱신이 마지막 단계에서 항상 실패 | 동기 `BookRepository.insert_best_sellers`를 `await` (`await None` → `TypeError`) | `asyncio.to_thread`로 호출. 회귀 테스트로 고정 |
| API 키가 없을 때 502(업스트림 실패)로 보고 | `except Exception`이 설정 오류(`ConfigurationError`)까지 감쌈 | 설정 오류는 그대로 올려 500 + 원인 메시지 |
| OpenAI 호출이 600초(SDK 기본) 동안 워커를 묶음 | 타임아웃 미지정 | `OPENAI_TIMEOUT_SECONDS`(기본 20)·`OPENAI_MAX_RETRIES`(기본 2)로 제한 |
| 알라딘·교보의 일시적 429/5xx에서 그 요청이 그냥 실패 | 재시도 없음 | `app/services/http.py`의 `Retry`(GET만, 지수 백오프, `HTTP_RETRY_TOTAL`)를 두 클라이언트에 적용 |
| DB가 응답하지 않으면 핸들러가 무한 대기 | `pymysql.connect` 타임아웃 미지정 | `DB_CONNECT_TIMEOUT_SECONDS`(10)/`DB_READ_TIMEOUT_SECONDS`(30)를 접속·읽기·쓰기에 전달 |
| 요청별 로그가 없어 500의 출처를 알 수 없음 | 접근 로그·요청 ID 없음 | 요청 ID 미들웨어 + 모든 로그 줄에 `[req=...]`, 응답 헤더 `X-Request-ID` |
| readiness 확인 수단이 없음 | `/health`만 존재 | `/health/live`(의존성 미확인) + `/health/ready`(벡터 저장소 확인, 실패 시 503) |

### 남아 있는 한계

- **Spring 서버는 여전히 1권만 받습니다.** `/recommend`가 그 응답을 유지하므로, 앱 화면과
  온라인 지표는 당분간 1권 기준입니다. 순위 목록은 `/recommendations`로 열어 두었지만,
  Spring 쪽에서 옮겨 타기 전까지는 실제 효과가 없습니다.
- **다양성 항은 1권 응답에서는 드러나지 않습니다.** MMR은 2순위 이하의 순서를 바꾸므로,
  효과가 나타나는 곳은 `/recommendations`와 평가 하네스입니다.
- **재정렬 가중치가 실측으로 검증되지 않았습니다**(0.15, 0.85는 사전 고정값).
  다양성·커버리지는 쟀지만(`eval/diversity_benchmark.md`) 정확도는 아니므로, 라벨이
  생기면 dev split에서 튜닝해야 합니다.
- **중복 제외는 추천 이력만 봅니다.** 읽은 책(대여·서재)은 이 저장소가 테이블을 모르므로
  반영하지 않았습니다. 또 후보가 모두 제외되면 제외를 푸는 정책이라, 카탈로그가 작을 때는
  같은 책이 다시 나올 수 있습니다(응답의 `exclusion_relaxed`로 구분 가능).
- **우선순위 제외가 아닌 하드 필터**입니다. 제외로 후보가 줄면 다양성·관련도 상한도 줄어듭니다.
  `RECOMMEND_POOL_SIZE`(20)를 키우지 않으면 제외가 많을 때 고를 책이 줄어듭니다.
- **콜드 스타트**: 선호 카테고리가 없으면 추천 대신 안내 메시지를 반환합니다.
- **카탈로그가 작습니다**(실측 30권). 추천 품질의 상한이 카탈로그 크기에 묶입니다.
  데모용으로 YES24 베스트셀러 148권을 크롤링했지만(`docs/data/bestsellers_snapshot.json`) OpenAI 키 없이
  임베딩할 수 없어 `chroma_db`·MySQL에는 넣지 않았습니다. 데모의 확장 모드는 로컬 TF-IDF 코사인과
  규칙 기반 카테고리 태그를 쓰며, 임베딩 모드와 척도가 달라 모드를 분리했습니다.
- **임베딩 모델이 오래됨**(ada-002). 교체하려면 전체 재색인이 필요합니다.
- **해시태그 수집이 교보문고 HTML 구조에 의존**합니다(`a.tag` 선택자). 사이트 개편 시
  깨질 수 있어, 실패해도 분류는 계속되도록 처리했지만 근본적으로는 취약합니다.
- **재시도는 GET만입니다.** 알라딘·교보 조회(`GET`)는 429/5xx에서 최대 `HTTP_RETRY_TOTAL`회(기본 2)
  다시 시도하지만, 사이트 구조 변경이나 차단(403)에는 대응하지 못합니다.
- **Chroma 호출에는 타임아웃이 없습니다.** MySQL은 접속/읽기 타임아웃(기본 10/30초)이 있고
  OpenAI도 20초 상한이 있지만, Chroma는 로컬 파일이라 드라이버에 타임아웃 옵션이 없습니다.
- **readiness는 벡터 저장소만 필수로 봅니다.** DB가 죽어도 `ready`로 남습니다(의도). DB까지
  필수로 보려면 배포 환경의 판단이 필요합니다.
- **카탈로그 질의 30권에서 재정렬 스윕의 `cat_hit`·`mean_sim`은 대리 지표입니다.**
  `category_weight`를 올리면 `cat_hit`는 구조적으로 올라가므로, 값 선택 근거로 쓸 수 없습니다.
- **DB 접속마다 SSH 터널을 엽니다.** 호출량이 늘면 병목이 됩니다(커넥션 풀/단일 터널
  재사용이 다음 개선).
- **회원별 추천에 DB 조회가 하나 늘었습니다**(최근 추천 이력). 스케줄러는 회원마다
  터널을 여는 구조라, 회원 수가 많아지면 이 조회도 함께 비용이 됩니다.
- **API 인증이 없습니다.** 내부망에서 Spring 서버만 호출한다는 전제입니다. 외부 노출 시
  인증이 필요합니다.
- **스케줄러 중복 실행은 설정으로 회피**하는 수준입니다. 여러 인스턴스 환경에서는
  DB advisory lock 같은 장치가 필요합니다.

### 다음에 하면 좋은 것

1. Spring 서버를 `/recommendations`로 옮겨 앱에 top-k를 보여주고, 노출·클릭을 로그로 남기기
2. 운영 DB에서 `scripts/export_labels.py` 실행 → dev/test split에서 alpha·lambda 튜닝 → 온라인 A/B
3. 읽은 책(대여·서재 테이블)까지 제외 대상에 포함
4. 카탈로그 확장(베스트셀러·신간 자동 적재 범위 넓히기)
5. 외부 호출 재시도/백오프, DB 커넥션 풀
6. 임베딩 모델 교체 + 재색인 마이그레이션
7. 카탈로그 확장 후 `scripts/rerank_sweep.py`를 다시 돌려 파라미터 민감도 재확인
