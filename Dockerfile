# 1. 베이스 이미지 설정
FROM python:3.10-slim

# 2. 파이썬 런타임 설정 (로그 즉시 출력, .pyc 미생성)
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 3. 작업 디렉토리 설정
WORKDIR /app

# 4. 필요한 의존성 파일 복사 및 설치
COPY requirements.txt .
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsm6 libxext6 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir -r requirements.txt

# 5. 애플리케이션 소스 복사
COPY . .

# 6. FastAPI 앱 실행 (기존 `main:app`도 shim으로 계속 동작한다)
#    접근 로그는 앱 미들웨어가 요청 ID·소요 시간과 함께 남기므로 uvicorn 쪽은 끈다.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

# 7. 컨테이너 상태 확인 (slim 이미지에는 curl이 없어 파이썬으로 확인한다)
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=2).status == 200 else 1)"
