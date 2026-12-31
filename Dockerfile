# Serves the API only. Training runs outside the image, because it needs the data.
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PATH=/app/.venv/bin:$PATH

# Dependencies change less often than the code, so they get their own layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src src
COPY configs configs
RUN uv sync --locked --no-dev --no-editable && useradd --create-home scorer
USER scorer

EXPOSE 8000
CMD ["uvicorn", "--factory", "batibank_scoring.api:from_environment", "--host", "0.0.0.0"]
