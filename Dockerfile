# Live prototype: planner + co-pilot + web app, served from a pseudonymised demo bundle.
# Build the bundle on the machine that has the data first:  make export-demo
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY deploy/requirements.txt deploy/requirements.txt
RUN pip install --no-cache-dir -r deploy/requirements.txt
COPY configs configs
COPY src src
COPY deploy/bundle deploy/bundle
ENV PYTHONPATH=/app/src SIR_BUNDLE=/app/deploy/bundle SIR_MAX_USD_TOTAL=2 PORT=7860
# no root at runtime
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 7860
CMD ["sh", "-c", "uvicorn sir.api.app:app --host 0.0.0.0 --port ${PORT}"]
