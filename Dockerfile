# syntax=docker/dockerfile:1
# PhAIL policy image (amd64). No network at run time: every weight/package is
# baked in. The server starts with no arguments on port 8000.
FROM python:3.12-slim-bookworm
LABEL org.opencontainers.image.source="https://github.com/ToniAdreal/phail-policy"
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py .
EXPOSE 8000
CMD ["python", "server.py"]
