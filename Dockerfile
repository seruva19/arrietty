FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg git ca-certificates && \
    rm -rf /var/lib/apt/lists/* && \
    useradd -m -u 10001 arrietty

WORKDIR /app
COPY --chown=10001:10001 . /app

RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip wheel --no-deps --wheel-dir /tmp/dist . && \
    python -m pip install --no-cache-dir /tmp/dist/arrietty-*.whl && \
    rm -rf /tmp/dist

EXPOSE 8765

USER arrietty

# Defaults to container loopback with a random per-session access token printed
# on startup (or pass -e ARRIETTY_SERVER_TOKEN=<secret>).
# For host loopback publishing on Docker bridges, explicitly opt in at runtime with:
#   docker run --rm -e ARRIETTY_ALLOW_CONTAINER_BRIDGE=1 -p 127.0.0.1:8765:8765 arrietty \
#     arrietty serve --host 0.0.0.0 --port 8765
# Never publish without the 127.0.0.1: prefix — keep the server loopback-only and keep the token private.
CMD ["arrietty", "serve", "--host", "127.0.0.1", "--port", "8765"]
