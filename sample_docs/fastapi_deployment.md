# FastAPI Deployment Checklist

Run FastAPI behind a production ASGI server such as Uvicorn with managed worker processes or Gunicorn using Uvicorn workers.

Always expose a lightweight `/health` endpoint for readiness probes and keep database connections pooled through lifespan hooks.

Configure explicit CORS origins, request timeouts, and structured JSON logging before exposing the API publicly.
