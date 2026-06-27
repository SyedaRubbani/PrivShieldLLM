    # ── Prometheus scrape endpoint ─────────────────────────────────────────
    @app.get("/metrics", include_in_schema=False)
    async def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ── Root endpoint ──────────────────────────────────────────────────────
    @app.get("/", tags=["root"])
    async def root():
        return {
            "service": "PrivShieldLLM",
            "status": "running",
            "version": "1.0.0",
            "health": "/health",
            "ready": "/ready",
            "docs": "/docs",
            "redoc": "/redoc",
        }

    # ── Routers ────────────────────────────────────────────────────────────
    app.include_router(health.router, tags=["health"])
    app.include_router(analyze.router, prefix="/api/v1", tags=["analysis"])
    app.include_router(intelligence.router, prefix="/api/v1", tags=["intelligence"])
    app.include_router(federation.router, prefix="/api/v1", tags=["federation"])

    return app


app = create_app()