from fastapi import FastAPI

app = FastAPI(title="tgstation-agent")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
