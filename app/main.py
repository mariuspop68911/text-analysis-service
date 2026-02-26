from __future__ import annotations

from fastapi import FastAPI

from app.models import CorefRequest, CorefResponse, MentionsRequest, MentionsResponse
from app.nlp_service import NlpService

app = FastAPI(title="Text Analysis Sidecar", version="0.1.0")
nlp_service = NlpService(model_name="en_core_web_sm")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/mentions", response_model=MentionsResponse)
def extract_mentions(request: MentionsRequest) -> MentionsResponse:
    mentions = nlp_service.extract_mentions(request.chunks)
    return MentionsResponse(mentions=mentions)


@app.post("/coref", response_model=CorefResponse)
def run_coref(request: CorefRequest) -> CorefResponse:
    clusters = nlp_service.cluster_coref(request.chunks, request.mentions)
    return CorefResponse(clusters=clusters)

