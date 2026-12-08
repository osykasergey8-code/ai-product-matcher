"""FastAPI service so n8n (or anything else) can trigger runs and ask questions over HTTP."""

import json
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import pipeline
from .agent import ask, load_latest
from .config import load_settings
from .llm import make_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = FastAPI(title="AI Product Matcher")


class Question(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/run")
def run():
    s = load_settings()
    info = pipeline.run(s)
    lines = [f"AI Product Matcher: {info['matched_groups']} products matched across {len(info['stores'])} stores."]
    for t in info.get("top_gaps", [])[:3]:
        lines.append(f"- {t['product']}: {t['gap_pct']}% gap, cheapest at {t['cheapest_store']} ({t['min_price']})")
    info["message"] = "\n".join(lines)
    return info


@app.get("/summary")
def last_summary():
    s = load_settings()
    path = s.output_dir / "latest_summary.json"
    if not path.exists():
        raise HTTPException(404, "No run yet")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/ask")
def ask_endpoint(q: Question):
    s = load_settings()
    answer = ask(q.question, load_latest(s.output_dir), make_model(s.model, s.base_url))
    return {"question": q.question, "answer": answer}
