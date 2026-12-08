"""LLM pieces built with LangChain: model factory and the product-match judge."""

import hashlib
import json
import sqlite3
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, model_validator


class MatchDecision(BaseModel):
    """Checklist for "is listing A the same product as listing B?". The verdict is computed from the checks,
    so the model cannot say "same" while its own checks say otherwise."""

    same_brand: bool = Field(description="Both listings are from the same brand/manufacturer.")
    same_exact_model: bool = Field(
        description="Same exact model INCLUDING any version word or suffix (e.g. G, Pro, Plus, Timer, Gravimetric, "
                    "Maverick, Mini vs Mini G). If one listing has a version word the other lacks, this is false.")
    same_size: bool = Field(
        description="Same size / capacity / weight / pack count (e.g. 12oz vs 5lb, 0.4L vs 1.2L, 2-group vs 3-group). "
                    "False if the sizes differ or if a listing is clearly a different size.")
    both_new: bool = Field(description="Neither listing is used, open-box, refurbished or demo.")
    is_main_product: bool = Field(description="Both are the product itself, not accessories, spare parts or bundles.")
    same_product: bool = Field(default=False, description="Filled in automatically from the checks above.")
    confidence: float = Field(ge=0, le=1, description="0..1 how sure you are")
    reason: str = Field(description="One short sentence; name the check that failed if the answer is no")

    @model_validator(mode="after")
    def _verdict_from_checks(self):
        self.same_product = all((self.same_brand, self.same_exact_model, self.same_size,
                                 self.both_new, self.is_main_product))
        return self


PROMPT_VERSION = "v3"  # bump when the prompt changes so old cached decisions are not reused

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You compare e-commerce listings from different stores so that their PRICES can be compared fairly. "
     "Answer each check separately and strictly. When unsure about a check, answer false. "
     "Different colours or finishes of the same model are fine. A version word that appears in only one "
     "title (G, Pro, Plus, Timer, Gravimetric, Maverick, Short Hopper...) normally means a different model. "
     "Prices differ between stores and are not evidence by themselves."),
    ("human",
     "Listing A ({store_a}): {title_a}\nBrand: {vendor_a}\nType: {type_a}\nVariants: {variants_a}\nPrice: {price_a}\n\n"
     "Listing B ({store_b}): {title_b}\nBrand: {vendor_b}\nType: {type_b}\nVariants: {variants_b}\nPrice: {price_b}"),
])


def make_model(model: str, base_url: str | None = None, temperature: float = 0) -> BaseChatModel:
    from langchain_openai import ChatOpenAI  # imported lazily so tests run without the package configured

    kwargs = {"model": model, "temperature": temperature}
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def _vars(a: dict, b: dict) -> dict:
    return {
        "store_a": a["store"], "title_a": a["title"], "vendor_a": a["vendor"] or "-",
        "type_a": a["product_type"] or "-", "variants_a": a["variants"] or "-", "price_a": a["price"],
        "store_b": b["store"], "title_b": b["title"], "vendor_b": b["vendor"] or "-",
        "type_b": b["product_type"] or "-", "variants_b": b["variants"] or "-", "price_b": b["price"],
    }


class MatchJudge:
    """Asks the LLM about a pair, caching answers in SQLite so re-runs cost nothing."""

    def __init__(self, model: BaseChatModel, cache_path: Path, model_name: str = "model"):
        self.chain = PROMPT | model.with_structured_output(MatchDecision)
        self.model_name = model_name
        self.db = sqlite3.connect(cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS decisions (key TEXT PRIMARY KEY, json TEXT)")
        self.calls = 0
        self.cache_hits = 0

    def _key(self, a: dict, b: dict) -> str:
        fields = ("title", "vendor", "product_type", "variants")
        pair = sorted([[a[f] for f in fields], [b[f] for f in fields]])
        return hashlib.sha256(json.dumps([PROMPT_VERSION, self.model_name, pair]).encode()).hexdigest()

    def judge(self, a: dict, b: dict) -> MatchDecision:
        key = self._key(a, b)
        row = self.db.execute("SELECT json FROM decisions WHERE key=?", (key,)).fetchone()
        if row:
            self.cache_hits += 1
            return MatchDecision.model_validate_json(row[0])
        decision = self.chain.invoke(_vars(a, b))
        self.calls += 1
        self.db.execute("INSERT OR REPLACE INTO decisions VALUES (?, ?)", (key, decision.model_dump_json()))
        self.db.commit()
        return decision
