"""Offline tests: synthetic listings + fake LLMs. No network, no API key needed."""

import json

import pandas as pd
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from openpyxl import load_workbook

from apm import pipeline
from apm.agent import ask, build_tools
from apm.config import Settings
from apm.llm import MatchDecision, MatchJudge
from apm.matcher import build_groups, filter_products, find_candidates, resolve_groups, verify
from apm.report import comparison_table
from apm.scraper import normalize_product


def item(store, pid, title, vendor, price, available=True):
    return {"store": store, "product_id": pid, "title": title, "vendor": vendor, "product_type": "Grinder",
            "variants": "", "price": price, "available": available, "url": f"https://{store}/products/{pid}"}


PRODUCTS = [
    item("A", "1", "Ode Brew Grinder Gen 2", "Fellow", 345.0),
    item("A", "2", "Stagg EKG Electric Kettle", "Fellow", 195.0),
    item("A", "3", "V60 Dripper 02 Ceramic", "Hario", 30.0),
    item("B", "10", "Fellow Ode Gen 2 Coffee Grinder - Matte Black", "Fellow", 299.0),
    item("B", "11", "Fellow Stagg EKG Pour-Over Kettle", "Fellow", 195.0),
    item("B", "12", "Stagg EKG Kettle Replacement Lid", "Fellow", 15.0),
    item("C", "20", "Ode Grinder Gen2 by Fellow", "Fellow", 329.0, available=False),
]


def decision(same=True, conf=0.95, reason="rule", **over):
    checks = dict(same_brand=True, same_exact_model=True, same_size=True, both_new=True, is_main_product=True)
    if not same:
        checks["same_exact_model"] = False
    checks.update(over)
    return MatchDecision(confidence=conf, reason=reason, **checks)


class RuleJudge:
    """Stands in for the LLM: same product when both titles share a model keyword and it is not a spare part."""
    calls = 0
    cache_hits = 0

    def judge(self, a, b):
        self.calls += 1
        ta, tb = a["title"].lower(), b["title"].lower()
        spare = "lid" in ta or "lid" in tb
        same = not spare and any(k in ta and k in tb for k in ("ode", "stagg", "v60"))
        return decision(same, 0.95 if same else 0.9)


def test_normalize_skips_zero_price_and_builds_url():
    p = {"id": 5, "title": "Gift", "handle": "gift", "variants": [{"price": "0.00", "available": True}]}
    assert normalize_product("S", "https://s.com/", p) is None
    p["variants"] = [{"price": "12.50", "available": False, "title": "Red"}, {"price": "10", "available": True, "title": "Blue"}]
    out = normalize_product("S", "https://s.com/", p)
    assert out["price"] == 10.0 and out["available"] and out["url"] == "https://s.com/products/gift"
    assert out["variants"] == "Blue, Red"


def test_candidates_only_across_stores():
    pairs = find_candidates(PRODUCTS, top_k=3, min_score=50)
    assert pairs and all(a["store"] != b["store"] for a, b, _ in pairs)
    assert pairs == sorted(pairs, key=lambda t: t[2], reverse=True)


def test_verify_rejects_spare_part_and_groups_three_stores():
    pairs = find_candidates(PRODUCTS, top_k=3, min_score=50)
    matches = verify(pairs, RuleJudge(), max_checks=100, min_confidence=0.7)
    titles = {(m["a"]["title"], m["b"]["title"]) for m in matches}
    assert not any("Lid" in a or "Lid" in b for a, b in titles)

    groups = build_groups(matches)
    ode = next(g for g in groups if any("Ode" in p["title"] for p in g))
    assert {p["store"] for p in ode} == {"A", "B", "C"}
    assert ode[0]["store"] == "B" and ode[0]["price"] == 299.0  # sorted cheapest first

    df = comparison_table(groups)
    row = df[df["product"].str.contains("Ode")].iloc[0]
    assert row["cheapest_store"] == "B" and row["most_expensive_store"] == "A"
    assert row["gap_pct"] == round((345 - 299) / 299 * 100, 1)


def test_verify_survives_llm_errors():
    class Broken:
        calls = cache_hits = 0
        def judge(self, a, b):
            raise RuntimeError("quota")
    assert verify(find_candidates(PRODUCTS), Broken(), 10, 0.7) == []


def test_match_judge_caches_decisions(tmp_path):
    class FakeStructured(GenericFakeChatModel):
        def with_structured_output(self, schema, **kw):
            from langchain_core.runnables import RunnableLambda
            return RunnableLambda(lambda _: decision(True, 0.8, "x"))

    judge = MatchJudge(FakeStructured(messages=iter([])), tmp_path / "c.sqlite", "m")
    a, b = PRODUCTS[0], PRODUCTS[3]
    assert judge.judge(a, b).same_product and judge.judge(b, a).same_product  # order-independent key
    assert judge.calls == 1 and judge.cache_hits == 1


def test_pipeline_writes_excel_and_summary(tmp_path, monkeypatch):
    s = Settings(stores=[], min_fuzzy_score=50, output_dir=tmp_path, model="fake")
    monkeypatch.setattr(pipeline, "MatchJudge", lambda *a, **k: RuleJudge())
    info = pipeline.run(s, products=PRODUCTS, model=object())
    assert info["matched_groups"] >= 2
    wb = load_workbook(info["excel_report"])
    assert wb.sheetnames == ["Summary", "Price Comparison", "AI Match Log"]
    saved = json.loads((tmp_path / "latest_summary.json").read_text())
    assert saved["cheapest_count_by_store"]


def test_agent_calls_tool_and_answers():
    pairs = find_candidates(PRODUCTS, min_score=50)
    df = comparison_table(build_groups(verify(pairs, RuleJudge(), 100, 0.7)))

    class ToolFake(GenericFakeChatModel):
        def bind_tools(self, tools, **kw):
            return self

    model = ToolFake(messages=iter([
        AIMessage(content="", tool_calls=[{"name": "store_vs_store", "args": {"store_a": "A", "store_b": "B"}, "id": "t1"}]),
        AIMessage(content="B is cheaper."),
    ]))
    assert ask("Who is cheaper, A or B?", df, model) == "B is cheaper."

    tools = {t.name: t for t in build_tools(df)}
    out = tools["store_vs_store"].invoke({"store_a": "A", "store_b": "B"})
    assert "B cheaper on 1" in out
    assert "Unknown store" in tools["store_vs_store"].invoke({"store_a": "A", "store_b": "Z"})
    assert "No matched product" in tools["search_product"].invoke({"query": "espresso"})
    assert tools["overview"].invoke({}).startswith(f"{len(df)} matched")


def test_tools_handle_empty_data():
    tools = {t.name: t for t in build_tools(pd.DataFrame())}
    assert "No matched products" in tools["overview"].invoke({})


def test_filter_drops_used_and_open_box_but_keeps_normal_titles():
    items = [
        item("A", "1", "OPEN BOX Eureka Atom 75 Espresso Grinder", "Eureka", 949.0),
        item("A", "2", "Eureka Atom 75 Espresso Grinder", "Eureka", 1671.0),
        item("A", "3", "Rocket Faustino 3.1 Grinder (Copper) - Used", "Rocket", 915.0),
        item("A", "4", "Unused Parts Organizer", "X", 5.0),  # 'unused' must not match 'used'
    ]
    kept, dropped = filter_products(items, ["open box", "used", "refurbished"])
    assert [p["product_id"] for p in kept] == ["2", "4"] and dropped == 2
    assert filter_products(items, []) == (items, 0)


def test_cache_key_changes_with_prompt_version(tmp_path, monkeypatch):
    from apm import llm
    class F(GenericFakeChatModel):
        def with_structured_output(self, schema, **kw):
            from langchain_core.runnables import RunnableLambda
            return RunnableLambda(lambda _: decision(True, 0.8, "x"))
    j = MatchJudge(F(messages=iter([])), tmp_path / "c.sqlite", "m")
    k1 = j._key(PRODUCTS[0], PRODUCTS[3])
    monkeypatch.setattr(llm, "PROMPT_VERSION", "v999")
    assert j._key(PRODUCTS[0], PRODUCTS[3]) != k1


def test_verdict_is_computed_from_checks():
    assert decision().same_product is True
    assert decision(same_size=False).same_product is False          # 12oz vs 5lb
    assert decision(same_exact_model=False).same_product is False   # Mini vs Mini G
    assert decision(both_new=False).same_product is False           # open box vs new
    assert decision(is_main_product=False).same_product is False    # spare part
    # the model cannot override its own failed check
    d = MatchDecision(same_brand=True, same_exact_model=True, same_size=False, both_new=True,
                      is_main_product=True, same_product=True, confidence=0.99, reason="x")
    assert d.same_product is False


def test_resolve_groups_skips_chained_but_inconsistent_group():
    a = item("A", "1", "Mazzer Mini G Grinder", "Mazzer", 1795.0)
    b = item("B", "2", "Mazzer Mini G Grinder", "Mazzer", 1795.0)
    c = item("C", "3", "Mazzer Mini Grinder", "Mazzer", 1295.0)
    matches = [{"a": a, "b": b, "fuzzy": 99, "confidence": 0.9, "reason": ""},
               {"a": b, "b": c, "fuzzy": 90, "confidence": 0.9, "reason": ""}]

    class Strict:
        calls = cache_hits = 0
        def judge(self, x, y):  # A vs C must be rejected: "G" vs no "G"
            return decision(same_exact_model=("G" in x["title"].split()) == ("G" in y["title"].split()))

    groups, skipped = resolve_groups(matches, Strict(), 0.7)
    assert groups == [] and skipped == 1

    class Lenient:
        calls = cache_hits = 0
        def judge(self, x, y):
            return decision()

    groups, skipped = resolve_groups(matches, Lenient(), 0.7)
    assert skipped == 0 and len(groups) == 1 and len(groups[0]) == 3


def test_equal_prices_are_a_tie_not_a_cheapest_store():
    a = item("A", "1", "Breville Oracle", "Breville", 2999.95)
    b = item("B", "2", "Breville Oracle", "Breville", 2999.95)
    c = item("A", "3", "Rocket Giotto", "Rocket", 2500.0)
    d = item("B", "4", "Rocket Giotto", "Rocket", 2750.0)
    df = comparison_table([[a, b], [c, d]])
    tie = df[df["product"] == "Breville Oracle"].iloc[0]
    assert tie["cheapest_store"] == "tie (same price)" and tie["gap_pct"] == 0
    assert df[df["product"] == "Rocket Giotto"].iloc[0]["cheapest_store"] == "A"


def test_verify_stops_at_once_on_bad_api_key():
    import pytest

    class AuthenticationError(Exception):
        status_code = 401

    class BadKey:
        calls = cache_hits = 0
        def judge(self, a, b):
            self.calls += 1
            raise AuthenticationError("Incorrect API key provided")

    j = BadKey()
    with pytest.raises(RuntimeError, match="API key"):
        verify(find_candidates(PRODUCTS, min_score=50), j, 100, 0.7)
    assert j.calls == 1
