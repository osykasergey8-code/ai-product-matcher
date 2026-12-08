"""End-to-end run: scrape -> candidates -> LLM verify -> groups -> Excel + JSON."""

import json
import logging
from datetime import datetime

from .config import Settings
from .llm import MatchJudge, make_model
from .matcher import filter_products, find_candidates, resolve_groups, verify
from .report import comparison_table, summary, write_excel
from .scraper import fetch_store

log = logging.getLogger(__name__)


def run(settings: Settings, products: list[dict] | None = None, model=None) -> dict:
    if products is None:
        products = []
        for store in settings.stores:
            products += fetch_store(store, settings.request_delay_sec, settings.max_pages_per_store)

    products, excluded = filter_products(products, settings.exclude_keywords)
    log.info("excluded %d used/open-box listings", excluded)
    candidates = find_candidates(products, settings.candidates_per_product, settings.min_fuzzy_score)
    log.info("%d candidate pairs, checking up to %d with the LLM", len(candidates), settings.max_llm_checks)

    model = model or make_model(settings.model, settings.base_url)
    judge = MatchJudge(model, settings.output_dir / "llm_cache.sqlite", settings.model)
    matches = verify(candidates, judge, settings.max_llm_checks, settings.min_confidence)
    groups, skipped_groups = resolve_groups(matches, judge, settings.min_confidence)
    df = comparison_table(groups)

    stats = {"excluded_used_listings": excluded, "candidate_pairs": len(candidates), "llm_calls": judge.calls,
             "llm_cache_hits": judge.cache_hits, "confirmed_matches": len(matches), "inconsistent_groups_skipped": skipped_groups, "model": settings.model}
    info = summary(df, products, stats)

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    xlsx = write_excel(df, matches, info, settings.output_dir / f"price_comparison_{stamp}.xlsx")
    df.to_csv(settings.output_dir / "latest_comparison.csv", index=False)
    info["excel_report"] = str(xlsx)
    (settings.output_dir / "latest_summary.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("done: %d groups, report %s", info["matched_groups"], xlsx.name)
    return info
