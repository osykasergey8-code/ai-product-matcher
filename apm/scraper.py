"""Collect products from public Shopify /products.json endpoints.

Polite by design: checks robots.txt, waits between requests, caps pages.
"""

import logging
import time
import urllib.robotparser
from urllib.parse import urljoin

import requests

log = logging.getLogger(__name__)

USER_AGENT = "AIProductMatcher/1.0 (price research; contact via GitHub osykasergey8-code)"


def robots_allows(base_url: str, path: str = "/products.json") -> bool:
    rp = urllib.robotparser.RobotFileParser()
    try:
        resp = requests.get(urljoin(base_url, "/robots.txt"), headers={"User-Agent": USER_AGENT}, timeout=15)
        if resp.status_code >= 400:
            return True  # no robots.txt -> no restriction published
        rp.parse(resp.text.splitlines())
    except requests.RequestException as exc:
        log.warning("robots.txt not readable for %s: %s", base_url, exc)
        return True
    return rp.can_fetch(USER_AGENT, urljoin(base_url, path))


def _min_price(variants: list[dict]) -> float | None:
    prices = []
    for v in variants:
        try:
            prices.append(float(v.get("price")))
        except (TypeError, ValueError):
            continue
    return min(prices) if prices else None


def normalize_product(store: str, base_url: str, p: dict) -> dict | None:
    variants = p.get("variants") or []
    price = _min_price(variants)
    if price is None or price <= 0:
        return None  # placeholder / gift-card style listings
    return {
        "store": store,
        "product_id": str(p.get("id")),
        "title": (p.get("title") or "").strip(),
        "vendor": (p.get("vendor") or "").strip(),
        "product_type": (p.get("product_type") or "").strip(),
        "variants": ", ".join(sorted({(v.get("title") or "").strip() for v in variants} - {"Default Title", ""}))[:200],
        "price": price,
        "available": any(bool(v.get("available")) for v in variants),
        "url": urljoin(base_url, f"/products/{p.get('handle', '')}"),
    }


def fetch_store(store: dict, delay: float = 1.0, max_pages: int = 10, session=None) -> list[dict]:
    """Return normalized products for one store config {name, url}."""
    name, base = store["name"], store["url"].rstrip("/") + "/"
    session = session or requests.Session()
    if not robots_allows(base):
        log.warning("%s: robots.txt disallows /products.json, skipped", name)
        return []

    items: list[dict] = []
    for page in range(1, max_pages + 1):
        url = urljoin(base, f"products.json?limit=250&page={page}")
        for attempt in range(3):
            try:
                r = session.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
                if r.status_code == 429:
                    time.sleep(5 * (attempt + 1))
                    continue
                r.raise_for_status()
                break
            except requests.RequestException as exc:
                log.warning("%s page %d attempt %d failed: %s", name, page, attempt + 1, exc)
                time.sleep(2 * (attempt + 1))
        else:
            log.error("%s: giving up on page %d", name, page)
            break
        products = r.json().get("products", [])
        if not products:
            break
        for p in products:
            norm = normalize_product(name, base, p)
            if norm:
                items.append(norm)
        time.sleep(delay)
    log.info("%s: %d products", name, len(items))
    return items
