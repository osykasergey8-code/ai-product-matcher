"""Two-stage matching: cheap fuzzy candidates, then LLM verification, then grouping."""

import logging
import re
from itertools import combinations

from rapidfuzz import fuzz, process

log = logging.getLogger(__name__)

_NOISE = re.compile(r"[^a-z0-9 ]+")


def match_text(p: dict) -> str:
    text = f"{p['vendor']} {p['title']}".lower()
    return " ".join(_NOISE.sub(" ", text).split())


def _is_auth_error(exc: Exception) -> bool:
    """A wrong or expired key fails every call, so the run should stop at once."""
    return getattr(exc, "status_code", None) in (401, 403) or type(exc).__name__ in (
        "AuthenticationError", "PermissionDeniedError")


def filter_products(products: list[dict], exclude_keywords: list[str]) -> tuple[list[dict], int]:
    """Drop used / open-box style listings; returns (kept, number_dropped)."""
    if not exclude_keywords:
        return products, 0
    pattern = re.compile(r"\b(" + "|".join(re.escape(k.lower()) for k in exclude_keywords) + r")\b")
    kept = [p for p in products if not pattern.search(p["title"].lower())]
    return kept, len(products) - len(kept)


def find_candidates(products: list[dict], top_k: int = 3, min_score: float = 60.0) -> list[tuple[dict, dict, float]]:
    """For every store pair, keep the top_k most similar listings in B for each listing in A."""
    by_store: dict[str, list[dict]] = {}
    for p in products:
        by_store.setdefault(p["store"], []).append(p)

    pairs = []
    for sa, sb in combinations(sorted(by_store), 2):
        b_items = by_store[sb]
        b_texts = [match_text(p) for p in b_items]
        for a in by_store[sa]:
            hits = process.extract(match_text(a), b_texts, scorer=fuzz.token_set_ratio,
                                   limit=top_k, score_cutoff=min_score)
            for _, score, idx in hits:
                pairs.append((a, b_items[idx], float(score)))
    pairs.sort(key=lambda t: t[2], reverse=True)
    return pairs


def verify(pairs, judge, max_checks: int, min_confidence: float) -> list[dict]:
    """Ask the LLM about the best candidates; keep a one-to-one best match per store pair."""
    confirmed, used = [], set()
    for a, b, score in pairs[:max_checks]:
        ka, kb = (a["store"], a["product_id"]), (b["store"], b["product_id"])
        pair_key_a, pair_key_b = (ka, b["store"]), (kb, a["store"])
        if pair_key_a in used or pair_key_b in used:
            continue  # this listing already has a confirmed match in that store
        try:
            d = judge.judge(a, b)
        except Exception as exc:  # network/quota errors must not kill the whole run
            if _is_auth_error(exc):
                raise RuntimeError("OpenAI rejected the API key (401). Check OPENAI_API_KEY in .env "
                                   "and that the key is active on platform.openai.com.") from exc
            log.error("LLM check failed for %r vs %r: %s", a["title"], b["title"], exc)
            continue
        if d.same_product and d.confidence >= min_confidence:
            used.update({pair_key_a, pair_key_b})
            confirmed.append({"a": a, "b": b, "fuzzy": score, "confidence": d.confidence, "reason": d.reason})
    return confirmed


def build_groups(matches: list[dict]) -> list[list[dict]]:
    """Union-find over confirmed pairs -> one group per real-world product."""
    parent: dict[tuple, tuple] = {}
    items: dict[tuple, dict] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for m in matches:
        ka = (m["a"]["store"], m["a"]["product_id"])
        kb = (m["b"]["store"], m["b"]["product_id"])
        items[ka], items[kb] = m["a"], m["b"]
        parent[find(ka)] = find(kb)

    groups: dict[tuple, list[dict]] = {}
    for k, p in items.items():
        groups.setdefault(find(k), []).append(p)
    # a group must not hold two listings of the same store; keep the cheapest one per store
    out = []
    for g in groups.values():
        per_store: dict[str, dict] = {}
        for p in g:
            if p["store"] not in per_store or p["price"] < per_store[p["store"]]["price"]:
                per_store[p["store"]] = p
        if len(per_store) >= 2:
            out.append(sorted(per_store.values(), key=lambda p: p["price"]))
    return out


def resolve_groups(matches: list[dict], judge, min_confidence: float) -> tuple[list[list[dict]], int]:
    """Like build_groups, but a group of 3+ listings must be fully consistent.

    Union-find can chain A~B and B~C into one group although A and C were never compared (or the LLM would
    say no). For every missing pair we ask the judge; if any pair is rejected the whole group is skipped
    instead of publishing a doubtful comparison. Returns (groups, number_of_skipped_groups).
    """
    key = lambda p: (p["store"], p["product_id"])  # noqa: E731
    edges = {frozenset((key(m["a"]), key(m["b"]))) for m in matches}
    comps: dict[tuple, dict[tuple, dict]] = {}
    parent: dict[tuple, tuple] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    items: dict[tuple, dict] = {}
    for m in matches:
        items[key(m["a"])], items[key(m["b"])] = m["a"], m["b"]
        parent[find(key(m["a"]))] = find(key(m["b"]))
    for k, p in items.items():
        comps.setdefault(find(k), {})[k] = p

    good: list[dict] = []
    skipped = 0
    for members in comps.values():
        ok = True
        keys = list(members)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = members[keys[i]], members[keys[j]]
                if a["store"] == b["store"] or frozenset((keys[i], keys[j])) in edges:
                    continue
                try:
                    d = judge.judge(a, b)
                except Exception as exc:
                    log.error("LLM check failed for %r vs %r: %s", a["title"], b["title"], exc)
                    ok = False
                    break
                if d.same_product and d.confidence >= min_confidence:
                    edges.add(frozenset((keys[i], keys[j])))
                else:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            good += [m for m in matches if key(m["a"]) in members]
        else:
            skipped += 1
            log.warning("skipped inconsistent group: %s", [p["title"] for p in members.values()])
    return build_groups(good), skipped
