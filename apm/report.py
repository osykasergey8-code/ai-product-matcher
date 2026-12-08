"""Turn matched groups into a comparison table and an Excel report."""

from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


def comparison_table(groups: list[list[dict]]) -> pd.DataFrame:
    rows = []
    for gid, g in enumerate(groups, start=1):
        prices = [p["price"] for p in g]
        cheapest, dearest = g[0], g[-1]
        tie = max(prices) == min(prices)
        row = {
            "group_id": gid,
            "product": cheapest["title"],
            "brand": cheapest["vendor"],
            "stores": len(g),
            "min_price": min(prices),
            "max_price": max(prices),
            "gap": round(max(prices) - min(prices), 2),
            "gap_pct": round((max(prices) - min(prices)) / min(prices) * 100, 1),
            "cheapest_store": cheapest["store"] if tie is False else "tie (same price)",
            "most_expensive_store": dearest["store"] if tie is False else "tie (same price)",
        }
        for p in g:
            row[f"price | {p['store']}"] = p["price"]
            row[f"title | {p['store']}"] = p["title"]
            row[f"in stock | {p['store']}"] = "yes" if p["available"] else "no"
            row[f"url | {p['store']}"] = p["url"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("gap_pct", ascending=False).reset_index(drop=True)
    return df


def summary(df: pd.DataFrame, products: list[dict], stats: dict) -> dict:
    stores = sorted({p["store"] for p in products})
    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stores": stores,
        "products_collected": {s: sum(p["store"] == s for p in products) for s in stores},
        "matched_groups": int(len(df)),
        **stats,
    }
    if not df.empty:
        out["price_ties"] = int((df["gap"] == 0).sum())
        out["cheapest_count_by_store"] = df[df["gap"] > 0]["cheapest_store"].value_counts().to_dict()
        out["avg_gap_pct"] = round(float(df["gap_pct"].mean()), 1)
        top = df.head(5)
        out["top_gaps"] = [
            {"product": r["product"], "gap_pct": r["gap_pct"], "cheapest_store": r["cheapest_store"],
             "min_price": r["min_price"], "max_price": r["max_price"]}
            for _, r in top.iterrows()
        ]
    return out


def write_excel(df: pd.DataFrame, matches: list[dict], info: dict, path: Path) -> Path:
    match_rows = [{
        "store_a": m["a"]["store"], "title_a": m["a"]["title"], "price_a": m["a"]["price"],
        "store_b": m["b"]["store"], "title_b": m["b"]["title"], "price_b": m["b"]["price"],
        "fuzzy_score": round(m["fuzzy"], 1), "llm_confidence": m["confidence"], "llm_reason": m["reason"],
    } for m in matches]
    summary_rows = [(k, v if not isinstance(v, (dict, list)) else str(v)) for k, v in info.items()]

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(summary_rows, columns=["metric", "value"]).to_excel(xw, sheet_name="Summary", index=False)
        (df if not df.empty else pd.DataFrame({"info": ["no matches"]})).to_excel(xw, sheet_name="Price Comparison", index=False)
        pd.DataFrame(match_rows or [{"info": "no matches"}]).to_excel(xw, sheet_name="AI Match Log", index=False)

        head = PatternFill("solid", fgColor="1F3864")
        for ws in xw.book.worksheets:
            for c in ws[1]:
                c.font, c.fill = Font(bold=True, color="FFFFFF"), head
            ws.freeze_panes = "A2"
            for i, col in enumerate(ws.iter_cols(min_row=1, max_row=min(ws.max_row, 50)), start=1):
                width = max(len(str(c.value or "")) for c in col)
                ws.column_dimensions[get_column_letter(i)].width = min(max(10, width + 2), 60)
        ws = xw.book["Price Comparison"]
        if not df.empty:
            gap_col = list(df.columns).index("gap_pct") + 1
            red = PatternFill("solid", fgColor="F8CBAD")
            for r in range(2, ws.max_row + 1):
                cell = ws.cell(r, gap_col)
                if isinstance(cell.value, (int, float)) and cell.value >= 15:
                    cell.fill = red
    return path
