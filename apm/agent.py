"""A small LangChain agent that answers questions about the latest comparison."""

from pathlib import Path

import pandas as pd
from langchain.agents import create_agent
from langchain_core.tools import tool

SYSTEM = (
    "You are a pricing analyst. Answer questions about competitor prices using ONLY the tools. "
    "Quote exact numbers from tool results, name the stores, and say when data is missing. Be brief."
)


def build_tools(df: pd.DataFrame):
    @tool
    def overview() -> str:
        """Stores compared, number of matched products, and how often each store is the cheapest."""
        if df.empty:
            return "No matched products in the latest run."
        counts = df["cheapest_store"].value_counts().to_dict()
        return f"{len(df)} matched products. Cheapest-store counts: {counts}. Average gap: {df['gap_pct'].mean():.1f}%."

    @tool
    def biggest_gaps(n: int = 5) -> str:
        """Products with the largest price difference between stores (top n)."""
        cols = ["product", "brand", "min_price", "max_price", "gap_pct", "cheapest_store", "most_expensive_store"]
        return df.head(max(1, min(n, 20)))[cols].to_string(index=False) if not df.empty else "No data."

    @tool
    def search_product(query: str) -> str:
        """Find matched products whose name or brand contains the query (case-insensitive)."""
        if df.empty:
            return "No data."
        mask = df["product"].str.contains(query, case=False, na=False) | df["brand"].str.contains(query, case=False, na=False)
        hit = df[mask]
        if hit.empty:
            return f"No matched product contains '{query}'."
        price_cols = [c for c in df.columns if c.startswith("price | ")]
        return hit[["product", "brand", "gap_pct", "cheapest_store", *price_cols]].head(10).to_string(index=False)

    @tool
    def store_vs_store(store_a: str, store_b: str) -> str:
        """Compare two stores on the products both sell: who is cheaper and by how much on average."""
        ca, cb = f"price | {store_a}", f"price | {store_b}"
        if ca not in df.columns or cb not in df.columns:
            stores = sorted(c.removeprefix("price | ") for c in df.columns if c.startswith("price | "))
            return f"Unknown store. Available: {stores}"
        both = df.dropna(subset=[ca, cb])
        if both.empty:
            return "These stores have no matched products in common."
        diff = (both[ca] - both[cb]) / both[cb] * 100
        return (f"{len(both)} shared products. {store_a} cheaper on {(diff < 0).sum()}, "
                f"{store_b} cheaper on {(diff > 0).sum()}, equal on {(diff == 0).sum()}. "
                f"On average {store_a} is {diff.mean():+.1f}% vs {store_b}.")

    return [overview, biggest_gaps, search_product, store_vs_store]


def load_latest(output_dir: Path) -> pd.DataFrame:
    path = output_dir / "latest_comparison.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def ask(question: str, df: pd.DataFrame, model) -> str:
    agent = create_agent(model, tools=build_tools(df), system_prompt=SYSTEM)
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].content
