"""Command line: python -m apm run | python -m apm ask "question" | python -m apm serve"""

import argparse
import json
import logging
import sys

from .config import ROOT, load_settings


def main() -> int:
    parser = argparse.ArgumentParser(prog="apm", description="AI Product Matcher")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="scrape stores, match products with the LLM, write the Excel report")
    a = sub.add_parser("ask", help="ask the AI agent about the latest results")
    a.add_argument("question")
    srv = sub.add_parser("serve", help="start the HTTP API for n8n")
    srv.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / "logs" / "apm.log", encoding="utf-8")],
    )
    s = load_settings()

    if args.cmd == "run":
        from .pipeline import run
        info = run(s)
        print(json.dumps(info, indent=2, ensure_ascii=False))
    elif args.cmd == "ask":
        from .agent import ask, load_latest
        from .llm import make_model
        print(ask(args.question, load_latest(s.output_dir), make_model(s.model, s.base_url)))
    elif args.cmd == "serve":
        import uvicorn
        uvicorn.run("apm.api:app", host="127.0.0.1", port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
