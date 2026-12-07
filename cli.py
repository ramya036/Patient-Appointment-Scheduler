#!/usr/bin/env python3
"""Interactive CLI for the scheduling assistant."""
import argparse
import sys

from assistant.api_client import SchedulingApi
from assistant.engine import Assistant
from assistant.llm import TurnParser
from assistant.trace import Tracer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-url", default="http://localhost:4010")
    ap.add_argument("--no-llm", action="store_true", help="use the offline keyword parser")
    ap.add_argument("--mock-scenario", help="send X-Mock-Scenario header (e.g. api_failure)")
    args = ap.parse_args()

    tracer = Tracer()
    headers = {"X-Mock-Scenario": args.mock_scenario} if args.mock_scenario else None
    api = SchedulingApi(args.api_url, tracer, headers)
    parser = TurnParser(use_llm=not args.no_llm, tracer=tracer)
    bot = Assistant(api, parser, tracer)

    mode = "LLM parser" if parser.use_llm else "offline keyword parser (set OPENAI_API_KEY for the LLM)"
    print("Scheduling assistant [{}]. Type 'quit' to exit. Trace: {}".format(mode, tracer.path))
    print("Assistant: Hi! I can find providers, book appointments, or look up your appointments.")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in ("quit", "exit"):
            break
        if text:
            print("Assistant: " + bot.handle(text))


if __name__ == "__main__":
    sys.exit(main())
