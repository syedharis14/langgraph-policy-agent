"""Command line: policy-agent "How many holiday days do I get?" """

import argparse
import os

from langchain.chat_models import init_chat_model

from .corpus import load_corpus
from .graph import build_graph
from .retrieval import Retriever, fastembed_embedder

DEFAULT_MODEL = "openai:gpt-4o-mini"


def default_agent():
    model = init_chat_model(os.environ.get("POLICY_AGENT_MODEL", DEFAULT_MODEL), temperature=0)
    return build_graph(model, Retriever(load_corpus(), fastembed_embedder()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the policy documents a question.")
    parser.add_argument("question")
    parser.add_argument("--trace", action="store_true", help="print each step the agent takes")
    args = parser.parse_args()

    final: dict = {}
    for step in default_agent().stream({"question": args.question}, stream_mode="updates"):
        for node, update in step.items():
            final |= update
            if args.trace:
                print(f"[{node}] {_summary(node, update)}")

    print(final["answer"])
    for c in final["citations"]:
        print(f'  [{c.chunk_id}] "{c.quote}"')


def _summary(node: str, update: dict) -> str:
    match node:
        case "plan":
            return f"query={update['query']!r} history={update['wants_history']}"
        case "retrieve":
            return ", ".join(c.id for c in update["retrieved"])
        case "grade":
            return ", ".join(c.id for c in update["evidence"]) or "not enough evidence"
        case "draft":
            return update["draft"].answer
        case "verify":
            return "; ".join(update["problems"]) or "ok"
        case _:
            return ""


if __name__ == "__main__":
    main()
