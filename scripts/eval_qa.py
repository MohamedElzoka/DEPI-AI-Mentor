"""
Evaluation harness: ask the knowledge base a set of student questions and record
what the system answered and which source chunks it retrieved.

Every question goes through the project's own retrieval path (the same
RAGRetriever the Content agent uses: same knowledge base, same chunking, same
embeddings, same ChromaDB store) and the project's own LLM client (BaseAgent),
with the retrieved chunks as the only context.

Usage:
    python scripts/eval_qa.py --questions data/eval/questions.json --out data/eval/results.json
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.base import BaseAgent
from config import settings
from rag.retriever import RAGRetriever

SYSTEM_PROMPT = (
    "You are the DEPI AI Mentor answering a student's question from the course "
    "knowledge base. Answer only from the provided knowledge base context. If the "
    "context does not contain the answer, say that the knowledge base does not "
    "cover it. Be concrete and short: at most five sentences."
)


class _QAAgent(BaseAgent):
    def __init__(self):
        super().__init__("EvaluationAgent")


def ask(agent, retriever, question, top_k):
    chunks = retriever.retrieve_as_list(question, k=top_k)
    context = "\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in chunks
    )
    prompt = (
        f"Knowledge base context:\n{context}\n\n"
        f"Student question: {question}\n\nAnswer:"
    )
    last_error = None
    for attempt in range(5):
        try:
            answer = agent._call_llm(
                system_prompt=SYSTEM_PROMPT,
                user_message=prompt,
                temperature=0.2,
                max_tokens=700,
            )
            return chunks, answer
        except Exception as exc:  # rate limits, transient failures
            last_error = exc
            wait = 20 * (attempt + 1)
            print(f"  retry {attempt + 1} after error: {str(exc)[:120]} (sleep {wait}s)")
            time.sleep(wait)
    raise RuntimeError(f"question failed after retries: {last_error}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="data/eval/questions.json")
    parser.add_argument("--out", default="data/eval/results.json")
    parser.add_argument("--top-k", type=int, default=settings.RAG_TOP_K)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()

    questions = json.load(open(args.questions))
    questions = questions[args.start :]
    if args.limit:
        questions = questions[: args.limit]

    print(f"[eval] model={settings.LLM_MODEL} base_url={settings.LLM_BASE_URL or 'openai'}")
    agent = _QAAgent()
    retriever = RAGRetriever()

    results = []
    for item in questions:
        print(f"[eval] {item['id']} {item['topic']}: {item['question'][:60]}")
        chunks, answer = ask(agent, retriever, item["question"], args.top_k)
        results.append(
            {
                **item,
                "answer": answer,
                "retrieved": [
                    {
                        "source": c["source"],
                        "text": c["text"],
                    }
                    for c in chunks
                ],
            }
        )
        json.dump(results, open(args.out, "w"), indent=2)
        time.sleep(2)

    print(f"[eval] wrote {len(results)} results to {args.out}")


if __name__ == "__main__":
    main()
