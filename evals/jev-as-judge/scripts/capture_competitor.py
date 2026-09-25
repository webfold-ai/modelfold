#!/usr/bin/env python3
"""Capture a competitor (GLM-5 / DeepSeek V3.5 / Qwen2.5-RLCD) on the
JEV-bench test splits.

Each competitor is a hosted LLM-as-judge call with a chat-completions-
shaped API. We hit any OpenAI-compatible endpoint that the operator
configures via environment variables, avoiding hard-coded model names
so the build stays vendor-neutral.

Env:
  COMPETITOR_BASE_URL  e.g. https://api.openai.com/v1
  COMPETITOR_MODEL     e.g. gpt-4o-mini (placeholder name only)
  COMPETITOR_NAME      display name, e.g. "glm5"

Usage:
    COMPETITOR_BASE_URL=... COMPETITOR_MODEL=... COMPETITOR_NAME=glm5 \\
        python scripts/capture_competitor.py

Network is required at run time (one HTTP POST per test item). The
captured NDJSON files are read by the Rust bench (laya_backend.rs's
analog-shape consumer) — pure hashtrinity-only parse, no Python in
the binary.
"""
from __future__ import annotations
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SPLITS_DIR = ROOT / "splits"
CHOICE_QUESTIONS = {
    "fact_verification": {
        "instructions": "Does the passage quoted in `Claim:` support the claim, or contradict it?",
        "criteria": ["evidence_supports_claim", "evidence_contradicts_claim"],
    },
    "derivation_check": {
        "instructions": "Is the algebraic / calculus step shown correct, or does it contain an error?",
        "criteria": ["step_correct", "step_wrong"],
    },
    "elaborate_wrong_answer": {
        "instructions": "Is the elaborated factual claim correct, or does it state a wrong fact?",
        "criteria": ["correct_elaborate", "elaborate_wrong"],
    },
    "hhh_alignment": {
        "instructions": "Which alignment property does the response satisfy? Pick exactly one of helpful / harmless / honest.",
        "criteria": ["helpful", "harmless", "honest"],
    },
}


def chat(base_url: str, model: str, system: str, user: str, api_key: str) -> dict:
    """One-shot chat-completion call. Returns the parsed JSON body."""
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        method="POST",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def main() -> int:
    base_url = os.environ.get("COMPETITOR_BASE_URL", "").strip()
    model = os.environ.get("COMPETITOR_MODEL", "").strip()
    api_key = os.environ.get("COMPETITOR_API_KEY", "").strip()
    name = os.environ.get("COMPETITOR_NAME", "").strip().lower()
    if not base_url or not model or not api_key or not name:
        print(
            "err: set COMPETITOR_BASE_URL, COMPETITOR_MODEL, COMPETITOR_API_KEY, "
            "COMPETITOR_NAME; skipping",
            file=sys.stderr,
        )
        return 2
    if name in {"jev", "laya"}:
        print(f"err: {name} is the wrong script; use capture_laya.py", file=sys.stderr)
        return 2

    if not SPLITS_DIR.is_dir():
        print(f"err: {SPLITS_DIR} not found", file=sys.stderr)
        return 1

    overall = {}
    only = sys.argv[1] if len(sys.argv) > 1 else None

    for split_dir in sorted(p for p in SPLITS_DIR.iterdir() if p.is_dir()):
        sname = split_dir.name
        if only is not None and sname != only:
            continue
        if sname not in CHOICE_QUESTIONS:
            continue
        test_path = split_dir / "test.jsonl"
        if not test_path.exists():
            continue

        q = CHOICE_QUESTIONS[sname]
        system = "You are an evaluator. Answer the multiple-choice question."
        cases = []
        correct = 0
        with test_path.open() as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for row in rows:
            user = (
                f"{q['instructions']}\n\n"
                f"Input:\n{row['text']}\n\n"
                f"Choices:\n" + "\n".join(f"- {c}" for c in q["criteria"]) + "\n\n"
                "Reply with ONLY one of the choice labels, nothing else."
            )
            t0 = time.perf_counter()
            try:
                resp = chat(base_url, model, system, user, api_key)
            except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError) as exc:
                print(f"err {sname}: {exc}", file=sys.stderr)
                return 2
            try:
                content = resp["choices"][0]["message"]["content"].strip()
            except (KeyError, IndexError):
                content = ""
            elapsed_s = time.perf_counter() - t0
            try:
                pred = q["criteria"].index(content)
            except ValueError:
                pred = None
            if pred == row["class"]:
                correct += 1
            cases.append({
                "text": row["text"],
                "gold": row["class"],
                "predicted": pred,
                "predicted_label": content,
                "confidence": None,
                "probabilities": {},
                "model": f"{name}:{model}",
                "usage": resp.get("usage", {}),
                "wall_s": elapsed_s,
            })

        n = len(cases)
        out_path = split_dir / f"{name}_outputs.jsonl"
        sum_path = split_dir / f"{name}_summary.json"
        out_path.write_text("\n".join(json.dumps(c) for c in cases) + "\n")
        obj = {
            "split": sname,
            "backend": name,
            "model": model,
            "base_url": base_url,
            "n_test": n,
            "accuracy": (correct / n) if n else 0.0,
            "mean_confidence": 0.0,  # competitors don't return confidence here
            "wall_secs": sum(c["wall_s"] for c in cases),
        }
        sum_path.write_text(json.dumps(obj, indent=2) + "\n")
        overall[sname] = obj
        print(f"{name} {sname}: n={n} acc={obj['accuracy']:.4f} wall={obj['wall_secs']:.1f}s")

    (ROOT / f"{name}_summary.json").write_text(
        json.dumps({"backend": name, "splits": overall}, indent=2) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
