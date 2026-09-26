"""Convert real nvidia/Open-SWE-Traces trajectories (HuggingFace, OpenAI tool-calling schema) into
a simple per-trajectory JSONL the new `read_openswe_session` Rust ingest parses directly.

Real data only: no synthetic trajectories, no re-labeling. A modest real sample (a few thousand
trajectories from 2 parquet shards), not an attempt to pull all 207K rows.

Schema confirmed by direct inspection (not assumed): each row is one trajectory with a `messages`
list (system/user/assistant/tool roles, OpenAI-style `tool_calls` on assistant messages, matching
`tool` role messages immediately following — verified positional pairing holds for all but the
final call in a trajectory, which legitimately has no result because the trajectory ends there).

Run: python3 scripts/prepare_openswe.py
Writes: /home/ctown/projects/modelfold/openswe_sample.jsonl
"""
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

SHARDS = [
    "data/minisweagent/qwen36_27b/scale-swe/train-00000-of-00017.parquet",
    "data/minisweagent/qwen36_27b/scale-swe/train-00001-of-00017.parquet",
]
OUT = Path(__file__).parent.parent / "openswe_sample.jsonl"


def main():
    import pyarrow.parquet as pq

    n_traj = 0
    with OUT.open("w") as out:
        for shard in SHARDS:
            path = hf_hub_download(repo_id="nvidia/Open-SWE-Traces", repo_type="dataset", filename=shard)
            table = pq.read_table(path, columns=["trajectory_id", "resolved", "messages"])
            for row in table.to_pylist():
                simplified = []
                for m in row["messages"]:
                    entry = {"role": m["role"], "content": m.get("content") or ""}
                    if m.get("tool_calls"):
                        tc = m["tool_calls"][0]  # verified: never >1 in this corpus
                        entry["tool_call"] = {
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments"],
                        }
                    simplified.append(entry)
                out.write(json.dumps({
                    "trajectory_id": row["trajectory_id"],
                    "resolved": bool(row["resolved"]),
                    "messages": simplified,
                }) + "\n")
                n_traj += 1
    print(f"wrote {n_traj} real trajectories to {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
