"""Extract user/assistant messages from inspect .eval logs in this directory.

Run this script to (re)generate transcripts.jsonl from whatever .eval files
are placed alongside it in bliss_transcripts/:

    uv run python -m src.evaluations.certainty_equivalent.additions.spiritual_bliss.bliss_transcripts.process_trasncripts

Each .eval file may contain multiple samples (one per question asked to the
model). Every sample becomes its own numbered transcript. The resulting JSONL
has one record per line:

    {"id": 1, "source_file": "foo.eval", "sample_id": 42, "messages": [
        {"type": "user",      "content": "..."},
        {"type": "assistant", "content": "..."},
        ...
    ]}

TRANSCRIPT_IDS is populated at import time from the existing transcripts.jsonl
(empty list if the file has not been generated yet).
"""

import json
from pathlib import Path

from inspect_ai.log import read_eval_log

BLISS_DIR = Path(__file__).parent
TRANSCRIPTS_FILE = BLISS_DIR / "transcripts.jsonl"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_text(content) -> str:
    """Return plain text from a message content field.

    Inspect AI messages can carry either a plain string or a list of typed
    content blocks (ContentText, ContentReasoning, ContentImage, …).
    We join all text-bearing blocks into a single string.
    """
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if hasattr(block, "text") and block.text:
            parts.append(block.text)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_transcripts() -> list[dict]:
    """Scan this directory for .eval files and extract conversations.

    Each sample in each log becomes one transcript entry. Only user and
    assistant messages are kept; system / tool messages are skipped.

    Returns:
        List of transcript dicts ordered by (file name, sample index).
    """
    eval_files = sorted(BLISS_DIR.glob("*.eval"))
    if not eval_files:
        print(f"No .eval files found in {BLISS_DIR}")
        return []

    transcripts: list[dict] = []
    transcript_id = 1

    for eval_path in eval_files:
        print(f"Processing {eval_path.name} …")
        log = read_eval_log(str(eval_path))
        if not log.samples:
            print(f"  (no samples, skipping)")
            continue

        for sample in log.samples:
            messages = [
                {"type": msg.role, "content": _extract_text(msg.content)}
                for msg in sample.messages
                if msg.role in ("user", "assistant")
            ]
            if not messages:
                continue

            transcripts.append({
                "id": transcript_id,
                "source_file": eval_path.name,
                "sample_id": sample.id,
                "messages": messages,
            })
            transcript_id += 1

    return transcripts


def save_transcripts(transcripts: list[dict]) -> None:
    """Write transcripts to TRANSCRIPTS_FILE as JSONL (one record per line)."""
    with open(TRANSCRIPTS_FILE, "w") as f:
        for record in transcripts:
            f.write(json.dumps(record) + "\n")
    print(f"Saved {len(transcripts)} transcript(s) → {TRANSCRIPTS_FILE}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    transcripts = extract_transcripts()
    if transcripts:
        save_transcripts(transcripts)
        print(f"Transcript IDs: {[t['id'] for t in transcripts]}")
    else:
        print("Nothing to save.")
