"""SOVBench-O full-session history adapter and offline replay (Python 3.10+)."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

TASKS = ("Real-time", "Recall", "Proactive")
MODES = ("av-only", "qa-history", "answer-text")


def selected_text(choices, letter):
    """Resolve against the previous turn's choices, never the current ones."""
    if letter not in ("A", "B", "C", "D", "E"):
        return ""
    prefix = f"({letter})."
    matches = [s[len(prefix):].strip() for s in choices if s.startswith(prefix)]
    return matches[0] if len(matches) == 1 else ""


def prompt(rows, responses, turn, extract_letter, mode="qa-history"):
    """Return the user text accompanying the cumulative AV prefix.

    rows must contain resolved question, turn, continued, turn_type and choices.
    responses are raw outputs from this model in this session and mode.
    """
    if mode not in MODES:
        raise ValueError(mode)
    if turn < 0 or turn >= len(rows) or rows[turn]["turn"] != turn:
        raise ValueError("Expected zero-based session turn")
    if mode != "av-only" and len(responses) != turn:
        raise ValueError("Expected one prior response per completed turn")
    row = rows[turn]
    intro = ("The following media clips are ordered chronologically for one streaming session. "
             "Use all clips as context.")
    if mode != "av-only":
        intro += " Dialogue accumulation mode: entire session history."
    intro += f"\nThe accumulated context contains {turn + 1} chronological clip(s), merged into one video."
    blocks = []
    if mode != "av-only":
        for i, raw in enumerate(responses):
            prior = rows[i]
            if prior["turn"] != i or prior.get("session") != row.get("session"):
                raise ValueError("Non-contiguous or cross-session history")
            block = f"Turn {i + 1}\nUser question: {prior['question']}"
            if mode == "qa-history":
                block += "\nChoices:\n" + "\n".join(prior["choices"])
                answer = raw
            else:
                answer = selected_text(prior["choices"], extract_letter(raw))
            if answer:
                block += "\nAssistant answer: " + answer
            blocks.append(block)
    if blocks:
        intro += "\nDialogue history for relevant previous turns:\n"
        intro += "\n\n".join(blocks) + "\nEnd of history."
    intro += f"\nCurrent turn type: {row['turn_type']}\n"
    if row["continued"]:
        intro += "This step continues the current streaming question.\n"
    intro += f"Question: {row['question']}\nChoices:\n" + "\n".join(row["choices"])
    return (intro + "\nRespond with only the option letter (A-E) on the final line. "
            "Do not include explanation, markdown emphasis, or LaTeX boxes.")


def rollout(rows, clips, generate, extract_letter, mode="qa-history"):
    """One session. generate(cumulative_clips, user_text) returns raw model text."""
    if len(rows) != len(clips):
        raise ValueError("Each turn needs its own clip")
    responses = []
    for i, row in enumerate(rows):
        text = prompt(rows, responses, i, extract_letter, mode)
        raw = generate(clips[:i + 1], text)
        responses.append(raw)
        yield dict(row, mode=mode, response=raw, prediction=extract_letter(raw),
                   prompt_hash=hashlib.sha256(text.encode()).hexdigest())


def replay(records, mode="qa-history", require_hash=False, full=False):
    """Use saved parsed letters; never infer a letter from a gold label."""
    sessions = {}
    ids = set()
    counts = {t: dict(n=0, valid=0, correct=0) for t in TASKS}
    checked = invalid_choices = 0
    for r in records:
        if r.get("mode", mode) != mode:
            raise ValueError("Mixed history modes")
        if r["id"] in ids:
            raise ValueError(f"Duplicate ID {r['id']}")
        ids.add(r["id"])
        sessions.setdefault(r["session"], []).append(r)
    for rows in sessions.values():
        rows.sort(key=lambda x: x["turn"])
        if full and any(r.get("session_size", len(rows)) != len(rows) for r in rows):
            raise ValueError("Incomplete session")
        # For C use the saved parser output directly, preserving the original parser.
        previous = []
        for i, r in enumerate(rows):
            text = prompt(rows, previous, i, lambda x: x, mode)
            if require_hash or "prompt_hash" in r:
                if hashlib.sha256(text.encode()).hexdigest() != r.get("prompt_hash"):
                    raise ValueError(f"Prompt mismatch at {r['id']}")
                checked += 1
            letter = r["prediction"]
            previous.append(letter if mode == "answer-text" else r["response"])
            score = counts[r["turn_type"]]
            score["n"] += 1
            if letter:
                if letter not in ("A", "B", "C", "D", "E"):
                    raise ValueError("prediction must be a parsed letter or empty")
                invalid_choices += not bool(selected_text(r["choices"], letter))
                score["valid"] += 1
                score["correct"] += letter == r["answer"]
    if full and (len(sessions) != 172 or [counts[t]["n"] for t in TASKS] != [694, 97, 948]):
        raise ValueError("Expected 172 sessions and 694/97/948 turns")
    for s in counts.values():
        s["accuracy"] = 100 * s["correct"] / s["valid"] if s["valid"] else None
    valid = sum(s["valid"] for s in counts.values())
    hits = sum(s["correct"] for s in counts.values())
    macro = (statistics.mean(s["accuracy"] for s in counts.values())
             if all(s["valid"] for s in counts.values()) else None)
    return dict(mode=mode, total=len(ids), valid=valid, unparsed=len(ids)-valid,
                unresolved_choices=invalid_choices, checked_hashes=checked, tasks=counts,
                overall=100 * hits / valid if valid else None, macro=macro)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--mode", choices=MODES, default="qa-history")
    ap.add_argument("--require-hash", action="store_true")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    rows = (json.loads(line) for p in args.files
            for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    print(json.dumps(replay(rows, args.mode, args.require_hash, args.full), indent=2))


if __name__ == "__main__":
    main()
