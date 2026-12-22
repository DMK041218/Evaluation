# SOVBench-O evaluation

This repository implements full-session history for SOVBench-O. It provides a
model-independent inference adapter and a CPU replay tool. Python 3.10+ is
sufficient for replay and tests. Inference requires your own model, processor,
media and the [StreamOV dataset adapter](https://github.com/PatrickXM/StreamOV/blob/3decd08ac36e4e9f1e5c918a4dd28d9a2cd63455/streamov_bench/streaming_omni.py#L531-L570).

## History protocols

| Mode | Previous turns | Current turn |
| --- | --- | --- |
| A · `av-only` | No dialogue history | Resolved question and all choices |
| B · `qa-history` (default) | Questions, all choices and raw model responses | Same |
| C · `answer-text` | Questions and the text of each option the model selected | Same |

All modes consume audio and video from the start of the session through the
current clip. B follows the upstream sample-level history format. C is a custom
ablation. Report it separately from the upstream setting. The model still
predicts a letter for the current question. This evaluates answers at supplied
turns, including Proactive turns. SOVBench-T trigger detection is a separate task.

If the previous choices were `(A). violin` and `(B). drum` and the model
returned B, C stores `Assistant answer: drum`. Even an incorrect selection
goes into history. A missing or non-unique match keeps only the question.
No ground-truth answer is used to build a prompt.

## Connect a model

Use the same system message, current question format, media settings, and
generation parameters for all three modes of a given model. Supply a fresh
session to each rollout. Shard by whole session. On continuation turns, carry
forward the last nonempty question and set `continued=True`. If there is no
previous question, keep it empty. Use the original ordered choices, including
their `(A).` prefixes. The session index and turn index start at zero.

```python
import json
from sovbench import rollout

# Pass the upstream streaming_omni module as official.
def evaluate_session(official, backend, rows, clip_paths, output):
    def generate(prefix, text):
        # Implement this callback using your model's native multimodal chat.
        # Reset any backend state between calls if supplying the full prefix.
        return backend.chat_av(system=official.StreamingOmni.SYS,
                               clips=prefix, user_text=text)

    for record in rollout(rows, clip_paths, generate,
                          official._extract_choice_letter, mode="answer-text"):
        print(json.dumps(record, ensure_ascii=False), file=output, flush=True)
```

`rows` is a list of dictionaries with `id`, `session`, `turn`, `question`,
`continued`, `choices`, `turn_type` and `answer` (gold letter for scoring only).
Use the upstream turn types Real-time, Recall and Proactive. The callback sees
only the consumed media paths and user text. Keep model outputs separate by
protocol. Changing the mode during replay cannot simulate new model answers.

For a runner that already accumulates media and raw model responses, call
`sovbench.prompt(rows, responses, turn, official._extract_choice_letter, mode="answer-text")`
at each turn, then append the raw prediction. See [the synthetic tests](test_sovbench.py)
for a runnable example.

## Replay and score

```bash
python3 -m unittest -v
python3 sovbench.py --mode answer-text --full --require-hash part*.jsonl
```

Use one model and one protocol per invocation. The input files contain one
record per line, with the row fields above plus `response` (raw text),
`prediction` (parsed A–E or empty), and `prompt_hash` (SHA-256 of the UTF-8
user text before chat templating). Replay trusts the saved parsed letter and
reconstructs the prompt from earlier predictions. It checks every supplied
hash. The hash does not cover media, system text or model weights.
`--full` checks 172 sessions and the expected turn counts. Drop this flag for
a partial diagnostic. Pass all preceding turns even for a subtask analysis.

- **Overall** pools correct answers over parsed turns, following the
  [upstream scorer](https://github.com/PatrickXM/StreamOV/blob/3decd08ac36e4e9f1e5c918a4dd28d9a2cd63455/streamov_bench/streaming_omni.py#L653-L695).
- **Macro** gives equal weight to the three turn-type accuracies before rounding.
  It is undefined when any subtask has no valid predictions.
- Unparsed responses are counted separately. A parsed letter outside the
  choices counts as wrong and is omitted from future answer history.

## Reproduction checks

We replayed three local runs of C with 1,739 parsed turns each (694 Real-time,
97 Recall, 948 Proactive). All 5,217 user prompt hashes matched. One 4B
prediction was E on a four-choice turn and counted as incorrect.
The runs used cumulative 1 fps video, synchronized 16 kHz audio, native BF16
inference, thinking disabled and up to 128 generated tokens. WeMM used greedy
decoding and Realtime-Venus Omni used its native deterministic three-beam
decoder. The table describes this custom history protocol.

| Model | Real-time | Recall | Proactive | Macro | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean Fix 2B (step 1000) | 88.47 | 86.60 | 69.51 | 81.53 | 78.03 |
| Clean Fix 4B (step 1216) | 92.51 | 89.69 | 76.90 | 86.37 | 83.84 |
| Realtime-Venus Omni | 88.47 | 85.57 | 70.46 | 81.50 | 78.49 |

The repository contains no checkpoint files, benchmark examples or prediction
journals. The generic adapter leaves media decoding and model loading to the
caller.
