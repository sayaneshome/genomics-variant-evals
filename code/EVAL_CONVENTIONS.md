# Eval programme conventions (G1–G12)

Every track imports `eval_harness.py` and follows this document. The point is
that twelve evals built by different tracks remain mutually comparable and
comparable to the completed G1/G2 round.

## Model under test

`host.reasoning_model()`, resolved at run time (currently `claude-sonnet-5`).
Do not hardcode a model id.

## Contamination cutoff

`2026-05-05`. "Post-cutoff" means the ground truth became public **strictly
after** that date. Every item carries a `slice` of `post_cutoff` or
`pre_cutoff`, plus the `source_date` it was judged on. If you cannot establish
a date for a source, it is `pre_cutoff` — never guess it into the post slice.

## Elicitation — three rules that are not optional

1. **Disable thinking.** `thinking={"type":"disabled"}` on every request.
   Server default is thinking ON; hidden thinking spends the `max_tokens`
   budget and returns `text=""`. Directly observed in this session: a
   free-text request at `max_tokens=60` with no `thinking` field returned
   `text=""` with `stop_reason="max_tokens"` and the host error "model
   returned an empty response". This is the mechanism behind the 15.9% row
   loss in the G1/G2 round. `harness.elicit` disables thinking for you.
2. **Use forced tool-use.** Pass a `tool=` schema to `harness.elicit`. The
   model is then required to emit a structured tool call, so the response
   cannot be unparseable prose and the regex JSON step is bypassed entirely.
   Free-text JSON parsing remains available as a fallback only.
   *Evidence, stated precisely:* the two smoke tests run here were **not** a
   matched A/B — free-text scored 1/2 parsed at `max_tokens=60`, forced
   tool-use 5/5 at `max_tokens=200`, with different prompts and item counts.
   The confounded comparison supports the thinking-budget diagnosis above; it
   does **not** on its own quantify a tool-use parse-rate gain. The case for
   tool-use is structural (schema-validated output cannot fail to parse),
   not measured here. Record your own parse rate per eval.
3. **Never leak the answer into the prompt.** No accession, study name,
   author, year, p-value, dataset name, or measured value in any prediction
   prompt. The leakage probe is the one exception and it still never shows a
   measured value.

## Unparsed rows

Retained with `parsed=False` and the raw response preserved. Never dropped,
never imputed. Every reported statistic states the parsed-row count it is
conditional on.

## Mandatory diagnostics per eval

- **Degeneracy** (`harness.degeneracy`). The G1/G2 round found the model
  emitting one value for 650/650 items. A score computed on a near-constant
  prediction vector is uninterpretable, so report distinct-value count and
  modal share next to every headline number. This reproduced in this
  session's smoke test — expect it.
- **Self-consistency** (`harness.self_consistency`) on ≥60 replicate rows.
- **Leakage probe** (`harness.leakage_probe`) on ≥120 rows, pre/post split.
- **Bootstrap CI** on every metric; **Holm** across slices within an eval.

## Controls

No GPU and no model API key are configured in this environment, so Borzoi,
Evo 2 and AlphaGenome **cannot be run**. Do not fabricate, estimate, or cite
literature numbers for them. Record them as `NOT RUN` — an absent comparison,
not a zero score — and run the computable non-neural control named in your
task instead. The control must be computed on **the same rows** the model
scored.

## Item table schema

Columns in `harness.ITEM_COLUMNS` are required; eval-specific extras are
expected. Validate with `harness.validate_items(df, "G7")` before running any
elicitation — it is cheap and catches duplicate ids and unlabelled slices.

## Sizing

`ROW_BUDGET_PER_EVAL = 600` scored items is the target. `host.llm` enforces a
~2.0M token ceiling per kernel process; at ~1,050 tokens/call that is ~1,900
calls, which must cover the main pass, replicates and the probe. If the public
data yields fewer items than the design wants, **build the smaller set and say
so** — a short, honest item set is the expected outcome for several of these
and is more useful than a padded one.

## Output files per eval

`harness.output_names("G7")` gives the exact filenames. All six are expected:
items, predictions, baseline, leakage_probe, scores, notes. `scores` must be
built with `harness.result_record(...)` so the synthesis phase can merge them.

## Honesty requirements

The G1/G2 report's value came from its caveats, not its scores. Carry that
standard: report what the data could not support, flag any slice where the
control also finds nothing (it means the ground truth may be noise, not that
the model failed), and never promote a memorisation probe to a capability
claim.
