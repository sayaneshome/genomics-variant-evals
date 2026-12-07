"""
Multi-provider `host` shim for `eval_harness.elicit`.

    from llm_hosts import make_host
    host = make_host("claude-opus-5")          # or gpt-*, gemini-*
    preds = harness.elicit(host, items, prompt_fn, extract_fn, tool=TOOL)

`eval_harness.elicit` was written against the Claude Science platform's `host`
object. This module supplies the same two methods against the public APIs of
Anthropic, OpenAI and Google, so the programme's ten evals can be re-elicited
across providers.

The contract elicit() depends on (eval_harness.py:195-240)
---------------------------------------------------------
`host.reasoning_model()` -> model id string.

`host.llm(requests, max_concurrency=N)` -> list of dicts, SAME ORDER as
`requests`, each with:
    text         str   the response text ("" if none)
    error        str   or None
    tool_use     dict  {"input": {...}} or None
    stop_reason  str   or None

Each incoming request is an ANTHROPIC-shaped dict:
    prompt, system, max_tokens, model, thinking,
    and when forced tool use is in play: tools, tool_choice

Protocol adaptation - why this is not a transparent shim
-------------------------------------------------------
EVAL_CONVENTIONS.md makes two rules non-optional: thinking disabled on every
request, and forced tool use. Both are hardcoded in elicit(). Neither is
expressible on every current model:

  * Claude Fable 5.1 - thinking is always on (`{"type":"disabled"}` returns
    400) AND forced tool_choice (`any`/`tool`) returns 400. Both rules are
    rejected outright.
  * Claude Opus 5 - accepts `disabled` only at effort <= high, and with
    thinking off it can emit the tool call as VISIBLE TEXT rather than a
    tool_use block: the turn succeeds, no error is raised, and the row is
    silently unparsed. That is precisely the failure mode the conventions were
    written to prevent (the 15.9% row loss in the G1/G2 round).
  * OpenAI reasoning models - no "thinking off"; depth is `reasoning_effort`,
    and the token cap is `max_completion_tokens`, not `max_tokens`.
  * Gemini - thinking is disabled with `thinking_config.thinking_budget=0`,
    and forced tool use is `function_calling_config.mode = ANY`.

So each model gets an explicit, recorded adaptation (see MODELS below) rather
than a silent best-effort translation. `host.protocol_note()` returns the exact
deviation for that model so it can be written into the eval's notes - a score
produced under an adapted protocol is NOT directly comparable to the frozen
Sonnet 5 round, and must not be reported as if it were.

Forced-tool-use fallback: where the API rejects a forced tool_choice, this uses
`auto` + `strict` schema validation + an explicit instruction naming the tool.
That keeps arguments schema-valid but does NOT guarantee a call was made, so
the parse rate must be read per eval, per EVAL_CONVENTIONS.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
from typing import Any

# ---------------------------------------------------------------------------
# Model registry: provider + how each one must deviate from the frozen protocol
# ---------------------------------------------------------------------------
#
# thinking: "off"      - the convention is satisfiable as written
#           "adaptive" - thinking cannot be disabled; depth lowered instead
# forced:   True       - a forced tool call is expressible
#           False      - must fall back to auto + strict + prompt instruction

MODELS: dict[str, dict[str, Any]] = {
    # ---- Anthropic -------------------------------------------------------
    "claude-sonnet-5": dict(
        provider="anthropic", thinking="off", forced=True,
        note="FROZEN PROTOCOL - thinking disabled, forced tool use. Same "
             "configuration as the original programme round; the continuity "
             "baseline."),
    "claude-opus-5": dict(
        provider="anthropic", thinking="off", forced=True, effort="high",
        note="Thinking disabled at effort=high (400 above that). Opus 5 can "
             "emit a tool call as visible text under thinking-off, which "
             "silently yields an unparsed row - WATCH THE PARSE RATE."),
    "claude-opus-5-thinking": dict(
        provider="anthropic", api_model="claude-opus-5",
        thinking="adaptive", forced=True, effort="low",
        note="ADAPTED - adaptive thinking at effort=low instead of disabled. "
             "Avoids the visible-text tool-call hazard; violates convention "
             "rule 1, so not comparable to the frozen round."),
    "claude-fable-5-1": dict(
        provider="anthropic", thinking="adaptive", forced=False, effort="low",
        fallbacks=True,
        note="ADAPTED (forced by the API) - thinking cannot be disabled (400) "
             "and forced tool_choice is rejected (400). Uses adaptive "
             "thinking at effort=low plus auto tool_choice with strict schema "
             "validation. Violates BOTH convention rules; report separately."),
    "claude-haiku-4-5": dict(
        provider="anthropic", thinking="off", forced=True,
        note="Thinking off by omission (pre-4.6 style). Forced tool use OK."),

    # ---- OpenAI ----------------------------------------------------------
    "gpt-5": dict(
        provider="openai", thinking="adaptive", forced=True, effort="low",
        note="ADAPTED - no thinking-off switch exists; reasoning_effort=low is "
             "the nearest equivalent. Token cap is max_completion_tokens."),
    "gpt-5-mini": dict(
        provider="openai", thinking="adaptive", forced=True, effort="low",
        note="ADAPTED - as gpt-5, smaller tier."),

    # ---- Google ----------------------------------------------------------
    "gemini-3-pro": dict(
        provider="gemini", thinking="off", forced=True,
        note="Thinking disabled via thinking_config.thinking_budget=0; forced "
             "tool use via function_calling_config.mode=ANY. Both convention "
             "rules satisfiable."),
    "gemini-2.5-flash": dict(
        provider="gemini", thinking="off", forced=True,
        note="As gemini-3-pro, smaller tier."),
}

#: Appended to the system prompt only where a forced tool call is impossible.
_AUTO_TOOL_NUDGE = (
    " You must answer by calling the provided tool exactly once. Do not reply "
    "with prose."
)


def _tool_of(req) -> dict | None:
    ts = req.get("tools") or []
    return ts[0] if ts else None


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------

class _AnthropicHost:
    def __init__(self, key: str, spec: dict):
        import anthropic
        self._sdk = anthropic
        self.client = anthropic.Anthropic()        # resolves creds from env
        self.spec = spec
        self.model = spec.get("api_model", key)

    def _one(self, req):
        tool = _tool_of(req)
        system = req["system"]
        kw: dict[str, Any] = {
            "model": self.model,
            "max_tokens": req["max_tokens"],
            "messages": [{"role": "user", "content": req["prompt"]}],
        }

        if self.spec["thinking"] == "off":
            # Fable 5.1 would 400 on this; it is never routed here.
            kw["thinking"] = {"type": "disabled"}
        else:
            kw["thinking"] = {"type": "adaptive"}
            # Thinking-always-on models spend max_tokens on reasoning before
            # emitting the tool call, so the harness's 400-token default
            # truncates mid-thought and the row comes back unparsed with
            # stop_reason="max_tokens". That is the exact mechanism
            # EVAL_CONVENTIONS blames for the 15.9% row loss in the G1/G2
            # round, and it reproduced here: 36/600 on G9, 15/600 on G12.
            # The reasoning budget is additional to the answer, so the cap has
            # to leave room for both.
            kw["max_tokens"] = max(req["max_tokens"], 4000)

        if self.spec.get("effort"):
            kw["output_config"] = {"effort": self.spec["effort"]}

        if tool is not None:
            t = dict(tool)
            if self.spec["forced"]:
                kw["tool_choice"] = {"type": "tool", "name": t["name"]}
            else:
                # Forced tool use rejected: auto + strict + an explicit
                # instruction is the documented substitute.
                kw["tool_choice"] = {"type": "auto"}
                t["strict"] = True
                sch = t.get("input_schema")
                if isinstance(sch, dict):
                    sch.setdefault("additionalProperties", False)
                system = system + _AUTO_TOOL_NUDGE
            kw["tools"] = [t]

        kw["system"] = system

        if self.spec.get("fallbacks"):
            # Fable 5.1 runs safety classifiers and returns HTTP 200 with
            # stop_reason="refusal" rather than an error. On G12 this hit
            # 168/600 prompts with stop_details.category == "bio": DNA
            # sequence plus a variant-effect question trips the biosecurity
            # classifier. Refusals are NOT random - they concentrate on the
            # disease-associated elements - so dropping those rows biases the
            # score rather than just shrinking n.
            #
            # `fallbacks: "default"` re-runs the refused request server-side on
            # a fallback model inside the same call, routing by category.
            kw["betas"] = ["server-side-fallback-2026-07-01"]
            kw["fallbacks"] = "default"
            r = self.client.beta.messages.create(**kw)
        else:
            r = self.client.messages.create(**kw)

        text, tu = "", None
        for b in r.content:
            if b.type == "text":
                text += b.text
            elif b.type == "tool_use":
                tu = {"input": b.input}
        note = None
        sd = getattr(r, "stop_details", None)
        if r.stop_reason == "refusal" and sd is not None:
            note = f"refusal:{getattr(sd, 'category', None)}"
        if getattr(r, "model", None) and r.model != self.model:
            note = f"served_by:{r.model}"      # a fallback model answered
        return {"text": text, "error": note, "tool_use": tu,
                "stop_reason": r.stop_reason}


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------

class _OpenAIHost:
    def __init__(self, key: str, spec: dict):
        import openai
        self._sdk = openai
        self.client = openai.OpenAI()
        self.spec = spec
        self.model = spec.get("api_model", key)

    def _one(self, req):
        tool = _tool_of(req)
        kw: dict[str, Any] = {
            "model": self.model,
            # Reasoning-capable models reject `max_tokens`; this is the
            # current equivalent.
            "max_completion_tokens": req["max_tokens"],
            "messages": [
                {"role": "system", "content": req["system"]},
                {"role": "user", "content": req["prompt"]},
            ],
        }
        if self.spec.get("effort"):
            kw["reasoning_effort"] = self.spec["effort"]

        if tool is not None:
            fn = {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {"type": "object"}),
            }
            kw["tools"] = [{"type": "function", "function": fn}]
            if self.spec["forced"]:
                kw["tool_choice"] = {"type": "function",
                                     "function": {"name": tool["name"]}}
            else:
                kw["tool_choice"] = "auto"

        r = self.client.chat.completions.create(**kw)
        ch = r.choices[0]
        text = ch.message.content or ""
        tu = None
        for tc in (ch.message.tool_calls or []):
            try:
                # Always json.loads tool arguments - never string-match them.
                tu = {"input": json.loads(tc.function.arguments)}
            except Exception:
                tu = None
        return {"text": text, "error": None, "tool_use": tu,
                "stop_reason": ch.finish_reason}


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------

class _GeminiHost:
    def __init__(self, key: str, spec: dict):
        from google import genai
        from google.genai import types
        self._genai, self._types = genai, types
        self.client = genai.Client()
        self.spec = spec
        self.model = spec.get("api_model", key)

    def _one(self, req):
        types = self._types
        tool = _tool_of(req)
        cfg: dict[str, Any] = {
            "system_instruction": req["system"],
            "max_output_tokens": req["max_tokens"],
        }
        if self.spec["thinking"] == "off":
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

        if tool is not None:
            fd = types.FunctionDeclaration(
                name=tool["name"],
                description=tool.get("description", ""),
                parameters_json_schema=tool.get("input_schema",
                                                {"type": "object"}),
            )
            cfg["tools"] = [types.Tool(function_declarations=[fd])]
            mode = (types.FunctionCallingConfigMode.ANY if self.spec["forced"]
                    else types.FunctionCallingConfigMode.AUTO)
            cfg["tool_config"] = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode=mode))

        r = self.client.models.generate_content(
            model=self.model, contents=req["prompt"],
            config=types.GenerateContentConfig(**cfg))

        text, tu = "", None
        for cand in (r.candidates or []):
            for part in (getattr(cand.content, "parts", None) or []):
                if getattr(part, "text", None):
                    text += part.text
                fc = getattr(part, "function_call", None)
                if fc is not None:
                    tu = {"input": dict(fc.args or {})}
        stop = None
        if r.candidates:
            stop = str(getattr(r.candidates[0], "finish_reason", None))
        return {"text": text, "error": None, "tool_use": tu,
                "stop_reason": stop}


_IMPLS = {"anthropic": _AnthropicHost, "openai": _OpenAIHost,
          "gemini": _GeminiHost}

_ENV = {"anthropic": ["ANTHROPIC_API_KEY"],
        "openai": ["OPENAI_API_KEY"],
        "gemini": ["GOOGLE_API_KEY", "GEMINI_API_KEY"]}


class Host:
    """What `eval_harness.elicit` expects as its first argument."""

    def __init__(self, key: str):
        if key not in MODELS:
            raise ValueError(
                f"unknown model {key!r}. Known: {sorted(MODELS)}")
        self.key = key
        self.spec = MODELS[key]
        prov = self.spec["provider"]
        if not any(os.environ.get(v) for v in _ENV[prov]):
            raise SystemExit(
                f"{key} needs one of {_ENV[prov]} in the environment.")
        self._impl = _IMPLS[prov](key, self.spec)

    # -- the two methods elicit() calls --------------------------------------

    def reasoning_model(self) -> str:
        return self.spec.get("api_model", self.key)

    def llm(self, requests, max_concurrency: int = 8):
        """Fan out concurrently, returning results in the ORIGINAL order.

        elicit() zips the results against its own row list, so order is part
        of the contract - a result that came back out of order would silently
        attach a prediction to the wrong item.
        """
        out: list[Any] = [None] * len(requests)
        with cf.ThreadPoolExecutor(max_workers=max_concurrency) as ex:
            futs = {ex.submit(self._safe, r): i
                    for i, r in enumerate(requests)}
            for f in cf.as_completed(futs):
                out[futs[f]] = f.result()
        return out

    def _safe(self, req):
        try:
            return self._impl._one(req)
        except Exception as ex:
            # Never raise into elicit(): a failed row must be retained with
            # parsed=False, never dropped (EVAL_CONVENTIONS, "Unparsed rows").
            return {"text": "", "error": f"{type(ex).__name__}: {ex}",
                    "tool_use": None, "stop_reason": None}

    # -- provenance ---------------------------------------------------------

    def protocol_note(self) -> str:
        return self.spec["note"]

    def is_frozen_protocol(self) -> bool:
        """True only if BOTH convention rules were satisfiable as written."""
        return self.spec["thinking"] == "off" and self.spec["forced"]


def make_host(key: str) -> Host:
    return Host(key)


def protocol_table() -> str:
    """Human-readable record of every model's deviation, for the report."""
    w = max(len(k) for k in MODELS)
    lines = [f"{'model'.ljust(w)}  {'provider':10} {'thinking':9} "
             f"{'forced-tool':11} frozen?"]
    for k, s in MODELS.items():
        lines.append(
            f"{k.ljust(w)}  {s['provider']:10} {s['thinking']:9} "
            f"{str(s['forced']):11} "
            f"{'YES' if s['thinking']=='off' and s['forced'] else 'no'}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(protocol_table())
    print()
    for k in MODELS:
        print(f"--- {k}\n    {MODELS[k]['note']}")
