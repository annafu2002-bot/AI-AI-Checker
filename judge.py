"""Step 4: a *different* model checks whether the opinion supports the brief.

Core idea of AI-AI Checker: if one model drafted the brief, a model from a
different provider/family verifies it, so the two are less likely to share
the same blind spots. The verifier only sees (a) what the brief says and
(b) passages retrieved from the real opinion, and must quote its evidence.
That quote is then checked deterministically against the opinion text.

Reliability: temperature 0 where the provider allows it, structured JSON
output, and optional self-consistency (ask N times, take the majority, and
report how often the runs agreed).
"""
from __future__ import annotations

import json
import re
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field

import requests

from .quotes import QUOTE_FOUND, quote_match
from .retrieval import Passage

PROVIDERS = {
    # family label -> (default model id, help text). Model ids change often;
    # all are editable in the app sidebar.
    "Anthropic (Claude)": ("claude-sonnet-5-5", "console.anthropic.com"),
    "OpenAI (GPT)": ("gpt-6.2-sol", "platform.openai.com"),
    "Google (Gemini)": ("gemini-flash-latest", "aistudio.google.com"),
    # Any service with an OpenAI-style /chat/completions endpoint: OpenCode Go,
    # OpenRouter, Together, a local Ollama server, etc.
    "Other (OpenAI-compatible)": ("kimi-k3", "your provider's console"),
}

DEFAULT_BASE_URLS = {
    "Other (OpenAI-compatible)": "https://opencode.ai/inference/go/openai/v1",  # OpenCode Go
}

VERDICTS = ["SUPPORTED", "PARTIALLY_SUPPORTED", "NOT_SUPPORTED", "CONTRADICTED", "CANNOT_DETERMINE"]

SYSTEM_PROMPT = """You are a meticulous law clerk verifying citations in a legal brief.
You will receive (1) an excerpt from a brief that cites a case and (2) passages
retrieved from the actual text of that case's opinion.

Your job: decide whether the opinion passages support what the brief says the
case stands for. Judge ONLY against the passages provided. Do not rely on your
own memory of the case; if the passages don't address the point, answer
CANNOT_DETERMINE rather than guessing.

Check, where the brief makes them:
- holdings / legal propositions attributed to the case,
- facts of the case as described by the brief,
- characterizations in explanatory parentheticals (e.g. "(holding that ...)").

Verdicts:
- SUPPORTED: the passages clearly support the brief's description.
- PARTIALLY_SUPPORTED: roughly right but overstated, missing a key qualifier,
  or the cited point is dicta / a different issue.
- NOT_SUPPORTED: the passages do not say this, though they don't contradict it.
- CONTRADICTED: the passages say the opposite or something materially different.
- CANNOT_DETERMINE: the passages don't cover the point.

PIN CITES: if the brief cites specific page(s) and some passages are marked
"CITED PAGE", also say whether those cited-page passages themselves support the
point (pin_page_supports). Use null if no passage is marked CITED PAGE.

Respond with ONLY a JSON object, no other text:
{
  "claimed_proposition": "<one sentence: what the brief cites this case for>",
  "claim_type": "holding" | "fact" | "quotation" | "procedural" | "background",
  "verdict": "<one of the verdicts>",
  "confidence": <0.0-1.0>,
  "explanation": "<2-3 sentences, plain English, for a supervising attorney>",
  "evidence_quote": "<copy the most relevant sentence VERBATIM from the passages, or empty string>",
  "pin_page_supports": true | false | null
}"""


def _passage_header(i: int, p: Passage) -> str:
    where = ""
    if p.pages:
        where = f" — page {p.pages[0]}" if len(p.pages) == 1 else f" — pages {p.pages[0]}–{p.pages[-1]}"
    return f"[Passage {i + 1}{where}{' — CITED PAGE' if p.on_pin else ''}]"


def build_user_prompt(case_name: str, citation: str, mention_text: str, proposition: str,
                      surrounding: str, passages: list[Passage], pin_pages: list[int] | None = None) -> str:
    psg = "\n\n".join(f"{_passage_header(i, p)}\n{p.text}" for i, p in enumerate(passages))
    pin = (f"PIN CITE: the brief cites page(s) {', '.join(map(str, pin_pages))}.\n"
           if pin_pages else "")
    return f"""CITED CASE: {case_name or 'Unknown name'} — {citation}
THE SPECIFIC CITATION BEING CHECKED: "{mention_text}"
{pin}
TEXT IMMEDIATELY BEFORE THIS CITATION (most likely what it is cited for):
\"\"\"{proposition}\"\"\"

WIDER CONTEXT FROM THE BRIEF:
\"\"\"{surrounding}\"\"\"

PASSAGES FROM THE OPINION:
{psg}

Evaluate only the proposition supported by THIS citation."""


# ------------------------------------------------------------ providers ---


class LLMError(RuntimeError):
    pass


class LLMClient:
    USER_AGENT = "ai-ai-checker/1.0"

    def __init__(self, family: str, api_key: str, model: str | None = None, timeout: int = 90,
                 base_url: str | None = None, session_id: str | None = None):
        if family not in PROVIDERS:
            raise ValueError(f"Unknown provider {family}")
        if not api_key:
            raise ValueError(f"An API key for {family} is required.")
        self.family = family
        self.model = model or PROVIDERS[family][0]
        self.key = api_key
        self.timeout = timeout
        self._use_temperature = True
        self._use_json_mode = True
        self.base_url = (base_url or DEFAULT_BASE_URLS.get(family, "")).rstrip("/")
        # OpenCode Go requires a stable session ID per conversation (x-opencode-session) for routing
        # and prompt caching. Created here if the caller doesn't supply one, then reused for every
        # request this client makes. The web app passes one that lasts for the whole browser session.
        self.session_id = session_id or new_session_id()

    @property
    def label(self) -> str:
        return f"{self.family.split(' ')[0]} {self.model}"

    def complete(self, system: str, user: str) -> str:
        try:
            return self._call(system, user)
        except LLMError as e:
            # Some newer models reject sampling parameters; retry without.
            msg = str(e).lower()
            if self._use_temperature and "temperature" in msg:
                self._use_temperature = False
                return self.complete(system, user)
            if self._use_json_mode and ("response_format" in msg or "json" in msg):
                self._use_json_mode = False  # some compatible servers don't support JSON mode
                return self.complete(system, user)
            raise

    RETRY_STATUSES = {429, 500, 502, 503, 504}  # busy / rate-limited / temporary server errors
    RETRY_WAITS = (2, 5, 10, 20)                # seconds between attempts

    def _post(self, url: str, headers: dict, body: dict) -> dict:
        headers = {"User-Agent": self.USER_AGENT, **headers}
        last = ""
        for attempt in range(len(self.RETRY_WAITS) + 1):
            try:
                r = requests.post(url, headers=headers, json=body, timeout=self.timeout)
            except requests.RequestException as e:  # network hiccup: retry too
                last = f"network error: {e}"
            else:
                if r.status_code < 400:
                    return r.json()
                last = f"{r.status_code}: {r.text[:400]}"
                if r.status_code not in self.RETRY_STATUSES:
                    raise LLMError(f"{self.family} API error {last}")
            if attempt < len(self.RETRY_WAITS):
                wait = self.RETRY_WAITS[attempt]
                try:  # honour the server's Retry-After header when it sends one
                    wait = min(60, max(wait, int(r.headers.get("Retry-After", wait))))
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(wait)
        raise LLMError(f"{self.family} API error {last} — the service is busy or rate-limiting; tried "
                       f"{len(self.RETRY_WAITS) + 1} times. Wait a minute and try again, or switch to a less busy "
                       "model (for Gemini, e.g. gemini-flash-lite-latest).")

    def _call(self, system: str, user: str) -> str:
        if self.family.startswith("Anthropic"):
            body = {"model": self.model, "max_tokens": 1200, "system": system,
                    "messages": [{"role": "user", "content": user}]}
            if self._use_temperature:
                body["temperature"] = 0
            data = self._post("https://api.anthropic.com/v1/messages",
                              {"x-api-key": self.key, "anthropic-version": "2023-06-01",
                               "content-type": "application/json"}, body)
            return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        if self.family.startswith("OpenAI") or self.family.startswith("Other"):
            body = {"model": self.model,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            if self._use_json_mode:
                body["response_format"] = {"type": "json_object"}
            if self._use_temperature:
                body["temperature"] = 0
            base = "https://api.openai.com/v1" if self.family.startswith("OpenAI") else self.base_url
            if not base:
                raise LLMError("No base URL set for the OpenAI-compatible provider.")
            headers = {"Authorization": f"Bearer {self.key}"}
            if self.family.startswith("Other"):
                headers["x-opencode-session"] = self.session_id  # ignored by other compatible servers
            data = self._post(f"{base}/chat/completions", headers, body)
            try:
                return data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError):
                raise LLMError(f"Unexpected response from {base}: {str(data)[:300]}")
        # Google Gemini (temperature is deprecated for current Gemini models)
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"responseMimeType": "application/json"}}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        data = self._post(url, {"x-goog-api-key": self.key}, body)
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts)


def new_session_id() -> str:
    return f"ai-ai-checker-{uuid.uuid4()}"


def test_connection(client: "LLMClient") -> str:
    """Tiny request to confirm the key, URL and model work. Returns the reply."""
    return client.complete('Reply with only this JSON: {"ok": true}', "Connection test.")[:200]


# --------------------------------------------------------------- judging ---


@dataclass
class Verdict:
    verdict: str
    confidence: float
    claimed_proposition: str
    claim_type: str
    explanation: str
    evidence_quote: str
    evidence_verified: bool | None  # did the evidence quote really appear in the opinion?
    agreement: float  # share of self-consistency runs agreeing with the majority
    runs: list[str] = field(default_factory=list)
    model: str = ""
    error: str | None = None
    pin_supports: bool | None = None  # do the cited-page passages themselves support the point?


def parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError("Model did not return JSON")
    data = json.loads(m.group(0))
    v = str(data.get("verdict", "")).upper().replace(" ", "_")
    data["verdict"] = v if v in VERDICTS else "CANNOT_DETERMINE"
    try:
        data["confidence"] = max(0.0, min(1.0, float(data.get("confidence", 0.5))))
    except (TypeError, ValueError):
        data["confidence"] = 0.5
    return data


class Judge:
    """Wraps an LLMClient with the verification prompt and self-consistency."""

    def __init__(self, client: LLMClient, samples: int = 1):
        self.client = client
        self.samples = max(1, samples)

    @property
    def label(self) -> str:
        return self.client.label

    def verify(self, case_name: str, citation: str, mention_text: str, proposition: str,
               surrounding: str, passages: list[Passage], opinion_text: str,
               pin_pages: list[int] | None = None) -> Verdict:
        prompt = build_user_prompt(case_name, citation, mention_text, proposition, surrounding, passages,
                                   pin_pages if any(p.on_pin for p in passages) else None)
        outputs, errors = [], []
        for _ in range(self.samples):
            try:
                outputs.append(parse_json(self.client.complete(SYSTEM_PROMPT, prompt)))
            except Exception as e:  # noqa: BLE001 - surface any provider failure in the report
                errors.append(str(e))
        if not outputs:
            return Verdict("CANNOT_DETERMINE", 0.0, "", "", "Verifier model call failed.", "",
                           None, 0.0, [], self.label, error="; ".join(errors)[:500])
        counts = Counter(o["verdict"] for o in outputs)
        majority, n = counts.most_common(1)[0]
        best = next(o for o in outputs if o["verdict"] == majority)
        evidence = str(best.get("evidence_quote") or "").strip()
        verified = None
        if evidence:
            verified = quote_match(evidence, opinion_text) >= QUOTE_FOUND
        return Verdict(
            verdict=majority,
            confidence=float(best["confidence"]),
            claimed_proposition=str(best.get("claimed_proposition", "")),
            claim_type=str(best.get("claim_type", "")),
            explanation=str(best.get("explanation", "")),
            evidence_quote=evidence,
            evidence_verified=verified,
            agreement=n / len(outputs),
            runs=[o["verdict"] for o in outputs],
            model=self.label,
            pin_supports=best.get("pin_page_supports") if isinstance(best.get("pin_page_supports"), bool) else None,
        )
