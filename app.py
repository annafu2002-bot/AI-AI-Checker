"""AI-AI Checker — web app.

Run locally:   streamlit run app.py
"""
from __future__ import annotations

import html
import os
from urllib.parse import quote_plus
from pathlib import Path

import streamlit as st

from checker.courtlistener import CourtListenerClient
from checker.demo import DemoJudge, DemoSource
from checker.export import ICON, LABEL, to_csv, to_json, to_markdown
from checker.extract import load_text
from checker.judge import DEFAULT_BASE_URLS, PROVIDERS, Judge, LLMClient, new_session_id, test_connection
from checker.pipeline import RANK, apply_confirmations, check_brief, inaccessible, merge_reports
from checker.uploads import best_match

ROOT = Path(__file__).parent
SAMPLE = (ROOT / "demo" / "sample_brief.txt").read_text()
COLORS = {"RED": "#f8d0cc", "YELLOW": "#fbeab0", "GREEN": "#cfeccf", "GRAY": "#e3e3e3"}
KEY_NAMES = {"Anthropic (Claude)": "ANTHROPIC_API_KEY", "OpenAI (GPT)": "OPENAI_API_KEY",
             "Google (Gemini)": "GEMINI_API_KEY", "Other (OpenAI-compatible)": "OPENAI_COMPAT_API_KEY"}

st.set_page_config(page_title="AI-AI Checker", page_icon="⚖️", layout="wide")


def provider_session() -> str:
    """One session ID per browser session, created on first use and reused for every request."""
    if "provider_session_id" not in st.session_state:
        st.session_state["provider_session_id"] = new_session_id()
    return st.session_state["provider_session_id"]


def secret(name: str) -> str:
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:  # noqa: BLE001 - no secrets file
        pass
    return os.environ.get(name, "")


# ------------------------------------------------------------- sidebar ---
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Mode", ["Demo (offline sample)", "Live"],
                    help="Demo uses saved data for the sample brief, so it runs without internet or API keys.")
    live = mode == "Live"

    st.subheader("1 · Who drafted the brief?")
    drafter = st.selectbox("Drafting AI (if known)",
                           ["Unknown", "Anthropic (Claude)", "OpenAI (GPT)", "Google (Gemini)",
                            "Other / in-house tool", "No AI used"])

    st.subheader("2 · Neutral verifier model")
    others = [p for p in PROVIDERS if p != drafter]
    verifier_family = st.selectbox("Verifier provider", others,
                                   help="AI-AI Checker uses a model from a different company than the one that "
                                        "drafted the brief, so the two are less likely to share blind spots.")
    base_url = None
    if verifier_family.startswith("Other"):
        base_url = st.text_input("API base URL", secret("OPENAI_COMPAT_BASE_URL") or DEFAULT_BASE_URLS[verifier_family],
                                 help="Pre-filled for OpenCode Go. If Test connection fails, try https://opencode.ai/zen/go/v1 or "
                                      "check the endpoint shown in your OpenCode Console. For OpenRouter use "
                                      "https://openrouter.ai/api/v1; for a local Ollama server use "
                                      "http://localhost:11434/v1.")
        st.caption("Pick a model from a *different company* than the drafting AI (e.g. Kimi, GLM, Qwen or "
                   "DeepSeek if the brief came from ChatGPT or Claude).")
        sid = provider_session()
        st.caption(f"Session: `…{sid[-8:]}` (sent as `x-opencode-session`, reused until you close this tab)")
        if st.button("Start new session", use_container_width=True):
            st.session_state["provider_session_id"] = new_session_id()
            st.rerun()
    model = st.text_input("Model ID", PROVIDERS[verifier_family][0],
                          help="Model names change often; edit if the provider has retired this one. "
                               "If Gemini says it's busy (error 503), try gemini-flash-lite-latest.")
    api_key = st.text_input(f"{verifier_family} API key", secret(KEY_NAMES[verifier_family]), type="password",
                            help=f"Get one at {PROVIDERS[verifier_family][1]}. Leave blank in demo mode to use "
                                 "cached answers.")
    if st.button("Test connection", disabled=not api_key, use_container_width=True):
        try:
            reply = test_connection(LLMClient(verifier_family, api_key, model, base_url=base_url,
                                              session_id=provider_session()))
            st.success(f"Connected. Model replied: {reply}")
        except Exception as e:  # noqa: BLE001
            st.error(f"Connection failed: {e}")
    samples = st.slider("Self-consistency runs", 1, 5, 1,
                        help="Ask the verifier this many times and take the majority. Disagreement between runs "
                             "is shown and downgrades the result to 'needs review'.")
    max_checks = st.number_input("Max model checks per brief", 1, 200, 40)

    st.subheader("3 · Case law database")
    cl_token = st.text_input("CourtListener API token", secret("COURTLISTENER_TOKEN"), type="password",
                             disabled=not live, help="Free at courtlistener.com → Profile → Developer tools.")

    st.caption("Only citation strings are sent to CourtListener. The verifier model receives the sentences "
               "around each citation, so don't upload privileged material to a provider your firm hasn't approved.")

# ---------------------------------------------------------------- header ---
st.title("⚖️ AI-AI Checker")
st.markdown("Checks the case citations in a brief: **does the case exist, is it the case named, does the quote "
            "appear, and does the opinion actually say what the brief claims?** A second, independent AI model "
            "reads the real opinion text to check holdings and facts.")

# ----------------------------------------------------------------- input ---
if "brief_text" not in st.session_state:
    st.session_state["brief_text"] = SAMPLE

col_in, col_opts = st.columns([3, 1])
with col_opts:
    upload = st.file_uploader("Upload brief", type=["pdf", "docx", "txt", "md"])
    if upload is not None and st.session_state.get("loaded_file") != (upload.name, upload.size):
        st.session_state["brief_text"] = load_text(upload.getvalue(), upload.name)
        st.session_state["loaded_file"] = (upload.name, upload.size)
    if st.button("Load sample brief", use_container_width=True):
        st.session_state["brief_text"] = SAMPLE
with col_in:
    text = st.text_area("Brief text (paste, or upload a PDF / Word file)", height=260, key="brief_text")

if not live and text.strip() != SAMPLE.strip():
    st.info("Demo mode only has saved data for the sample brief. Other citations will show as not found, so "
            "switch to **Live** to check your own documents.")

run = st.button("Check citations", type="primary", use_container_width=True)

st.session_state.setdefault("uploads", {})        # case_id -> (opinion text, file name)
st.session_state.setdefault("confirmed_ids", set())  # case_ids the user confirmed in Westlaw/Lexis


def build_source_and_judge():
    source = CourtListenerClient(cl_token, cache_dir=ROOT / ".cache" / "courtlistener") if live else DemoSource()
    if api_key:
        judge = Judge(LLMClient(verifier_family, api_key, model, base_url=base_url,
                                session_id=provider_session()), samples=samples)
    elif not live:
        judge = DemoJudge()
    else:
        judge = None
    return source, judge


def run_check(brief: str, only_ids: set[str] | None = None, label: str = "Starting…"):
    source, judge = build_source_and_judge()
    bar = st.progress(0.0, label)
    rep = check_brief(brief, source, judge, max_llm_checks=int(max_checks),
                      uploads=st.session_state["uploads"], only_ids=only_ids,
                      progress=lambda f, m: bar.progress(min(1.0, f), m))
    bar.empty()
    return rep


if run:
    if drafter == verifier_family:
        st.warning("The verifier is from the same company as the drafting model; errors may be correlated.")
    try:
        if st.session_state.get("checked_text") != text:  # new brief: forget uploads/confirmations
            st.session_state["uploads"], st.session_state["confirmed_ids"] = {}, set()
        st.session_state["report_raw"] = run_check(text)
        st.session_state["checked_text"] = text
    except Exception as e:  # noqa: BLE001
        st.error(f"Check failed: {e}")

raw = st.session_state.get("report_raw")
if not raw:
    st.stop()
report = apply_confirmations(raw, st.session_state["confirmed_ids"])
missing = inaccessible(report)

# --------------------------------------------------------------- results ---
st.divider()
overall_msg = {"RED": "Problems found. Do not file until the red items are fixed.",
               "YELLOW": "No fabricated citations detected, but some items need review.",
               "GRAY": "Some citations could not be verified automatically.",
               "GREEN": "All checked citations passed."}[report.overall]
st.subheader(f"{ICON[report.overall]} {overall_msg}")
cols = st.columns(4)
for col, lvl in zip(cols, ["RED", "YELLOW", "GRAY", "GREEN"]):
    col.metric(f"{ICON[lvl]} {LABEL[lvl]}", report.counts.get(lvl, 0))
for n in report.notes:
    st.warning(n)
if missing:
    st.info(f"**{len(missing)} cited case(s) couldn't be retrieved from free sources.** See the "
            "**Couldn't access** tab to confirm them in Westlaw/Lexis or upload a copy of the opinion.")
st.caption(f"Verifier: {report.verifier or 'none'}" + ("  ·  Demo mode: opinion text is an abridged stand-in; "
                                                       "see README." if not live else ""))

TAB_LABELS = ["Citations", "Couldn't access", "Annotated brief", "Download report"]
try:  # remember the open tab across reruns (e.g. after uploading a file)
    tab_cases, tab_missing, tab_brief, tab_export = st.tabs(TAB_LABELS, key="results_tab", on_change="rerun")
except TypeError:  # older Streamlit without stateful tabs
    tab_cases, tab_missing, tab_brief, tab_export = st.tabs(TAB_LABELS)

with tab_cases:
    for i, c in enumerate(sorted(report.cases, key=lambda c: -RANK[c.level])):
        title = f"{ICON[c.level]} {c.case_name_in_brief or '(no name)'} — {c.citation}"
        with st.expander(title, expanded=c.level in ("RED", "YELLOW")):
            src = c.source or "not retrieved"
            if c.pagination:
                src += f" · {c.pagination}"
            if c.confirmed_manually:
                src += " · existence confirmed by you in Westlaw/Lexis"
            st.caption(f"Opinion source: {src}")
            if c.matched_case:
                mc = c.matched_case
                st.markdown(f"**Case at this citation:** [{mc['case_name']}]({mc['url']}) · decided "
                            f"{mc['date_filed'] or 'n/a'}")
            for f in c.findings:
                st.markdown(f"{ICON[f.level]} **{f.check.title()}** — {f.message}")
            for m in c.mentions:
                pin = f" · pin cite: {m.pin_cite}" if m.pin_cite else ""
                st.markdown(f"---\n**{m.matched_text}** ({m.kind} cite{pin}) {ICON[m.level]}")
                st.markdown(f"> {html.escape(m.proposition[:600]) or '_(no text before citation)_'}")
                for f in m.findings:
                    st.markdown(f"{ICON[f.level]} **{f.check.title()}** — {f.message}")
                v = m.verdict
                if v and v.get("evidence_quote"):
                    ok = v.get("evidence_verified")
                    badge = "✅ found in opinion" if ok else "⚠️ not found in opinion" if ok is False else ""
                    st.markdown(f"**Verifier's evidence** {badge}: _“{v['evidence_quote']}”_")
                if m.passages and st.toggle("Show retrieved opinion passages", key=f"p_{c.case_id}_{m.mention_id}"):
                    for j, p in enumerate(m.passages, 1):
                        st.caption(f"Passage {j}")
                        st.text(p)

with tab_missing:
    st.markdown(f"**{len(missing)} case(s)** couldn't be retrieved from free, public sources, so **what the brief cites them "
                "for hasn't been checked**. For each one you can:\n"
                "1. **Confirm it exists** by looking it up yourself in Westlaw or Lexis, then tick the box.\n"
                "2. **Upload a copy of the opinion** below so the app can check names, quotes and holdings.")
    if not missing:
        st.success("Every cited case was retrieved and checked.")
    for c in missing:
        q = quote_plus(f'"{c.citation}"')
        with st.container(border=True):
            st.markdown(f"{ICON[c.level]} **{c.case_name_in_brief or '(no name)'}**, {c.citation}"
                        + (f" ({c.year_in_brief})" if c.year_in_brief else ""))
            st.caption(c.access_reason or "Opinion text not available.")
            st.markdown(f"Search free sources: [Google Scholar](https://scholar.google.com/scholar?hl=en&as_sdt=2006&q={q}) · "
                        f"[CourtListener](https://www.courtlistener.com/?q={q})")
            ticked = st.checkbox("I looked this up in Westlaw/Lexis and the case exists",
                                 value=c.case_id in st.session_state["confirmed_ids"], key=f"conf_{c.case_id}")
            if ticked != (c.case_id in st.session_state["confirmed_ids"]):
                st.session_state["confirmed_ids"] ^= {c.case_id}
                st.rerun()
    if missing:
        st.markdown("**Citation list** (copy into Westlaw's or Lexis's search box to look them up together):")
        st.code("\n".join(f"{c.citation}" for c in missing), language=None)

    st.divider()
    st.subheader("Upload opinions")
    st.markdown("Upload a PDF, Word or text copy of any opinion above. The app matches each file to its "
                "citation; change the match if it guessed wrong.")
    st.warning("Use copies from **public sources**, such as court websites, Google Scholar or govinfo.gov. "
               "Don't upload PDFs downloaded from Westlaw or Lexis: their terms don't allow putting their "
               "materials into outside AI tools.")
    files = st.file_uploader("Opinion files", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True,
                             key="opinion_files")
    texts = st.session_state.setdefault("upload_texts", {})
    options = {c.case_id: f"{c.case_name_in_brief or '(no name)'}, {c.citation}" for c in report.cases}
    assignments = {}
    for f in files or []:
        fkey = f"{f.name}:{f.size}"
        if fkey not in texts:
            try:
                texts[fkey] = load_text(f.getvalue(), f.name)
            except Exception as e:  # noqa: BLE001
                st.error(f"Couldn't read {f.name}: {e}")
                continue
        doc = texts[fkey]
        guess, score = best_match(doc, report.cases)
        ids = ["__none__", *options]
        choice = st.selectbox(f"📄 {f.name}: which citation is this?", ids,
                              index=ids.index(guess) if guess in ids else 0,
                              format_func=lambda k: "— choose a citation —" if k == "__none__" else options[k],
                              key=f"assign_{fkey}")
        if not doc.strip():
            st.caption("⚠️ No text found in this file (it may be a scanned image). Try a text-based PDF.")
        elif guess is not None and choice == guess:
            st.caption(f"Matched automatically ({score:.0f}% confidence).")
        if choice != "__none__" and doc.strip():
            assignments[choice] = (doc, f.name)

    if st.button("Check uploaded opinions", type="primary", disabled=not assignments, use_container_width=True):
        try:
            st.session_state["uploads"].update(assignments)
            upd = run_check(st.session_state["checked_text"], only_ids=set(assignments), label="Checking uploads…")
            st.session_state["report_raw"] = merge_reports(st.session_state["report_raw"], upd)
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Check failed: {e}")

    done = {cid: lbl for cid, (_, lbl) in st.session_state["uploads"].items() if cid in options}
    if done:
        st.markdown("**Checked from your uploads:**")
        for cid, lbl in done.items():
            c1, c2 = st.columns([4, 1])
            case = next(c for c in report.cases if c.case_id == cid)
            c1.markdown(f"{ICON[case.level]} {options[cid]} ← `{lbl}`")
            if c2.button("Remove", key=f"rm_{cid}"):
                st.session_state["uploads"].pop(cid, None)
                upd = run_check(st.session_state["checked_text"], only_ids={cid}, label="Re-checking…")
                st.session_state["report_raw"] = merge_reports(st.session_state["report_raw"], upd)
                st.rerun()

with tab_brief:
    spans = sorted(((m.start, m.end, c.level if c.level in ("RED", "GRAY") and m.level == "GRAY" else m.level,
                     c.citation) for c in report.cases for m in c.mentions), key=lambda x: x[0])
    out, pos = [], 0
    for s, e, lvl, cite in spans:
        if s < pos:
            continue
        out.append(html.escape(report.text[pos:s]))
        out.append(f'<mark style="background:{COLORS[lvl]};padding:1px 3px;border-radius:3px" '
                   f'title="{html.escape(cite)}: {LABEL[lvl]}">{html.escape(report.text[s:e])}</mark>')
        pos = e
    out.append(html.escape(report.text[pos:]))
    st.html('<div style="white-space:pre-wrap;font-family:Georgia,serif;line-height:1.6;max-height:600px;'
            f'overflow-y:auto;border:1px solid #ddd;padding:1rem;border-radius:6px">{"".join(out)}</div>')
    st.caption("Highlight colours: red = likely fabricated or misrepresented · yellow = review · "
               "grey = couldn't verify · green = verified. Hover over a citation for details.")

with tab_export:
    st.download_button("Report (Markdown)", to_markdown(report), "citation_report.md", "text/markdown")
    st.download_button("Findings (CSV)", to_csv(report), "citation_findings.csv", "text/csv")
    st.download_button("Full results (JSON)", to_json(report), "citation_results.json", "application/json")

st.caption("Research prototype for Law & AI (Columbia Law School). Not legal advice; a green result does not "
           "replace reading the authority.")
