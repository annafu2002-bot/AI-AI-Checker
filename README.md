# AI-AI Checker

**AI-AI Checker addresses case hallucination in AI legal tools. It uses a neutral, different model to check the case names, facts and holdings cited in briefs and other legal writing.**

Prototype for Law and Artificial Intelligence (Law L9985), Columbia Law School, Autumn 2026.

---

## What it does

Paste or upload a brief (PDF, Word or text). For every case citation, the app runs these checks:

| # | Check | How | Catches |
|---|---|---|---|
| 1 | **Find citations** | eyecite (Free Law Project's rule-based parser), incl. short cites and *Id.* | — |
| 2 | **Does the case exist?** | CourtListener citation-lookup API | Invented cases (*Mata v. Avianca*'s *Varghese*) |
| 3 | **Is it the case named?** | Party-by-party fuzzy name match against the case at that cite | Real reporter cite attached to an invented case name |
| 4 | **Does the quote appear?** | Fuzzy string matching against full opinion text | Fabricated or altered quotations |
| 4b | **Is it on the cited page?** | Reporter page numbers in the opinion text (CourtListener's star pagination, or "*405" markers in uploaded copies) locate each quote and mark which passages lie on the pin-cited page | Wrong pin cites, e.g. a real quote cited to the wrong page |
| 5 | **Does the case say that?** | A **different** LLM reads the most relevant opinion passages and rules: supported / partially / not supported / contradicted / can't tell | Real case cited for a holding or facts it doesn't contain |

**Cases the free database doesn't have.** The first pass uses only free, public case law (CourtListener). Anything it can't retrieve, such as Westlaw-only "WL" cites, unpublished decisions or citations that don't exist, appears in the **Couldn't access** tab with:
- the reason it couldn't be retrieved, plus one-click searches of Google Scholar and CourtListener;
- a checkbox to record that **you** confirmed the case exists in Westlaw or Lexis. This proves existence only, so the case moves from red to grey, never to green;
- a citation list to paste into Westlaw's or Lexis's search box;
- an **upload area** for copies of the opinions. Each file is matched to its citation automatically, by reporter cite and party names, and you can override the match. Then the case gets the full name, quote and holding checks, and the report records "Opinion source: Uploaded: file.pdf".

Upload copies from **public sources** (court websites, Google Scholar, govinfo.gov), not PDFs downloaded from Westlaw or Lexis. Lexis's terms prohibit putting its materials into outside AI tools, and the app doesn't log into either service on your behalf, which both services' terms also restrict.

Each case gets a flag:
- 🔴 likely fabricated or misrepresented
- 🟡 needs review
- ⚪ couldn't verify automatically
- 🟢 checks passed

You get an annotated copy of the brief and can download the report as Markdown, CSV or JSON.

### Why a *different* model?

If the same model family that drafted a brief also checks it, the two tend to share blind spots and make correlated errors. The app asks which AI drafted the brief and defaults the verifier to a model from another company. It also builds in four further safeguards:

- **Grounding:** the verifier sees only passages retrieved from the real opinion and is told not to rely on memory.
- **Checking the checker:** it must quote its evidence, and that quote is matched against the opinion text. If the quote isn't there, the verdict is downgraded.
- **Self-consistency:** optionally, the verifier is asked N times. Disagreement between runs is shown and downgrades the result.
- **Comparing models:** `eval/run_eval.py --compare` measures how often two different verifier models agree (Cohen's κ).

## Course methods used

| Syllabus topic | Where it shows up |
|---|---|
| Using LLMs for Legal Analysis (Oct 13): prompting, classification, extraction, comparison with traditional methods, reliability/reproducibility | Verifier prompt is a structured 5-way classification. Rule-based eyecite and fuzzy matching are the "traditional" baseline layer; the LLM handles what rules can't. Temperature 0, JSON output, self-consistency runs. |
| k-NN algorithms (Nov 12) | Retrieval: TF-IDF vectors and cosine similarity pick the *k* nearest opinion passages to the brief's proposition (retrieval-augmented generation). |
| Explainability & Transparency (Nov 5) | Every flag has a plain-English reason. Verdicts show the evidence quote and the retrieved passages, so a lawyer can see *why*. |
| Privacy & Data Protection (Oct 15) | Only bare citation strings go to CourtListener. Only the sentences around each citation go to the verifier, never the whole brief. |
| Legal Tech & AI in Legal Practice (Oct 22) | Responds to the lawyer-competence and candor problems in *Mata v. Avianca* and to ethics opinions on lawyers' use of generative AI. |
| Regulatory Design (Nov 19) | Discussion point: should courts require verification tools or certifications (standing orders), or regulate AI drafting tools before deployment? |

---

## Easiest way to run (no terminal)

1. Install Python 3.10 or newer from python.org/downloads (one time only). On Windows, tick **"Add python.exe to PATH"**.
2. Unzip this folder.
3. Double-click the launcher for your computer:
   - **Mac:** `Start AI-AI Checker (Mac).command`. The first time, macOS may say it's from an unidentified developer. If so, **right-click → Open → Open**.
   - **Windows:** `Start AI-AI Checker (Windows).bat`. If a blue "Windows protected your PC" box appears, click **More info → Run anyway**.
4. The first launch takes 1–2 minutes to set up. Later launches take seconds. Your browser opens the app. Close the black window to stop it.

## Quick start (terminal)

Requires Python 3.10+.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The browser opens at http://localhost:8501. The app starts in **Demo** mode with the sample brief: click **Check citations**. No internet or API keys are needed.

### Live mode (your own briefs)

You need two free or cheap keys:

1. **CourtListener token** (free): create an account at courtlistener.com, then go to Profile → Developer Tools → API token.
2. **One LLM API key** for the verifier: Anthropic, OpenAI or Google Gemini. A brief with 30 citations costs a few cents to check.

Enter them in the sidebar, or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill it in. Then switch the sidebar to **Live**.

**Using a subscription service instead (e.g. OpenCode Go):** choose **Other (OpenAI-compatible)** as the verifier provider. The base URL is pre-filled for OpenCode Go (`https://opencode.ai/inference/go/openai/v1`). Enter a model ID from your OpenCode Console (e.g. `kimi-k3` or `glm-5.3`) and your OpenCode API key, then click **Test connection**. If the test fails, try the base URL `https://opencode.ai/zen/go/v1`. The same option works for OpenRouter or a local Ollama server. Models from labs other than OpenAI, Anthropic and Google (Kimi, GLM, Qwen, DeepSeek) make a good "neutral" verifier for briefs drafted with ChatGPT or Claude.

> Model names change often. If a provider returns "model not found", edit the **Model ID** box in the sidebar. The defaults are `claude-sonnet-5-5`, `gpt-6.2-sol` and `gemini-flash-latest`.

### Put it online (a link for your professors)

1. Push this folder to a GitHub repository. `.gitignore` already excludes your secrets.
2. Go to share.streamlit.io, choose **Create app**, and pick the repo with `app.py` as the main file.
3. Under **Advanced settings → Secrets**, paste the contents of your `secrets.toml`.
4. Deploy. Anyone with the link can use it, so consider leaving the LLM key blank there and having users enter their own in the sidebar.

## Testing and evaluation

```bash
python -m pytest -q                      # 30 unit tests (no network needed)
python eval/run_eval.py --mode demo      # evaluation pipeline on demo items (offline)

# real evaluation (needs keys as environment variables)
export COURTLISTENER_TOKEN=... OPENAI_API_KEY=... GEMINI_API_KEY=...
python eval/run_eval.py --mode live --provider "OpenAI (GPT)" --compare "Google (Gemini)" --samples 3

# with an OpenAI-compatible subscription such as OpenCode Go
export OPENAI_COMPAT_API_KEY=...
python eval/run_eval.py --mode live --provider "Other (OpenAI-compatible)" --model kimi-k3 \
    --compare "Google (Gemini)"
```

`eval/test_set.jsonl` holds labeled examples:
- `fabricated` (taken from the *Mata v. Avianca* sanctions opinion)
- `wrong_pin` (a real quote cited to the wrong page; flagged yellow, so it counts in the lenient score)
- `misattributed`, `misquoted` and `mischaracterized` (constructed errors on well-known cases)
- `accurate`

The script reports precision, recall and F1 (strict = red only; lenient = red or yellow), recall by error type, the share of citations it couldn't verify, and inter-model agreement. Per-item results go to `eval/results.csv` for error analysis.

**The demo-mode numbers are not a result.** Demo mode uses cached answers written for those items. For the memo, run live mode and grow the test set to at least 50–100 citations. Good sources are the cases in Damien Charlotin's AI Hallucination Cases database and citations from real briefs you can confirm by hand.

## Known limitations (for the memo)

- **Coverage:** citations to Westlaw/Lexis (`WL`, `LEXIS`), many unpublished decisions and some public-domain formats can't be checked against free databases. They show ⚪ grey in the **Couldn't access** tab until you confirm them by hand or upload a public copy. Two of the *Mata* fakes were WL cites. A fabricated case can't be "uploaded", so it stays flagged unless a human confirms it exists.
- **Statutes, regulations and secondary sources** aren't checked.
- **Pin cites** are checked only when the copy of the opinion has reporter page numbers. Many CourtListener opinions do; court-website PDFs usually don't. The report says "Pin page … not checked" in that case, as a note that doesn't change the colour. Only the reporter in the full citation is checked (not parallel reporters), and Westlaw/Lexis star pages ("at *3") can't be checked. For quotes the check is exact; for paraphrased propositions it relies on the verifier model's reading of the cited-page passages.
- **Extraction:** the proposition a citation supports is taken from the text just before it. Complex string cites or cites in footnotes can give the verifier the wrong sentence.
- **The verifier is still an LLM.** It can be wrong in both directions. "Not supported" can mean the support is in a passage that wasn't retrieved. Bad law (overruled or abrogated cases) isn't detected, because there is no citator.
- **Name matching** uses heuristics. Unusual Bluebook abbreviations can cause false yellow flags.
- **Demo data:** the opinion text in demo mode is an abridged, partly paraphrased stand-in. Live mode uses full CourtListener text.
- **Confidentiality:** brief excerpts are sent to the chosen LLM provider. Firms should only use providers whose data terms they've approved (ABA Model Rule 1.6).

## Project layout

```
app.py                  Streamlit web app
checker/extract.py      load PDF/DOCX, find citations, context for each
checker/courtlistener.py  existence lookup + opinion text (cached)
checker/retrieval.py    k-NN / TF-IDF passage retrieval
checker/quotes.py       quotation matching
checker/judge.py        verifier LLM (Anthropic / OpenAI / Gemini), prompt, self-consistency
checker/pipeline.py     runs the checks, assigns flags
checker/uploads.py      match uploaded opinions to citations
checker/pages.py        reporter page numbers in opinions; pin-cite parsing
checker/export.py       Markdown / CSV / JSON report
checker/demo.py         offline demo data
demo/sample_brief.txt   illustrative brief with planted errors
eval/                   labeled test set + evaluation script
tests/                  unit tests
```

## AI use disclosure

Per the Class AI Use Policy, list in your memo the AI tools used to build this project, including the AI assistant that helped write this code (Claude, by Anthropic) and the verifier models you ran in your evaluation.
