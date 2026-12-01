"""Run with:  python -m pytest -q"""
import json
from pathlib import Path

import pytest

from checker import judge as judge_mod
from checker.courtlistener import CourtListenerClient, opinion_json_to_text
from checker.demo import DemoJudge, DemoSource
from checker.extract import extract_citations
from checker.judge import Judge, LLMClient, parse_json
from checker.pipeline import _name_score, check_brief
from checker.quotes import quote_match
from checker.retrieval import top_passages

SAMPLE = (Path(__file__).parents[1] / "demo" / "sample_brief.txt").read_text()


# ---------------------------------------------------------- extraction ---
def test_extracts_all_cases_and_resolves_short_and_id_cites():
    _, cases = extract_citations(SAMPLE)
    keys = [c.key for c in cases]
    assert keys == ["525 U.S. 155", "470 U.S. 392", "516 U.S. 217", "925 F.3d 1339", "499 U.S. 530",
                    "2019 WL 4639462"]
    saks = cases[1]
    assert [m.kind for m in saks.mentions] == ["full", "id", "id"]
    assert [m.pin_cite for m in saks.mentions] == ["405", "at 396", "at 406"]
    assert "any injury" in saks.mentions[2].proposition_window
    assert [m.kind for m in cases[0].mentions] == ["full", "short"]
    assert cases[0].year == "1999"
    assert cases[3].court_hint == "11th Cir."


def test_parenthetical_does_not_leak_into_next_citation():
    _, cases = extract_citations(SAMPLE)
    martinez = cases[-1].mentions[0]
    assert "bankruptcy filing" not in martinez.proposition_window
    assert "bankruptcy filing" in cases[4].mentions[0].proposition_window


# -------------------------------------------------------------- checks ---
def test_quote_matching():
    src = "We conclude that liability arises only if a passenger's injury is caused by an unexpected or unusual event."
    assert quote_match("an unexpected or unusual event", src) == 100
    assert quote_match("caused by an [ ] unexpected . . . event", src) >= 90
    assert quote_match("its provisions must be read liberally in their favor", src) < 75


@pytest.mark.parametrize("brief,actual,ok", [
    ("Miller v. United Airlines, Inc.", "Eastern Airlines, Inc. v. Floyd", False),
    ("United States v. Smith", "United States v. Jones", False),
    ("NLRB v. Jones & Laughlin Steel Corp.", "National Labor Relations Board v. Jones & Laughlin Steel Corp.", True),
    ("Zicherman v. Korean Air Lines Co.", "Zicherman v. Korean Air Lines Co., Ltd.", True),
])
def test_name_matching(brief, actual, ok):
    assert (_name_score(brief, {"case_name": actual}) >= 80) is ok


def test_retrieval_ranks_relevant_passage_first():
    op = "\n\n".join(["Facts about the flight and the weather." * 5,
                      "We hold that the limitations period is not tolled by a bankruptcy stay." * 3,
                      "Costs are awarded to the respondent." * 5])
    best = max(top_passages(op, "bankruptcy stay tolls limitations period", k=3), key=lambda p: p.score)
    assert "bankruptcy" in best.text


# --------------------------------------------------- end-to-end (demo) ---
def test_demo_pipeline_flags_every_planted_error():
    r = check_brief(SAMPLE, DemoSource(), DemoJudge())
    by = {c.citation: c for c in r.cases}
    assert by["925 F.3d 1339"].level == "RED"                       # fabricated case
    assert any(f.check == "name" and f.level == "RED" for f in by["499 U.S. 530"].findings)  # wrong name
    assert any(f.check == "quote" and f.level == "RED"
               for m in by["516 U.S. 217"].mentions for f in m.findings)                    # fake quote
    saks = by["470 U.S. 392"]
    assert saks.mentions[0].level == "GREEN" and saks.mentions[2].level == "RED"           # misstated holding
    assert saks.mentions[1].level == "YELLOW"                                               # wrong pin page
    assert by["2019 WL 4639462"].level == "GRAY"                    # unverifiable reporter
    assert by["525 U.S. 155"].level == "GREEN"                      # real and supported
    assert r.overall == "RED"


def test_no_judge_mode_notes_limitation():
    r = check_brief(SAMPLE, DemoSource(), None)
    assert any("NOT checked" in n for n in r.notes)
    assert {c.citation: c.level for c in r.cases}["925 F.3d 1339"] == "RED"


# ------------------------------------------- live clients, mocked HTTP ---
class FakeResp:
    def __init__(self, payload, status=200):
        self._p, self.status_code, self.text = payload, status, json.dumps(payload)

    def json(self):
        return self._p

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_courtlistener_client_parses_lookup_and_opinions(tmp_path, monkeypatch):
    calls = []

    def fake_request(self, method, url, **kw):
        calls.append((method, url, kw.get("data")))
        if url.endswith("/citation-lookup/"):
            return FakeResp([
                {"citation": "470 U.S. 392", "normalized_citations": ["470 U.S. 392"], "status": 200,
                 "error_message": "", "clusters": [{"id": 7, "case_name": "Air France v. Saks",
                                                    "sub_opinions": ["https://cl/api/rest/v4/opinions/9/"]}]},
                {"citation": "925 F.3d 1339", "normalized_citations": ["925 F.3d 1339"], "status": 404,
                 "error_message": "Citation not found", "clusters": []},
            ])
        return FakeResp({"plain_text": "", "html_with_citations": "<p>An <i>unexpected</i> event.</p>"})

    monkeypatch.setattr("requests.Session.request", fake_request)
    cl = CourtListenerClient("tok", cache_dir=tmp_path)
    res = cl.lookup(["470 U.S. 392", "925 F.3d 1339", "2019 WL 4639462"])
    assert res["470 U.S. 392"]["status"] == 200
    assert res["925 F.3d 1339"]["status"] == 404
    assert res["2019 WL 4639462"]["status"] == 400
    assert "Saks" not in calls[0][2]["text"]  # only bare citations are sent
    assert cl.opinion_text(res["470 U.S. 392"]["clusters"][0]) == "An unexpected event."
    n = len(calls)
    cl.lookup(["470 U.S. 392"])  # cached
    assert len(calls) == n


def test_html_fallback():
    assert opinion_json_to_text({"html": "<div>Held:&nbsp;yes</div>"}).replace("\xa0", " ") == "Held: yes"


@pytest.mark.parametrize("family,payload", [
    ("Anthropic (Claude)", {"content": [{"type": "text", "text": '{"verdict":"supported","confidence":0.8}'}]}),
    ("OpenAI (GPT)", {"choices": [{"message": {"content": '{"verdict":"CONTRADICTED"}'}}]}),
    ("Google (Gemini)", {"candidates": [{"content": {"parts": [{"text": '```json\n{"verdict":"NOT_SUPPORTED"}\n```'}]}}]}),
])
def test_llm_providers(monkeypatch, family, payload):
    sent = {}

    def fake_post(url, headers, json, timeout):  # noqa: A002
        sent.update(url=url, body=json)
        return FakeResp(payload)

    monkeypatch.setattr(judge_mod.requests, "post", fake_post)
    out = parse_json(LLMClient(family, "k").complete("sys", "user"))
    assert out["verdict"] in judge_mod.VERDICTS and out["verdict"] != "CANNOT_DETERMINE"


def test_retry_without_temperature(monkeypatch):
    bodies = []

    def fake_post(url, headers, json, timeout):  # noqa: A002
        bodies.append(json)
        if "temperature" in json:
            return FakeResp({"error": "temperature is not supported for this model"}, 400)
        return FakeResp({"choices": [{"message": {"content": '{"verdict":"SUPPORTED"}'}}]})

    monkeypatch.setattr(judge_mod.requests, "post", fake_post)
    assert "SUPPORTED" in LLMClient("OpenAI (GPT)", "k").complete("s", "u")
    assert "temperature" not in bodies[-1]


def test_self_consistency_and_evidence_verification(monkeypatch):
    answers = iter(['{"verdict":"SUPPORTED","evidence_quote":"an unexpected event"}',
                    '{"verdict":"SUPPORTED","evidence_quote":"an unexpected event"}',
                    '{"verdict":"NOT_SUPPORTED","evidence_quote":"made up words entirely"}'])
    monkeypatch.setattr(LLMClient, "complete", lambda self, s, u: next(answers))
    v = Judge(LLMClient("OpenAI (GPT)", "k"), samples=3).verify(
        "X v. Y", "1 U.S. 1", "1 U.S. 1", "claim", "ctx", [], "It was an unexpected event.")
    assert v.verdict == "SUPPORTED" and round(v.agreement, 2) == 0.67 and v.evidence_verified is True


def test_openai_compatible_provider_uses_custom_url_and_drops_json_mode(monkeypatch):
    calls = []

    def fake_post(url, headers, json, timeout):  # noqa: A002
        calls.append((url, dict(json), dict(headers)))
        if "response_format" in json:
            return FakeResp({"error": "response_format json_object not supported"}, 400)
        return FakeResp({"choices": [{"message": {"content": '{"verdict":"SUPPORTED"}'}}]})

    monkeypatch.setattr(judge_mod.requests, "post", fake_post)
    c = LLMClient("Other (OpenAI-compatible)", "k", "kimi-k3")
    assert "SUPPORTED" in c.complete("s", "u")
    assert calls[0][0] == "https://opencode.ai/inference/go/openai/v1/chat/completions"
    assert "response_format" not in calls[-1][1] and calls[-1][1]["model"] == "kimi-k3"
    # a session ID is created automatically and the same one is sent on every request
    sids = {h.get("x-opencode-session") for _, _, h in calls}
    assert len(sids) == 1 and next(iter(sids)).startswith("ai-ai-checker-")
    assert all(h["User-Agent"] == "ai-ai-checker/1.0" for _, _, h in calls)
    c.complete("s", "u")
    assert calls[-1][2]["x-opencode-session"] == c.session_id
    # a caller-supplied session ID (the web app's per-browser-session ID) is used as-is
    c3 = LLMClient("Other (OpenAI-compatible)", "k", "kimi-k3", session_id="ui-session-123")
    c3.complete("s", "u")
    assert calls[-1][2]["x-opencode-session"] == "ui-session-123"
    c2 = LLMClient("Other (OpenAI-compatible)", "k", "llama3", base_url="http://localhost:11434/v1/")
    c2.complete("s", "u")
    assert calls[-1][0] == "http://localhost:11434/v1/chat/completions"


# ------------------------------------------- inaccessible cases & uploads ---
from checker.pipeline import apply_confirmations, inaccessible, merge_reports  # noqa: E402
from checker.uploads import best_match, citation_in_text, name_in_document  # noqa: E402

UPLOADED = ("IN THE COURT OF APPEALS OF TEXAS\nMARTINEZ v. DELTA AIR LINES, INC.\n2019 WL 4639462\n\n"
            "OPINION\nThe limitations period is a condition precedent and is not tolled.")


def test_inaccessible_cases_listed_with_reasons():
    r = check_brief(SAMPLE, DemoSource(), DemoJudge())
    miss = {c.citation: c for c in inaccessible(r)}
    assert set(miss) == {"925 F.3d 1339", "2019 WL 4639462"}
    assert "fabricated" in miss["925 F.3d 1339"].access_reason
    assert "WL" in miss["2019 WL 4639462"].access_reason
    assert all(c.source == "CourtListener" for c in r.cases if c.accessed)


def test_upload_matching_helpers():
    assert citation_in_text("925 F.3d 1339", "reported at 925 F. 3d 1339 (11th Cir.)")
    assert not citation_in_text("925 F.3d 1339", "925 F.3d 1340")
    assert name_in_document("Air France v. Saks", "AIR FRANCE, PETITIONER v. VALERIE H. SAKS")
    assert not name_in_document("Miller v. United Airlines, Inc.", "EASTERN AIRLINES, INC. v. FLOYD ET AL.")
    r = check_brief(SAMPLE, DemoSource(), DemoJudge())
    cid, score = best_match(UPLOADED, r.cases)
    assert cid.startswith("2019 WL 4639462") and score >= 90
    assert best_match("An unrelated document about zoning.", r.cases)[0] is None


def test_uploaded_opinion_is_checked_and_merged():
    r = check_brief(SAMPLE, DemoSource(), DemoJudge())
    cid = next(c.case_id for c in r.cases if c.citation == "2019 WL 4639462")
    upd = check_brief(SAMPLE, DemoSource(), DemoJudge(), uploads={cid: (UPLOADED, "martinez.pdf")}, only_ids={cid})
    assert [c.case_id for c in upd.cases] == [cid]
    merged = merge_reports(r, upd)
    case = next(c for c in merged.cases if c.case_id == cid)
    assert case.accessed and case.source == "Uploaded: martinez.pdf"
    assert case.mentions[0].verdict is not None          # the verifier ran on the uploaded text
    assert len(merged.cases) == len(r.cases) and len(inaccessible(merged)) == 1
    # a wrong upload is caught by the caption check
    other = next(c.case_id for c in r.cases if c.citation == "925 F.3d 1339")
    bad = check_brief(SAMPLE, DemoSource(), None, uploads={other: (UPLOADED, "wrong.pdf")}, only_ids={other})
    assert any(f.check == "name" and f.level == "YELLOW" for f in bad.cases[0].findings)


def test_manual_confirmation_never_turns_green():
    r = check_brief(SAMPLE, DemoSource(), DemoJudge())
    cid = next(c.case_id for c in r.cases if c.citation == "925 F.3d 1339")
    out = apply_confirmations(r, {cid})
    case = next(c for c in out.cases if c.case_id == cid)
    assert case.confirmed_manually and case.level == "GRAY"
    assert out.counts["RED"] == r.counts["RED"] - 1
    assert next(c for c in r.cases if c.case_id == cid).level == "RED"   # original report untouched


# -------------------------------------------------------------- pin cites ---
from checker.courtlistener import opinion_json_to_text as _ojt  # noqa: E402
from checker.pages import marker_token, paginate, parse_pin  # noqa: E402
from checker.quotes import locate_quote  # noqa: E402


def test_parse_pin():
    assert parse_pin("405") == [405]
    assert parse_pin("at 405-06") == [405, 406]
    assert parse_pin("1345–46") == [1345, 1346]
    assert parse_pin("405 n.5") == [405]
    assert parse_pin("405, 407") == [405, 407]
    assert parse_pin("at *3") is None and parse_pin(None) is None


def test_page_markers_from_courtlistener_html_and_harvard_xml():
    html = ('<p>Start.<span class="star-pagination">*393</span> On 393.</p>'
            '<p><span class="star-pagination">**1340</span> parallel <span class="star-pagination">*394</span>On 394.</p>')
    pm = paginate(_ojt({"html_with_citations": html, "plain_text": "ignored"}), 392)
    assert pm.markers and pm.page_at(pm.text.index("On 394")) == 394 and pm.page_at(0) == 392
    assert "*" not in pm.text and "⟦" not in pm.text
    xml = ('<p>Start.</p><page-number citation-index="1" label="303">*303</page-number><p>Later.</p>'
           '<page-number label="304" citation-index="1">*304</page-number><p>End.</p>')
    pm = paginate(_ojt({"xml_harvard": xml}), 302)
    assert pm.page_at(pm.text.index("End")) == 304


def test_plain_star_paging_ignores_westlaw_star_cites():
    raw = "Caption *393 first page. See Smith, 2019 WL 1, at *3. *394 second **1340 other *395 third"
    pm = paginate(raw, 392)
    assert [p for _, p in pm.markers] == [393, 394, 395]
    assert "at *3" in pm.text and "**1340" in pm.text            # only the chosen series is removed
    assert pm.page_at(pm.text.index("second")) == 394
    assert not paginate("No page numbers here.", 392).has_pages


def test_locate_quote_maps_back_to_original_offsets():
    src = "Alpha beta.\n\nThe Court's   holding: an \u201cunexpected or unusual event\u201d controls."
    score, a, b = locate_quote("an unexpected or unusual event", src)
    assert score == 100 and "unexpected or unusual event" in src[a:b]


def _saks_mentions():
    r = check_brief(SAMPLE, DemoSource(), DemoJudge())
    return next(c for c in r.cases if c.citation == "470 U.S. 392")


def test_pin_cite_checks_in_demo():
    saks = _saks_mentions()
    full, id396, id406 = saks.mentions
    assert any(f.check == "pin" and f.level == "GREEN" for f in full.findings)          # quote on page 405
    pin = [f for f in id396.findings if f.check == "pin" and f.level == "YELLOW"]
    assert pin and "page 405" in pin[0].message and "396" in pin[0].message              # wrong pin caught
    assert "page numbers" in saks.pagination


def test_pin_not_checked_without_page_numbers_is_a_note_not_a_flag():
    from checker.extract import extract_citations
    from checker.pipeline import _check_mention
    _, cases = extract_citations(SAMPLE)
    m = cases[1].mentions[0]
    mr = _check_mention(m, "We conclude that liability arises only if a passenger's injury is caused by an "
                           "unexpected or unusual event or happening that is external to the passenger.", None, "U.S.")
    notes = [f for f in mr.findings if f.check == "pin"]
    assert notes and notes[0].level == "INFO"
    from checker.pipeline import _worst
    assert _worst(f.level for f in mr.findings) == "GREEN"


def test_verifier_sees_cited_page_passages(monkeypatch):
    raw = ("Intro. " * 50 + marker_token("s1", 101) + "\n\nThe weather was bad. " * 40
           + marker_token("s1", 102) + "\n\nWe hold the stay does not toll limitations. " * 30)
    pm = paginate(raw, 100)
    ps = top_passages(pm.text, "weather", k=2, page_map=pm, pin_pages=[102])
    assert any(p.on_pin and 102 in p.pages for p in ps)
    from checker.judge import build_user_prompt
    prompt = build_user_prompt("X v. Y", "1 U.S. 100", "1 U.S. 100", "claim", "ctx", ps, [102])
    assert "CITED PAGE" in prompt and "PIN CITE: the brief cites page(s) 102" in prompt


def test_verifier_pin_page_answer_is_parsed_and_flagged(monkeypatch):
    from checker.pipeline import MentionResult, _apply_verdict
    answer = '{"verdict":"SUPPORTED","evidence_quote":"","pin_page_supports":false}'
    monkeypatch.setattr(LLMClient, "complete", lambda self, s, u: answer)
    v = Judge(LLMClient("OpenAI (GPT)", "k")).verify("X v. Y", "1 U.S. 1", "1 U.S. 1", "claim", "ctx", [], "text",
                                                     pin_pages=[5])
    assert v.pin_supports is False
    mr = MentionResult("m1", "full", "1 U.S. 1", "claim")
    _apply_verdict(mr, v, [5])
    assert any(f.check == "pin" and f.level == "YELLOW" for f in mr.findings)
