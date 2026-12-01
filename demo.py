"""Offline demo mode: canned CourtListener responses and canned verifier
answers for demo/sample_brief.txt, so the app can be shown without internet
access or API keys (e.g. during a 5-minute class presentation).

IMPORTANT: the "opinion text" below is an ABRIDGED stand-in containing a few
key passages (some paraphrased), and its page breaks (⟦s1:405⟧ = start of
page 405) are ILLUSTRATIVE. Live mode always uses full opinion text and real
page numbers from CourtListener. Do not rely on these excerpts as legal authority.
"""
from __future__ import annotations

from urllib.parse import quote_plus

from .judge import Verdict
from .pages import marker_token as _pg
from .quotes import QUOTE_FOUND, quote_match


def _search_url(cite: str) -> str:
    return f"https://www.courtlistener.com/?q={quote_plus(chr(34) + cite + chr(34))}"


def _cluster(cid: int, name: str, full: str, date: str, vol: str, rep: str, page: str) -> dict:
    return {
        "id": cid,
        "case_name": name,
        "case_name_full": full,
        "date_filed": date,
        "absolute_url": _search_url(f"{vol} {rep} {page}"),
        "citations": [{"volume": vol, "reporter": rep, "page": page, "type": 1}],
        "sub_opinions": [],
    }


OPINIONS = {
    1: (  # El Al Israel Airlines v. Tsui Yuan Tseng (1999) — abridged
        "Justice Ginsburg delivered the opinion of the Court.\n\n"
        + _pg("s1", 161) + "We hold that recovery for a personal injury suffered on board an aircraft or in the course "
        "of any of the operations of embarking or disembarking, if not allowed under the Convention, is not "
        "available at all.\n\n"
        + _pg("s1", 169) + "The cardinal purpose of the Warsaw Convention, we have observed, is to achieve uniformity "
        "of rules governing claims arising from international air transportation. Construing the Convention to "
        "allow passengers to pursue claims under local law when the Convention does not permit recovery could "
        "produce several anomalies and would undermine that uniformity.\n\n"
        + _pg("s1", 176) + "The Convention's preemptive effect on local law extends to all causes of action for "
        "injuries to persons or baggage suffered in the course of international airline transportation. A "
        "passenger whose claim does not satisfy the conditions for liability under the Convention may not "
        "maintain an action for personal injury damages under local law."
    ),
    2: (  # Air France v. Saks (1985) — abridged
        "Justice O'Connor delivered the opinion of the Court.\n\n"
        + _pg("s1", 405) + "We conclude that liability under Article 17 of the Warsaw Convention arises only if a "
        "passenger's injury is caused by an unexpected or unusual event or happening that is external to the "
        "passenger. This definition should be flexibly applied after assessment of all the circumstances "
        "surrounding a passenger's injuries.\n\n"
        + _pg("s1", 406) + "But when the injury indisputably results from the passenger's own internal reaction to "
        "the usual, normal, and expected operation of the aircraft, it has not been caused by an accident, and "
        "Article 17 of the Warsaw Convention cannot apply."
    ),
    3: (  # Zicherman v. Korean Air Lines Co. (1996) — abridged, partly paraphrased
        "Justice Scalia delivered the opinion of the Court.\n\n"
        "The question is whether, in an action under the Warsaw Convention, a plaintiff may recover damages "
        "for loss of society resulting from the death of a relative in a plane crash on the high seas.\n\n"
        + _pg("s1", 231) + "We conclude that Articles 17 and 24(2) of the Warsaw Convention permit compensation only "
        "for legally cognizable harm, but leave the specification of what harm is legally cognizable to the "
        "domestic law applicable under the forum's choice-of-law rules. Where, as here, the Death on the High "
        "Seas Act applies, neither state law nor general maritime law can provide a basis for recovery of "
        "loss-of-society damages."
    ),
    4: (  # Eastern Airlines, Inc. v. Floyd (1991) — abridged, partly paraphrased
        "Justice Marshall delivered the opinion of the Court.\n\n"
        "This case presents the question whether Article 17 of the Warsaw Convention allows a passenger to "
        "recover for purely mental injuries suffered when the plane's engines failed and the crew warned of a "
        "ditching in the ocean before the engines were restarted.\n\n"
        + _pg("s1", 552) + "We conclude that an air carrier cannot be held liable under Article 17 when an accident "
        "has not caused a passenger to suffer death, physical injury, or physical manifestation of injury."
    ),
}

LOOKUPS = {
    "525 U.S. 155": {"status": 200, "error_message": "", "clusters": [
        _cluster(1, "El Al Israel Airlines, Ltd. v. Tsui Yuan Tseng", "El Al Israel Airlines, Ltd. v. Tsui Yuan Tseng",
                 "1999-01-12", "525", "U.S.", "155")]},
    "470 U.S. 392": {"status": 200, "error_message": "", "clusters": [
        _cluster(2, "Air France v. Saks", "Air France v. Saks", "1985-03-04", "470", "U.S.", "392")]},
    "516 U.S. 217": {"status": 200, "error_message": "", "clusters": [
        _cluster(3, "Zicherman v. Korean Air Lines Co.", "Zicherman v. Korean Air Lines Co., Ltd.",
                 "1996-01-16", "516", "U.S.", "217")]},
    "925 F.3d 1339": {"status": 404, "error_message": "Citation not found: '925 F.3d 1339'", "clusters": []},
    "499 U.S. 530": {"status": 200, "error_message": "", "clusters": [
        _cluster(4, "Eastern Airlines, Inc. v. Floyd", "Eastern Airlines, Inc. v. Floyd", "1991-04-17",
                 "499", "U.S.", "530")]},
    "2019 WL 4639462": {"status": 400, "error_message": "Unable to find reporter: 'WL'", "clusters": []},
}


class DemoSource:
    """Stands in for CourtListenerClient using the canned data above."""

    def lookup(self, citation_keys: list[str]) -> dict[str, dict]:
        return {k: LOOKUPS.get(k, {"status": 404, "error_message": f"Citation not found: '{k}' (demo data)",
                                   "clusters": []}) for k in citation_keys}

    def opinion_text(self, cluster: dict) -> str:
        return OPINIONS.get(cluster.get("id"), "")


# Canned verifier answers, keyed by (citation, words that identify the mention).
CANNED = [
    ("525 U.S. 155", "precludes", dict(
        verdict="SUPPORTED", confidence=0.9, claim_type="holding",
        claimed_proposition="The Warsaw Convention bars local-law personal-injury claims that don't satisfy the Convention.",
        explanation="The opinion holds that recovery for an on-board injury, if not allowed under the Convention, "
                    "is not available at all — i.e., the Convention preempts local-law claims. Note Tseng construed the "
                    "Warsaw Convention; the brief's link to the Montreal Convention is an argument, not this holding.",
        evidence_quote="A passenger whose claim does not satisfy the conditions for liability under the Convention "
                       "may not maintain an action for personal injury damages under local law.",
        pin_supports=True)),
    ("525 U.S. 155", "uniformity", dict(
        verdict="SUPPORTED", confidence=0.9, claim_type="holding",
        claimed_proposition="The Convention's central aim is uniform rules for international air carriage claims.",
        explanation="The opinion describes uniformity of rules as the Convention's cardinal purpose.",
        evidence_quote="The cardinal purpose of the Warsaw Convention, we have observed, is to achieve uniformity of rules governing claims arising from international air transportation.",
        pin_supports=True)),
    ("470 U.S. 392", "unexpected or unusual", dict(
        verdict="SUPPORTED", confidence=0.95, claim_type="quotation",
        claimed_proposition="An Article 17 'accident' is an unexpected or unusual event external to the passenger.",
        explanation="The quoted definition appears in the opinion essentially verbatim.",
        evidence_quote="liability under Article 17 of the Warsaw Convention arises only if a passenger's injury is caused by an unexpected or unusual event or happening that is external to the passenger",
        pin_supports=True)),
    ("470 U.S. 392", "flexibly", dict(
        verdict="SUPPORTED", confidence=0.9, claim_type="quotation",
        claimed_proposition="The Article 17 'accident' definition is applied flexibly in light of all the circumstances.",
        explanation="The opinion says this definition should be flexibly applied after assessing all the "
                    "circumstances of the injury. The language appears on page 405, though, not page 396.",
        evidence_quote="This definition should be flexibly applied after assessment of all the circumstances "
                       "surrounding a passenger's injuries.",
        pin_supports=False)),
    ("470 U.S. 392", "any injury", dict(
        verdict="CONTRADICTED", confidence=0.95, claim_type="holding",
        claimed_proposition="Any on-board injury is an accident, even if caused by normal operation of the aircraft.",
        explanation="Saks says the opposite: an injury resulting from the passenger's own reaction to the usual, "
                    "normal and expected operation of the aircraft is NOT caused by an accident.",
        evidence_quote="when the injury indisputably results from the passenger's own internal reaction to the usual, normal, and expected operation of the aircraft, it has not been caused by an accident")),
    ("516 U.S. 217", "paramount purpose", dict(
        verdict="NOT_SUPPORTED", confidence=0.85, claim_type="quotation",
        claimed_proposition="The Convention's paramount purpose is protecting passengers, so it is construed liberally for them.",
        explanation="Zicherman addresses which damages are recoverable (it leaves that to domestic law and denies "
                    "loss-of-society damages under DOHSA). The passages contain no rule of liberal construction in "
                    "passengers' favor, and the quoted sentence does not appear.",
        evidence_quote="leave the specification of what harm is legally cognizable to the domestic law applicable under the forum's choice-of-law rules")),
    ("499 U.S. 530", "bankruptcy", dict(
        verdict="NOT_SUPPORTED", confidence=0.9, claim_type="holding",
        claimed_proposition="A carrier's bankruptcy filing tolls the Convention's limitations period.",
        explanation="The case at this citation (Eastern Airlines v. Floyd) concerns recovery for purely mental "
                    "injuries under Article 17. It says nothing about bankruptcy or tolling.",
        evidence_quote="an air carrier cannot be held liable under Article 17 when an accident has not caused a passenger to suffer death, physical injury, or physical manifestation of injury")),
]


class DemoJudge:
    """Returns canned verdicts so the demo works without an API key."""

    label = "Demo verifier (cached answers)"

    def verify(self, case_name, citation, mention_text, proposition, surrounding, passages, opinion_text,
               pin_pages=None):
        low = proposition.lower()
        for cite, cue, ans in CANNED:
            if cite == citation and cue in low:
                ok = quote_match(ans["evidence_quote"], opinion_text) >= QUOTE_FOUND if ans["evidence_quote"] else None
                return Verdict(ans["verdict"], ans["confidence"], ans["claimed_proposition"], ans["claim_type"],
                               ans["explanation"], ans["evidence_quote"], ok, 1.0, [ans["verdict"]], self.label,
                               pin_supports=ans.get("pin_supports") if pin_pages else None)
        return Verdict("CANNOT_DETERMINE", 0.0, proposition[:200], "", "No cached answer for this citation in demo "
                       "mode. Add an API key to check it live.", "", None, 1.0, ["CANNOT_DETERMINE"], self.label)
