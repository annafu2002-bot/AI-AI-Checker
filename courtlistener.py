"""Step 2: check whether each cited case exists, using CourtListener.

Only the bare citation strings (e.g. "925 F.3d 1339") are sent to
CourtListener — never the text of the brief — so client work product stays
on the user's machine at this step.

API docs: https://www.courtlistener.com/help/api/rest/citation-lookup/
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import time
from pathlib import Path

import requests

from .pages import marker_token

BASE = "https://www.courtlistener.com/api/rest/v4"


class CourtListenerClient:
    def __init__(self, token: str, cache_dir: str | Path = ".cache/courtlistener", timeout: int = 30):
        if not token:
            raise ValueError("A CourtListener API token is required (free at courtlistener.com).")
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Token {token}"
        self.session.headers["User-Agent"] = "AI-AI-Checker (Columbia Law & AI class prototype)"
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout

    # -- caching (so re-running a brief doesn't burn the rate limit) --------
    def _cached(self, kind: str, key: str):
        path = self.cache / f"{kind}_{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"
        if path.exists():
            return json.loads(path.read_text())
        return None

    def _store(self, kind: str, key: str, value) -> None:
        path = self.cache / f"{kind}_{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"
        path.write_text(json.dumps(value))

    def _request(self, method: str, url: str, **kw):
        for attempt in range(4):
            r = self.session.request(method, url, timeout=self.timeout, **kw)
            if r.status_code == 429:
                time.sleep(min(60, 5 * (attempt + 1)))
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError("CourtListener rate limit hit repeatedly; try again in a minute.")

    # -- public interface ----------------------------------------------------
    def lookup(self, citation_keys: list[str]) -> dict[str, dict]:
        """Return {citation_key: lookup_result} for each key.

        lookup_result has CourtListener's fields: status (200 found, 404 not
        found, 400 unknown reporter, 300 ambiguous), error_message, clusters.
        """
        results: dict[str, dict] = {}
        todo = []
        for k in citation_keys:
            hit = self._cached("lookup", k)
            if hit is not None:
                results[k] = hit
            else:
                todo.append(k)
        # The endpoint accepts up to 250 citations / 64k characters per request.
        for i in range(0, len(todo), 200):
            batch = todo[i: i + 200]
            text = "\n".join(f"{k}." for k in batch)
            data = self._request("POST", f"{BASE}/citation-lookup/", data={"text": text})
            for item in data:
                key = _match_key(item, batch)
                if key:
                    results[key] = item
                    self._store("lookup", key, item)
            for k in batch:  # anything the parser didn't recognize at all
                if k not in results:
                    results[k] = {"status": 400, "error_message": "Citation not parsed by CourtListener", "clusters": []}
        return results

    def opinion_text(self, cluster: dict) -> str:
        """Full text of the opinion(s) in a cluster, as plain text."""
        cid = str(cluster.get("id"))
        hit = self._cached("opinion_v2", cid)  # v2: keeps reporter page markers
        if hit is not None:
            return hit["text"]
        texts = []
        for url in cluster.get("sub_opinions", []) or []:
            op = self._request("GET", url)
            texts.append(opinion_json_to_text(op))
        text = "\n\n".join(t for t in texts if t)
        self._store("opinion_v2", cid, {"text": text})
        return text


def _match_key(item: dict, batch: list[str]) -> str | None:
    found = re.sub(r"\s+", " ", item.get("citation", "")).strip(" .")
    for k in batch:
        if k == found:
            return k
    for k in batch:
        if k in item.get("normalized_citations", []) or k.replace(" ", "") == found.replace(" ", ""):
            return k
    return None


def opinion_json_to_text(op: dict) -> str:
    """Opinion text with reporter page markers kept as neutral tokens (see pages.py).

    html_with_citations is CourtListener's recommended field and carries star pagination
    for most opinions; plain_text is the last resort.
    """
    for fld in ("html_with_citations", "html_lawbox", "html_columbia", "html", "xml_harvard"):
        if op.get(fld):
            text = strip_html(op[fld])
            if text.strip():
                return text
    return op.get("plain_text") or ""


_STAR_SPAN = re.compile(
    r"<(?P<tag>\w+)[^>]*class=\"[^\"]*(?:star-pagination|page-label|star_pagination)[^\"]*\"[^>]*>\s*"
    r"(?P<stars>\*{1,3})\s*(?P<page>\d{1,5})\s*</(?P=tag)>", re.I)
_PAGE_NUMBER = re.compile(r"<page-number\b(?P<attrs>[^>]*)>.*?</page-number>", re.I | re.S)


def _page_number_token(m: re.Match) -> str:
    attrs = m.group("attrs")
    label = re.search(r'label="(\d{1,5})"', attrs)
    if not label:
        return " "
    idx = re.search(r'citation-index="(\d+)"', attrs)
    return marker_token(f"c{idx.group(1) if idx else 1}", label.group(1))


def strip_html(s: str) -> str:
    s = _STAR_SPAN.sub(lambda m: marker_token(f"s{len(m.group('stars'))}", m.group("page")), s)
    s = _PAGE_NUMBER.sub(_page_number_token, s)
    s = re.sub(r"(?is)<(script|style).*?</\1>", " ", s)
    s = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</blockquote>", "\n", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"[ \t]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n\n", s).strip()


def cluster_summary(cluster: dict) -> dict:
    """The bits of a CourtListener cluster we show in the report."""
    url = cluster.get("absolute_url") or ""
    if url.startswith("/"):
        url = "https://www.courtlistener.com" + url
    cites = [f"{c.get('volume')} {c.get('reporter')} {c.get('page')}" for c in cluster.get("citations", []) or []]
    return {
        "id": cluster.get("id"),
        "case_name": cluster.get("case_name") or cluster.get("case_name_full") or "",
        "case_name_full": cluster.get("case_name_full") or "",
        "date_filed": cluster.get("date_filed") or "",
        "url": url,
        "citations": cites,
    }
