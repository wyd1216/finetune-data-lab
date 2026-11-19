"""One durable request/byte budget for original PMC text and image acquisition.

Separate from historical connectors so their frozen cache semantics stay intact.
Only the anonymous PMC cloud bucket is permitted; source data never adds hosts.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote, urljoin, urlsplit

import httpx

from .network import DownloadLimit, FetchError, _addresses
from .storage import digest, read_json, write_json

VERSION = "clinical-pmc-http-1"


def validate_pmc_url(url):
    value = urlsplit(url)
    path = unquote(value.path)
    if (value.scheme != "https" or value.netloc != "pmc-oa-opendata.s3.amazonaws.com"
            or value.fragment or "\\" in path or any(x in {".", ".."} for x in path.split("/"))):
        raise FetchError("Trial source must be inside the anonymous PMC cloud bucket")
    query = parse_qs(value.query, keep_blank_values=True)
    if path == "/":
        if (set(query) != {"list-type", "prefix", "delimiter", "max-keys"}
                or query["list-type"] != ["2"] or query["delimiter"] != ["/"]
                or query["max-keys"] != ["20"]
                or len(query["prefix"]) != 1 or not re.fullmatch(r"PMC[1-9][0-9]*\.", query["prefix"][0])):
            raise FetchError("Unsupported PMC trial listing")
    elif re.fullmatch(r"/metadata/PMC[1-9][0-9]*\.[1-9][0-9]*\.json", path):
        if query: raise FetchError("Unexpected metadata query")
    elif re.fullmatch(r"/PMC[1-9][0-9]*\.[1-9][0-9]*/[^/]+", path):
        if query and (set(query) != {"md5"} or len(query["md5"]) != 1
                      or not re.fullmatch(r"[a-fA-F0-9]{32}", query["md5"][0])):
            raise FetchError("Unexpected PMC object query")
    else:
        raise FetchError("Unsupported PMC trial object")
    return value.hostname


class TrialFetcher:
    # Subclasses may define a separately versioned, explicitly bounded recipe.
    MAX_ATTEMPTS = 120
    CONTRACT_VERSION = VERSION

    def __init__(self, root: Path, *, max_bytes=150_000_000, max_attempts=120,
                 retries=1, transport=None, resolver=None, offline=False):
        self.root, self.offline = Path(root), offline
        if (type(max_bytes) is not int or not 0 < max_bytes <= 150_000_000
                or type(max_attempts) is not int or not 0 < max_attempts <= self.MAX_ATTEMPTS
                or type(retries) is not int or not 0 <= retries <= 1):
            raise ValueError("Trial transport exceeds the bounded phase configuration")
        if self.root.is_symlink(): raise FetchError("Trial cache must not be a symlink")
        if offline and not self.root.is_dir(): raise FetchError("Missing trial cache")
        self.root.mkdir(parents=True, exist_ok=True)
        self.journal = self.root / "journal.jsonl"
        self.ledger = self.root / "ledger.json"
        if any(p.is_symlink() for p in (self.journal, self.ledger)):
            raise FetchError("Trial budget files must not be symlinks")
        self.contract = {"version": self.CONTRACT_VERSION, "max_bytes": max_bytes, "max_attempts": max_attempts, "retries": retries}
        self.sequence, self.previous = 0, None
        self.state = {"contract": self.contract, "attempts": [], "cache": {}}
        if self.journal.exists():
            snapshots, previous_state = set(), None
            for line in self.journal.read_text().splitlines():
                event = json.loads(line)
                if (event.get("sequence") != self.sequence or event.get("previous") != self.previous
                        or event.get("sha256") != digest({k:v for k,v in event.items() if k != "sha256"})):
                    raise FetchError("Trial HTTP journal integrity mismatch")
                self.state = event["state"]
                self._validate()
                if previous_state is None:
                    if self.state["attempts"] or self.state["cache"]:
                        raise FetchError("Trial journal cannot begin with an already spent budget")
                else:
                    old, new = previous_state["attempts"], self.state["attempts"]
                    if len(new) < len(old) or any(self.state["cache"].get(k) != v for k,v in previous_state["cache"].items()):
                        raise FetchError("Trial journal cannot remove spent requests or caches")
                    for a,b in zip(old,new):
                        if (any(a.get(k) != b.get(k) for k in ("url", "request_url", "ceiling", "retry", "redirect"))
                                or b["received"] < a["received"] or b["unknown"] < a["unknown"]
                                or a["status"] not in {"started", "redirect"} and a != b):
                            raise FetchError("Trial HTTP journal cannot refund or rewrite a request")
                previous_state = self.state
                snapshots.add(digest(self.state)); self.sequence += 1; self.previous = event["sha256"]
            if not self.ledger.is_file() or digest(read_json(self.ledger)) not in snapshots:
                raise FetchError("Trial ledger is not a committed journal snapshot")
            changed = False
            for attempt in self.state["attempts"]:
                if attempt["status"] == "started":
                    attempt.update(status="interrupted", unknown=attempt["ceiling"]-attempt["received"])
                    changed = True
            if changed and not offline: self._persist()
        else:
            if offline or any(self.root.iterdir()): raise FetchError("Trial cache has no budget journal")
            self._persist()
        self.resolver = resolver or ((lambda _: ["8.8.8.8"]) if transport is not None else _addresses)
        self.client = httpx.Client(transport=transport, follow_redirects=False, timeout=httpx.Timeout(60, connect=15),
            headers={"Accept-Encoding":"identity", "User-Agent":"finetune-data-lab/clinical-trial-1"})

    def _validate(self):
        if self.state.get("contract") != self.contract:
            raise FetchError("Trial HTTP limits cannot change on resume")
        for a in self.state["attempts"]:
            validate_pmc_url(a["url"]); validate_pmc_url(a["request_url"])
            if (a["status"] not in {"started","complete","failed","redirect","interrupted"}
                    or any(type(a.get(k)) is not int or a[k] < 0 for k in ("received","unknown","ceiling"))
                    or a["ceiling"] <= 0 or a["unknown"] > a["ceiling"]
                    or a["status"] == "started" and a["received"] > a["ceiling"]):
                raise FetchError("Invalid trial HTTP attempt")
        for key,row in self.state["cache"].items():
            validate_pmc_url(row["url"])
            if key != hashlib.sha256(row["url"].encode()).hexdigest():
                raise FetchError("Invalid trial cache URL identity")
            a = self.state["attempts"][row["attempt"]]
            if (a["status"] != "complete" or a["request_url"] != row["url"] or a["received"] != row["bytes"]):
                raise FetchError("Trial cache does not match its successful request")

    def _persist(self):
        event = {"sequence":self.sequence,"previous":self.previous,"state":self.state}
        event["sha256"] = digest(event)
        with self.journal.open("a") as f:
            f.write(json.dumps(event, sort_keys=True)+"\n"); f.flush()
            import os
            os.fsync(f.fileno())
        write_json(self.ledger,self.state)
        self.sequence += 1; self.previous=event["sha256"]

    @property
    def stats(self):
        rows=self.state["attempts"]
        received=sum(a["received"] for a in rows); unknown=sum(a["unknown"] for a in rows)
        return {"http_attempts":len(rows),"received_bytes":received,"unknown_transfer_charge":unknown,
            "accounted_bytes":received+unknown,"max_http_attempts":self.contract["max_attempts"],
            "max_download_bytes":self.contract["max_bytes"],"cache_entries":len(self.state["cache"])}

    def get(self,url,*,max_bytes=20_000_000):
        validate_pmc_url(url)
        if type(max_bytes) is not int or max_bytes <= 0: raise ValueError("Invalid response bound")
        key=hashlib.sha256(url.encode()).hexdigest(); path=self.root/(key+".bin")
        partial=path.with_suffix(".part")
        if path.is_symlink() or partial.is_symlink(): raise FetchError("Trial cache must not be a symlink")
        row=self.state["cache"].get(key)
        if row:
            original=path if path.exists() else partial
            raw=original.read_bytes()
            if len(raw)>max_bytes or len(raw)!=row["bytes"] or hashlib.sha256(raw).hexdigest()!=row["sha256"]:
                raise FetchError("Trial cached response checksum/size mismatch")
            if original==partial and not self.offline: partial.replace(path)
            return raw  # Deliberately no DNS or transport for a verified cache hit.
        if path.exists(): raise FetchError("Orphan trial cache has no completed request receipt")
        if self.offline: raise FetchError("Offline trial cache miss")
        for retry in range(self.contract["retries"]+1):
            current=url
            for redirect in range(6):
                host=validate_pmc_url(current)
                try:
                    addresses=self.resolver(host)
                    if not addresses or any(not ipaddress.ip_address(x).is_global for x in addresses):
                        raise FetchError("Trial source resolves outside public internet")
                except (OSError,ValueError) as exc:
                    raise FetchError("Trial source DNS resolution failed") from exc
                stats=self.stats; remaining=self.contract["max_bytes"]-stats["accounted_bytes"]
                if stats["http_attempts"]>=self.contract["max_attempts"] or remaining<=0:
                    raise DownloadLimit("Trial HTTP/byte budget exhausted")
                a={"url":current,"request_url":url,"ceiling":min(max_bytes,remaining),"received":0,"unknown":0,
                   "status":"started","retry":retry,"redirect":redirect}
                self.state["attempts"].append(a); self._persist()
                try:
                    with self.client.stream("GET",current) as response:
                        a["http_status"]=response.status_code
                        if response.headers.get("content-encoding","identity").lower()!="identity":
                            raise FetchError("Trial response must use identity encoding")
                        length=int(response.headers["content-length"]) if "content-length" in response.headers else None
                        if length is not None and (length<0 or length>a["ceiling"]):
                            raise DownloadLimit("Trial response exceeds reserved byte bound")
                        data=bytearray()
                        stream=[response.content] if response.is_stream_consumed else response.iter_raw()
                        for chunk in stream:
                            a["received"]+=len(chunk)
                            if a["received"]>a["ceiling"]:
                                a.update(status="failed",error_type="DownloadLimit"); self._persist()
                                raise DownloadLimit("Trial response exceeded reserved byte bound")
                            self._persist(); data.extend(chunk)
                        if length is not None and length!=len(data): raise FetchError("Trial HTTP length mismatch")
                        if response.status_code in {301,302,303,307,308}:
                            a["status"]="redirect"; self._persist()
                            if redirect==5 or "location" not in response.headers: raise FetchError("Trial redirect chain invalid")
                            current=urljoin(current,response.headers["location"]); continue
                        if response.status_code!=200: raise FetchError(f"Trial HTTP {response.status_code}")
                    raw=bytes(data); temporary=path.with_suffix(".part")
                    if temporary.is_symlink(): raise FetchError("Unsafe partial trial cache")
                    temporary.write_bytes(raw)
                    a["status"]="complete"
                    self.state["cache"][key]={"url":url,"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw),
                                               "attempt":len(self.state["attempts"])-1}
                    self._persist(); temporary.replace(path); return raw
                except (httpx.HTTPError,FetchError,ValueError) as exc:
                    a.update(status="failed",error_type=type(exc).__name__); self._persist()
                    transient=isinstance(exc,httpx.TransportError) or a.get("http_status") in {429,500,502,503,504}
                    if isinstance(exc,DownloadLimit) or not transient or retry==self.contract["retries"]:
                        if isinstance(exc,FetchError): raise
                        raise FetchError("Trial transport failed: "+type(exc).__name__) from exc
                    break
        raise FetchError("Trial request exhausted retries")

    def json(self,url,*,max_bytes=10_000_000):
        try: return json.loads(self.get(url,max_bytes=max_bytes))
        except (ValueError,UnicodeError) as exc: raise FetchError("Trial response is not JSON") from exc

    def close(self): self.client.close()
    def __enter__(self): return self
    def __exit__(self,*args): self.close()
