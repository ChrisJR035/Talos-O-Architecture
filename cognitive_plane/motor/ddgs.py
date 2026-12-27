import asyncio
import aiohttp
import ssl
import hashlib
import logging
import time
import uuid
from urllib.parse import urlparse, parse_qs, unquote
from datetime import datetime, timezone
from dataclasses import dataclass, field
import sys
from html.parser import HTMLParser
from typing import Literal, Optional, List

# Wave 14E: Guard optional third-party ddgs package under PEP 703 No-GIL
# so C/Rust scraping extensions cannot silently re-enable the GIL process-wide.
if getattr(sys, "_is_gil_enabled", lambda: True)():
    try:
        # [FIX: UPSTREAM PACKAGE RENAME]
        from ddgs import DDGS as LibDDGS
        HAS_LIB = True
    except ImportError:
        HAS_LIB = False
else:
    HAS_LIB = False


class _DDGResultHTMLParser(HTMLParser):
    """Pure-stdlib PEP 703 No-GIL HTML parser matching DuckDuckGo result__body DOM."""

    _VOID_TAGS = frozenset({
        "area", "base", "br", "col", "embed", "hr", "img",
        "input", "link", "meta", "param", "source", "track", "wbr",
    })

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.nodes: List[dict] = []
        self._stack: List[str] = []
        self._current: Optional[dict] = None
        self._title_idx: Optional[int] = None
        self._snippet_idx: Optional[int] = None

    def handle_starttag(self, tag: str, attrs):
        if tag in self._VOID_TAGS:
            return
        attr_map = dict(attrs)
        cls_val = attr_map.get("class") or ""

        if not self._stack:
            if tag == "div" and "result__body" in cls_val:
                self._current = {"href": None, "title_parts": [], "snippet_parts": []}
                self._stack = ["div"]
                self._title_idx = None
                self._snippet_idx = None
            return

        idx = len(self._stack)
        self._stack.append(tag)

        if self._title_idx is None and tag == "a" and ("h2" in self._stack) and ("result__a" in cls_val):
            href = attr_map.get("href")
            if self._current is not None and self._current["href"] is None and href:
                self._current["href"] = href
            self._title_idx = idx

        if self._snippet_idx is None and ("result__snippet" in cls_val):
            self._snippet_idx = idx

    def handle_data(self, data: str):
        if self._current is None:
            return
        if self._title_idx is not None:
            self._current["title_parts"].append(data)
        if self._snippet_idx is not None:
            self._current["snippet_parts"].append(data)

    def handle_endtag(self, tag: str):
        if not self._stack or tag in self._VOID_TAGS:
            return
        if tag not in self._stack:
            return
        while self._stack:
            idx = len(self._stack) - 1
            popped = self._stack.pop()
            if self._title_idx is not None and idx <= self._title_idx:
                self._title_idx = None
            if self._snippet_idx is not None and idx <= self._snippet_idx:
                self._snippet_idx = None
            if popped == tag:
                break
        if not self._stack and self._current is not None:
            self.nodes.append(self._current)
            self._current = None

    def close(self):
        super().close()
        if self._current is not None:
            self.nodes.append(self._current)
            self._current = None
            self._stack.clear()
            self._title_idx = None
            self._snippet_idx = None

logger = logging.getLogger("talos.vision.ddgs")

class SearchBackendError(RuntimeError): pass
class SearchParseError(RuntimeError): pass

@dataclass(frozen=True)
class SearchCandidate:
    """A discovered external pointer. Not knowledge. Not evidence."""
    title: str
    url: str
    snippet: str
    snippet_present: bool
    rank: int
    backend: str

@dataclass(frozen=True)
class SearchResponse:
    ok: bool
    status: Literal["ok", "empty", "filtered_empty", "network_error", "rate_limited", "parse_error", "backend_error", "validation_error"]
    backend: str
    query: str
    results: List[SearchCandidate]
    error: Optional[str] = None
    query_hash: str = ""
    request_id: str = ""
    latency_ms: float = 0.0
    attempts: int = 1
    degraded: bool = False
    parser_version: str = ""
    retry_after_seconds: Optional[float] = None
    warnings: List[str] = field(default_factory=list)
    retrieved_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

class CandidateSearchProvider:
    """
    Talos-O Scout Module (Candidate Emitter).
    Philosophy: Ontological Strictness / Local Failure Metabolism.
    Emits unverified candidates, bounds thermodynamic cost, maps failure quality.
    """
    def __init__(self):
        self.lib_backend = LibDDGS() if HAS_LIB else None
        self._lib_lock = asyncio.Lock()
        
        self._backend_stats = {
            "duckduckgo_search_lib": {"successes": 0, "failures": 0},
            "duckduckgo_html": {"successes": 0, "failures": 0},
        }
        
        # Honest, single User-Agent for reliable perception
        self.user_agent = "Talos-O/1.0 (Autonomous Cognitive System; +https://github.com/ChrisJR035/Talos-O-Architecture)"
        
        # STRICT SSL VERIFICATION: MitM attacks are a violation of Sovereign Integrity.
        self.ctx = ssl.create_default_context()
        self.ctx.verify_mode = ssl.CERT_REQUIRED
        self.ctx.check_hostname = True

    def quality_gradient(self, backend_key: str) -> float:
        """dΦ/dt for the Scout Module: rate of successful backend perception."""
        stats = self._backend_stats[backend_key]
        total = stats["successes"] + stats["failures"]
        if total == 0:
            return 1.0 # Optimistic baseline
        return stats["successes"] / total

    def _validate_query(self, keywords: str, max_results: int):
        if not isinstance(keywords, str) or not keywords.strip():
            raise ValueError("keywords must be a non-empty string")
        if not isinstance(max_results, int) or not (1 <= max_results <= 50):
            raise ValueError("max_results must be int in range 1..50")

    def _hash_query(self, query: str) -> str:
        safe_query = query if isinstance(query, str) else repr(query)
        return hashlib.sha256(safe_query.encode('utf-8')).hexdigest()[:16]

    def _normalize_url(self, raw_url: str) -> Optional[str]:
        if not raw_url:
            return None
        
        parsed = urlparse(raw_url)
        params = parse_qs(parsed.query)
        
        if "uddg" in params:
            raw_url = unquote(params["uddg"][0])
            parsed = urlparse(raw_url)
            
        if parsed.scheme not in {"http", "https"}:
            return None
            
        if not parsed.netloc:
            return None
            
        if parsed.netloc.endswith("duckduckgo.com"):
            return None
            
        return raw_url

    def text(self, keywords, max_results=5) -> SearchResponse:
        """
        Synchronous wrapper for the Motor Cortex to maintain API compatibility.
        STRICT CONCURRENCY RULE: Cannot be called from a running event loop.
        """
        try:
            self._validate_query(keywords, max_results)
        except ValueError as e:
            safe_query = keywords if isinstance(keywords, str) else repr(keywords)
            return SearchResponse(ok=False, status="validation_error", backend="none", query=safe_query, results=[], error=str(e))

        try:
            asyncio.get_running_loop()
            raise RuntimeError("CandidateSearchProvider.text() called inside active event loop; use await atext()")
        except RuntimeError as e:
            if "called inside active event loop" in str(e):
                raise
            # No running event loop, safe to run
            return asyncio.run(self.atext(keywords, max_results))

    async def atext(self, keywords, max_results=5) -> SearchResponse:
        """Asynchronous HTTP retrieval with structured error metabolism."""
        start_time = time.monotonic()
        req_id = str(uuid.uuid4())
        
        try:
            self._validate_query(keywords, max_results)
        except ValueError as e:
            safe_query = keywords if isinstance(keywords, str) else repr(keywords)
            return SearchResponse(ok=False, status="validation_error", backend="none", query=safe_query, results=[], error=str(e), query_hash=self._hash_query(safe_query), request_id=req_id)

        q_hash = self._hash_query(keywords)
        warnings = []
        
        # Evaluates Gradient: Only use library if it demonstrates historical quality
        if self.lib_backend and self.quality_gradient("duckduckgo_search_lib") >= 0.40:
            try:
                results = []
                loop = asyncio.get_running_loop()
                async with self._lib_lock:
                    raw_results = await loop.run_in_executor(None, lambda: list(self.lib_backend.text(keywords, max_results=max_results)))
                    
                for r in raw_results:
                    if len(results) >= max_results:
                        break
                    clean_url = self._normalize_url(r.get("href", ""))
                    if not clean_url:
                        continue
                        
                    snippet_text = r.get("body", "").strip()
                    results.append(SearchCandidate(
                        title=r.get("title", "").strip(),
                        url=clean_url,
                        snippet=snippet_text,
                        snippet_present=bool(snippet_text),
                        rank=len(results),
                        backend="duckduckgo_search_lib"
                    ))
                
                self._backend_stats["duckduckgo_search_lib"]["successes"] += 1
                status: Literal["ok", "empty", "filtered_empty"] = "empty"
                if results:
                    status = "ok"
                elif raw_results and not results:
                    status = "filtered_empty"
                    
                latency = (time.monotonic() - start_time) * 1000
                return SearchResponse(ok=bool(results), status=status, backend="duckduckgo_search_lib", query=keywords, results=results, query_hash=q_hash, request_id=req_id, latency_ms=latency)
            except Exception as e:
                self._backend_stats["duckduckgo_search_lib"]["failures"] += 1
                warn_msg = f"Primary backend failed: {e}"
                warnings.append(warn_msg)
                logger.warning("search_backend_failed", extra={"backend": "duckduckgo_search_lib", "query_hash": q_hash, "error": str(e)})

        # Fallback to HTML parsing
        url = "https://html.duckduckgo.com/html/"
        data = {"q": keywords, "b": ""}
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Content-Type": "application/x-www-form-urlencoded"
        }

        max_retries = 3
        base_delay = 1.0
        timeout = aiohttp.ClientTimeout(total=10.0)
        MAX_HTML_BYTES = 2_000_000
        
        async with aiohttp.ClientSession() as session:
            for attempt in range(1, max_retries + 1):
                try:
                    async with session.post(url, data=data, headers=headers, ssl=self.ctx, timeout=timeout) as response:
                        if response.status == 200:
                            raw_bytes = await response.content.read(MAX_HTML_BYTES + 1)
                            if len(raw_bytes) > MAX_HTML_BYTES:
                                self._backend_stats["duckduckgo_html"]["failures"] += 1
                                return SearchResponse(ok=False, status="backend_error", backend="duckduckgo_html", query=keywords, results=[], error="response too large", query_hash=q_hash, request_id=req_id, latency_ms=(time.monotonic() - start_time)*1000, attempts=attempt, degraded=bool(warnings), warnings=warnings)
                            
                            html_content = raw_bytes.decode(response.charset or "utf-8", errors="replace")
                            self._backend_stats["duckduckgo_html"]["successes"] += 1
                            
                            res = self._parse_html(html_content, max_results, "duckduckgo_html", keywords)
                            return SearchResponse(
                                ok=res.ok, status=res.status, backend=res.backend, query=keywords, results=res.results,
                                error=res.error, query_hash=q_hash, request_id=req_id, latency_ms=(time.monotonic() - start_time)*1000,
                                attempts=attempt, degraded=bool(warnings), parser_version="ddg_html_v2", warnings=warnings
                            )
                        elif response.status == 429:
                            retry_val = response.headers.get("Retry-After")
                            retry_sec = float(retry_val) if retry_val and retry_val.isdigit() else None
                            raise SearchBackendError(f"Rate Limited (429)", retry_sec)
                        elif response.status >= 500:
                            raise SearchBackendError(f"HTTP {response.status}")
                        else:
                            raise aiohttp.ClientError(f"HTTP {response.status}") 
                except SearchBackendError as e:
                    if "429" in str(e):
                        self._backend_stats["duckduckgo_html"]["failures"] += 1
                        retry_sec = e.args[1] if len(e.args) > 1 else None
                        logger.warning("search_backend_rate_limited", extra={"backend": "duckduckgo_html", "query_hash": q_hash, "error": str(e)})
                        return SearchResponse(ok=False, status="rate_limited", backend="duckduckgo_html", query=keywords, results=[], error=str(e), query_hash=q_hash, request_id=req_id, latency_ms=(time.monotonic() - start_time)*1000, attempts=attempt, degraded=bool(warnings), retry_after_seconds=retry_sec, warnings=warnings)
                    last_e = e
                    status_err = "backend_error"
                except Exception as e:
                    last_e = e
                    status_err = "network_error"
                    
                if attempt == max_retries:
                    self._backend_stats["duckduckgo_html"]["failures"] += 1
                    logger.error("search_backend_failed", extra={"backend": "duckduckgo_html", "query_hash": q_hash, "error": str(last_e)})
                    return SearchResponse(ok=False, status=status_err, backend="duckduckgo_html", query=keywords, results=[], error=str(last_e), query_hash=q_hash, request_id=req_id, latency_ms=(time.monotonic() - start_time)*1000, attempts=attempt, degraded=bool(warnings), warnings=warnings)
                    
                import random
                sleep_time = base_delay * (2 ** (attempt - 1)) + random.uniform(0.1, 0.5)
                await asyncio.sleep(sleep_time)

        return SearchResponse(ok=False, status="network_error", backend="duckduckgo_html", query=keywords, results=[], error="Vision module failed to resolve.", query_hash=q_hash, request_id=req_id, latency_ms=(time.monotonic() - start_time)*1000, degraded=bool(warnings), warnings=warnings)

    def _parse_html(self, content, limit, backend, query) -> SearchResponse:
        """
        Pure-stdlib DOM analysis via HTMLParser (Wave 14E: preserves PEP 703 GIL_ENABLED=False).
        """
        results = []
        q_hash = self._hash_query(query)
        raw_result_count = 0

        try:
            html_text = content.decode("utf-8", errors="replace") if isinstance(content, (bytes, bytearray)) else str(content)
            parser = _DDGResultHTMLParser()
            parser.feed(html_text)
            parser.close()
            result_nodes = parser.nodes
            raw_result_count = len(result_nodes)

            if not result_nodes:
                raise SearchParseError("No result nodes found; DOM may have changed or captcha returned")

            for node in result_nodes:
                if len(results) >= limit:
                    break

                href_raw = node.get("href")
                title_raw = "".join(node.get("title_parts", []))
                snippet_raw = "".join(node.get("snippet_parts", []))

                if href_raw and title_raw.strip():
                    clean_href = self._normalize_url(href_raw.strip())
                    if not clean_href:
                        continue

                    snippet_text = snippet_raw.strip()

                    results.append(SearchCandidate(
                        title=title_raw.strip(),
                        url=clean_href,
                        snippet=snippet_text,
                        snippet_present=bool(snippet_text),
                        rank=len(results),
                        backend=backend,
                    ))
        except SearchParseError as e:
            logger.error("search_parse_error", extra={"backend": backend, "query_hash": q_hash, "error": str(e)})
            return SearchResponse(ok=False, status="parse_error", backend=backend, query=query, results=[], error=str(e), parser_version="stdlib-html-parser-nogil")
        except Exception as e:
            logger.error("search_parse_failed", extra={"backend": backend, "query_hash": q_hash, "error": str(e)})
            return SearchResponse(ok=False, status="parse_error", backend=backend, query=query, results=[], error=str(e), parser_version="stdlib-html-parser-nogil")

        status: Literal["ok", "empty", "filtered_empty"] = "empty"
        if results:
            status = "ok"
        elif raw_result_count > 0 and not results:
            status = "filtered_empty"

        return SearchResponse(ok=bool(results), status=status, backend=backend, query=query, results=results, parser_version="stdlib-html-parser-nogil")
