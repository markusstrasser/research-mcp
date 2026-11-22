"""Ingest a source (PDF, HTML/URL) into the canonical store.

CLI:
    corpus ingest --pdf <path> [--doi …] [--pmid …] [--parser mineru|pymupdf4llm|gpt-vision]
    corpus ingest --url <url>  [--source-type webpage|blog_post|news]
    corpus ingest --html <path> --source-url <url>
    corpus ingest --revise --pdf <new> --paper-id <id>

Outputs per source:
    paper.pdf  (paper-typed sources only — copied bytes)
    parsed.<parser_id>/page.md
    parsed.<parser_id>/parser.json
    parsed.<parser_id>/parsed.sha256
    metadata.json

Per the SCHEMA.md immutability rule, parsed dirs are addressed by `parser_id`
(MinerU version + backend + config_md5) — re-parses with new parser/config
write to a new dir, never mutate an existing one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from . import SCHEMA_VERSION
from . import parse_health
from . import store as ps
from .store import CorpusStore
from .extract import DEFAULT_PARSER, ExtractResult, extract as run_extract
from .extract._common import config_md5


# ---------------------------------------------------------------------------
# Public API — PDF ingest
# ---------------------------------------------------------------------------


def ingest_pdf(
    store: CorpusStore,
    pdf_path: Path,
    *,
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
    title: Optional[str] = None,
    parser: Optional[str] = None,
    parser_config: Optional[dict] = None,
    source_type: str = "paper",
    extra_metadata: Optional[dict] = None,
    skip_parse: bool = False,
) -> dict:
    """Ingest a single PDF. Returns the final metadata dict.

    Idempotent on (pdf_sha256, parser_id). If the paper already has a
    parsed.<parser_id>/ for the same PDF + parser config, this is a no-op.
    """
    pdf_path = Path(pdf_path).expanduser().resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected .pdf, got: {pdf_path}")

    pdf_sha = ps.sha256_file(pdf_path)
    paper_id = store.derive_paper_id(doi=doi, pmid=pmid, pdf_sha=pdf_sha)
    p_path = store.paper_path(paper_id)
    p_path.mkdir(parents=True, exist_ok=True)

    # Idempotency: same PDF + already-parsed → no-op (any parser_id satisfies)
    if store.exists(paper_id):
        existing = store.get(paper_id)
        existing_pdf_sha = existing.metadata.get("pdf_sha256")
        if existing_pdf_sha == pdf_sha and _has_active_parse(existing):
            print(f"  ✓ {paper_id} already ingested (pdf_sha256 match) — no-op")
            return existing.metadata
        if existing_pdf_sha and existing_pdf_sha != pdf_sha:
            raise ps.PaperStoreError(
                f"{paper_id} already has a different pdf_sha256 "
                f"({existing_pdf_sha[:16]} vs new {pdf_sha[:16]}). "
                "Use `corpus ingest --revise` to record a revision."
            )

    # Copy PDF into store
    dest_pdf = p_path / "paper.pdf"
    if not dest_pdf.exists() or ps.sha256_file(dest_pdf) != pdf_sha:
        shutil.copy2(str(pdf_path), str(dest_pdf))

    # Initial metadata
    metadata = _initial_metadata(
        paper_id,
        source_type=source_type,
        doi=doi,
        pmid=pmid,
        title=title,
        pdf_sha=pdf_sha,
        content_hash=pdf_sha,
        extra_metadata=extra_metadata,
    )

    if skip_parse:
        # Parse-less ingest is a legitimate terminal state — commit metadata now.
        store.write_metadata(paper_id, metadata)
        print(f"  ✓ {paper_id} ingested (skip_parse=True)")
        return metadata

    # Parse via dispatch BEFORE committing metadata. Pre-fix metadata.json was
    # written first, so a parse failure left a paper record with no valid parse
    # (parsed_sha256 absent) yet visible to store.exists(). Now we parse first,
    # populate the parsed fields, and write metadata ONCE — a parse failure
    # leaves a stray paper.pdf but no metadata.json (store.exists() → False,
    # re-ingestable), instead of a half-written record.
    chosen_parser = parser or DEFAULT_PARSER.get(source_type, "pymupdf4llm")
    result = run_extract(
        content=dest_pdf,
        source_type=source_type,
        parser=chosen_parser,
        parser_config=parser_config,
    )
    parsed_dir = _write_parsed(p_path, result, source="pdf")

    metadata["parsed_sha256"] = (parsed_dir / "parsed.sha256").read_text().strip()
    metadata["parser"] = json.loads((parsed_dir / "parser.json").read_text())
    metadata["last_updated"] = ps._now()
    store.write_metadata(paper_id, metadata)

    print(
        f"  ✓ {paper_id} ingested  parser_id={result.parser_id}  "
        f"parsed_sha={metadata['parsed_sha256'][:16]}"
    )
    return metadata


# ---------------------------------------------------------------------------
# Public API — URL / HTML ingest
# ---------------------------------------------------------------------------


def ingest_url(
    store: CorpusStore,
    url: str,
    *,
    source_type: str = "webpage",
    title: Optional[str] = None,
    parser: Optional[str] = None,
    parser_config: Optional[dict] = None,
    extra_metadata: Optional[dict] = None,
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
) -> dict:
    """Fetch a URL via httpx + extract via trafilatura. Returns metadata.

    When doi/pmid is supplied the parse lands under the canonical doi_/pmid_ id
    (a known paper read from its publisher/PMC page), not a content-addressed sha_."""
    # Fetch first so we have content_hash before deriving the source_id
    import httpx  # type: ignore

    r = httpx.get(
        url,
        timeout=30.0,
        follow_redirects=True,
        headers={"User-Agent": "research-mcp/0.2 (+local corpus)"},
    )
    r.raise_for_status()
    html_bytes = r.content
    return _ingest_html_bytes(
        store,
        html_bytes,
        url=url,
        source_type=source_type,
        title=title,
        parser=parser or "trafilatura",
        parser_config=parser_config,
        extra_metadata=extra_metadata,
        doi=doi,
        pmid=pmid,
    )


def ingest_html(
    store: CorpusStore,
    html_path: Path,
    *,
    source_url: str,
    source_type: str = "webpage",
    title: Optional[str] = None,
    parser_config: Optional[dict] = None,
    extra_metadata: Optional[dict] = None,
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
) -> dict:
    """Ingest a caller-provided HTML file (when fetch happens elsewhere). With
    doi/pmid the parse lands under the canonical doi_/pmid_ id."""
    html_path = Path(html_path).expanduser().resolve()
    return _ingest_html_bytes(
        store,
        html_path.read_bytes(),
        url=source_url,
        source_type=source_type,
        title=title,
        parser="trafilatura",
        parser_config=parser_config,
        extra_metadata=extra_metadata,
        doi=doi,
        pmid=pmid,
    )


def ingest_jats(
    store: CorpusStore,
    jats_path: Path,
    *,
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
    title: Optional[str] = None,
    source_url: Optional[str] = None,
    parser_config: Optional[dict] = None,
    source_type: str = "paper",
    extra_metadata: Optional[dict] = None,
    revise: bool = False,
) -> dict:
    """Ingest a JATS XML full text while preserving DOI/PMID paper identity."""
    jats_path = Path(jats_path).expanduser().resolve()
    if not jats_path.exists():
        raise FileNotFoundError(f"JATS XML not found: {jats_path}")
    if not doi and not pmid:
        raise ValueError(
            "JATS ingest requires --doi or --pmid for stable paper identity"
        )

    xml_bytes = jats_path.read_bytes()
    content_hash = hashlib.sha256(xml_bytes).hexdigest()
    paper_id = store.derive_paper_id(doi=doi, pmid=pmid, pdf_sha=None)
    p_path = store.paper_path(paper_id)
    p_path.mkdir(parents=True, exist_ok=True)

    if store.exists(paper_id):
        existing = store.get(paper_id)
        existing_hash = existing.metadata.get("content_hash")
        if existing_hash == content_hash and _has_active_parse(existing):
            print(f"  ✓ {paper_id} already ingested (jats content_hash match) — no-op")
            return existing.metadata
        # A legacy row may have NO content_hash. We then can't confirm the
        # stored content matches the new fetch — treat the unknown hash as a
        # potential revision (archive first) rather than silently overwriting.
        # Both the different-hash and the missing-hash cases require --revise.
        if existing_hash != content_hash:
            if not revise:
                shown = existing_hash[:16] if existing_hash else "<unknown — legacy row>"
                raise ps.PaperStoreError(
                    f"{paper_id} already has different (or unverifiable) source "
                    f"content ({shown} vs new {content_hash[:16]}). "
                    "Use --revise --jats to record a revision."
                )
            _archive_nonpdf_revision(existing, new_content_hash=content_hash)
        prior_revisions = list(existing.metadata.get("revisions", []))
    else:
        prior_revisions = []

    (p_path / "source.jats.xml").write_bytes(xml_bytes)
    metadata = _initial_metadata(
        paper_id,
        source_type=source_type,
        doi=doi,
        pmid=pmid,
        title=title,
        pdf_sha=None,
        content_hash=content_hash,
        extra_metadata={
            "source_url": source_url,
            "jats_sha256": content_hash,
            **(extra_metadata or {}),
        },
    )
    metadata["revisions"] = prior_revisions

    # Parse before committing metadata.json (partial-write fix, same as
    # ingest_pdf): a parse failure leaves source.jats.xml + no metadata.json.
    result = _extract_jats_with_pandoc(jats_path, parser_config=parser_config)
    parsed_dir = _write_parsed(p_path, result, source="jats")

    metadata["parsed_sha256"] = (parsed_dir / "parsed.sha256").read_text().strip()
    metadata["parser"] = json.loads((parsed_dir / "parser.json").read_text())
    metadata["last_updated"] = ps._now()
    store.write_metadata(paper_id, metadata)

    print(
        f"  ✓ {paper_id} ingested from JATS  "
        f"parser_id={result.parser_id}  parsed_sha={metadata['parsed_sha256'][:16]}"
    )
    return metadata


# ---------------------------------------------------------------------------
# Public API — revision
# ---------------------------------------------------------------------------


def revise_pdf(
    store: CorpusStore,
    paper_id: str,
    new_pdf_path: Path,
    *,
    parser: Optional[str] = None,
    parser_config: Optional[dict] = None,
) -> dict:
    """Archive current PDF, install new, re-parse with the chosen parser."""
    new_pdf_path = Path(new_pdf_path).expanduser().resolve()
    res = store.register_revision(paper_id, new_pdf_path)
    p_path = store.paper_path(paper_id)

    chosen_parser = parser or "mineru"
    result = run_extract(
        content=p_path / "paper.pdf",
        source_type="paper",
        parser=chosen_parser,
        parser_config=parser_config,
    )
    parsed_dir = _write_parsed(p_path, result, source="pdf")

    meta = store.update_metadata(
        paper_id,
        parsed_sha256=(parsed_dir / "parsed.sha256").read_text().strip(),
        parser=json.loads((parsed_dir / "parser.json").read_text()),
    )
    print(
        f"  ✓ {paper_id} revised  new_pdf_sha={res.new_pdf_sha256[:16]}  "
        f"parser_id={result.parser_id}"
    )
    return meta


# ---------------------------------------------------------------------------
# Public API — re-parse (add/swap a parse for an already-ingested PDF)
# ---------------------------------------------------------------------------


def reparse_pdf(
    store: CorpusStore,
    paper_id: str,
    *,
    parser: Optional[str] = None,
    parser_config: Optional[dict] = None,
) -> dict:
    """Parse an already-ingested PDF with a (different) parser, in place.

    `ingest_pdf` is idempotent on (pdf_sha, *any* existing parse) and will NOT
    re-parse once a source has been parsed once — so a fresh parse with a
    different parser was previously unreachable from the CLI despite the
    parser-addressed `parsed.<parser_id>/` layout being built for exactly that.
    `reparse_pdf` is the explicit opt-in: it runs the chosen parser against the
    stored `paper.pdf`, writes a new immutable `parsed.<parser_id>/` dir, and
    repoints the active parse at it. Prior parse dirs are kept on disk and stay
    addressable (SCHEMA.md immutability). The PDF bytes are never re-copied.
    """
    rec = store.get(paper_id)  # PaperNotFoundError if unknown
    if not rec.pdf_path.exists():
        raise ps.PaperStoreError(
            f"{paper_id} has no stored paper.pdf to reparse "
            "(non-PDF source, or the PDF was archived by a revision)."
        )
    source_type = rec.metadata.get("source_type") or "paper"
    chosen_parser = parser or DEFAULT_PARSER.get(source_type, "pymupdf4llm")
    result = run_extract(
        content=rec.pdf_path,
        source_type=source_type,
        parser=chosen_parser,
        parser_config=parser_config,
    )
    parsed_dir = _write_parsed(rec.path, result, source="pdf")

    meta = store.update_metadata(
        paper_id,
        parsed_sha256=(parsed_dir / "parsed.sha256").read_text().strip(),
        parser=json.loads((parsed_dir / "parser.json").read_text()),
    )
    n_parses = len(rec.parsed_dirs())
    print(
        f"  ✓ {paper_id} reparsed  parser_id={result.parser_id}  "
        f"parsed_sha={meta['parsed_sha256'][:16]}  ({n_parses} parse(s) on disk)"
    )
    return meta


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _initial_metadata(
    source_id: str,
    *,
    source_type: str,
    doi: Optional[str],
    pmid: Optional[str],
    title: Optional[str],
    pdf_sha: Optional[str],
    content_hash: str,
    extra_metadata: Optional[dict],
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_id": source_id,
        "paper_id": source_id,  # back-compat alias for paper-typed consumers
        "source_type": source_type,
        "content_hash": content_hash,
        "doi": doi,
        "pmid": pmid,
        "title": title,
        "pdf_sha256": pdf_sha,
        "retrieved_at": ps._now(),
        "last_updated": ps._now(),
        "fabio_class": None,
        "wikidata_qid": None,
        "openalex_id": None,
        "retraction_status": "active",
        "revisions": [],
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return metadata


def _write_parsed(p_path: Path, result: ExtractResult, *, source: str) -> Path:
    """Write a parsed.<parser_id>/ dir. Immutable per SCHEMA.md."""
    # Content-validity gate (single-sourced in parse_health): refuse to store a parse
    # that is not a real document — an empty/failed parse or a bot-challenge interstitial
    # a URL fetcher captured instead of the paper. Fail LOUDLY here so the stub never
    # masquerades as a parsed source for any consumer; the caller records a failed fetch
    # (re-attemptable) instead of a false success.
    problem = parse_health.ingest_reject_reason(result.parsed_markdown)
    if problem:
        raise parse_health.ContentValidityError(
            f"refusing to store {problem!r} parse for {source!r}: "
            f"{len(result.parsed_markdown.strip())} chars from "
            f"{result.parser_id} — a bot-challenge or failed fetch, not a document"
        )
    parsed_dir = p_path / f"parsed.{result.parser_id}"
    parsed_dir.mkdir(parents=True, exist_ok=True)
    (parsed_dir / "page.md").write_text(result.parsed_markdown, encoding="utf-8")

    # Copy any staged image crops (Marker emits _page_*.jpeg / .png in extras).
    extras = result.extras or {}
    for img_path_str in extras.get("image_paths") or []:
        img = Path(img_path_str)
        if img.exists():
            shutil.copy2(str(img), str(parsed_dir / img.name))

    # Persist extras without the image_paths field (paths reference temp dirs).
    extras_for_meta = {k: v for k, v in extras.items() if k != "image_paths"}
    parser_json = {
        "parser_id": result.parser_id,
        "parser_config_md5": result.parser_config_md5,
        "char_count": result.char_count,
        "page_count": result.page_count,
        "extras": extras_for_meta or None,
        "source": source,
        "ts": ps._now(),
    }
    (parsed_dir / "parser.json").write_text(
        json.dumps(parser_json, indent=2, sort_keys=True), encoding="utf-8"
    )
    parsed_sha = ps.compute_parsed_sha(parsed_dir)
    (parsed_dir / "parsed.sha256").write_text(parsed_sha + "\n")
    return parsed_dir


def _has_active_parse(rec: ps.PaperRecord) -> bool:
    """True if the record's pinned parse is present and readable.

    Any-parse-dir-on-disk is the wrong test: a revision leaves the old parse
    archived as ``parsed.<parser_id>.<sha8>/`` with no pin, and treating that
    as "already parsed" made re-ingest of the new bytes a silent no-op. A
    damaged pin also returns False so the re-ingest re-parses and repins.
    """
    try:
        return rec.parsed_markdown_path() is not None
    except ps.ParseIntegrityError:
        return False


def _archive_nonpdf_revision(rec, *, new_content_hash: str) -> None:
    """Archive current source bytes before replacing a source with non-PDF full text."""
    prior_pdf_sha = rec.metadata.get("pdf_sha256")
    prior_content_hash = rec.metadata.get("content_hash")
    prior_parsed_sha = rec.metadata.get("parsed_sha256")
    prior_parser_id = (rec.metadata.get("parser", {}) or {}).get("parser_id", "unknown")
    # Resolve before moving anything: a damaged pin must abort with the store intact.
    active_parse = rec.parsed_dir_active()

    archived_pdf = None
    if rec.pdf_path.exists():
        if not prior_pdf_sha:
            prior_pdf_sha = ps.sha256_file(rec.pdf_path)
        archived_pdf = rec.path / f"paper.{prior_pdf_sha[:8]}.pdf"
        shutil.move(str(rec.pdf_path), str(archived_pdf))

    archived_parsed = None
    if active_parse is not None:
        suffix = (prior_content_hash or prior_pdf_sha or "unknown")[:8]
        archived_parsed = rec.path / f"parsed.{prior_parser_id}.{suffix}"
        shutil.move(str(active_parse), str(archived_parsed))

    revisions = list(rec.metadata.get("revisions", []))
    revisions.append(
        {
            "retired_at": ps._now(),
            "prior_pdf_sha256": prior_pdf_sha,
            "prior_content_hash": prior_content_hash,
            "prior_parsed_sha256": prior_parsed_sha,
            "prior_parser_id": prior_parser_id,
            "new_content_hash": new_content_hash,
            "archived_pdf": archived_pdf.name if archived_pdf else None,
            "archived_parsed": archived_parsed.name if archived_parsed else None,
        }
    )
    rec.metadata["revisions"] = revisions
    rec.metadata.pop("pdf_sha256", None)
    rec.metadata.pop("parsed_sha256", None)
    rec.metadata["last_updated"] = ps._now()


# Cleaning revision tag — bump when clean_jats_markdown's behavior changes so
# cleaned parses get a fresh content-addressed parser_id (never collide with the
# raw pre-cleaning parses that already exist in the store). Forward-only.
JATS_CLEAN_REVISION = "jats-clean-v1"

# Pandoc's `jats -> markdown` superscript citation anchor: `^[@key]^`, including
# joined runs `^[@CR1],[@CR2]^` and en-dash ranges `^[@CR1]--[@CR3]^`. Citation
# keys are alnum + `-`/`.`/`:` (e.g. @CR30, @R1, @dlac045-B1). Match the whole
# superscript run over one-or-more `[@key]` groups joined by `,`, `--`, or a
# unicode en/em dash, with optional surrounding whitespace.
_JATS_CITE_ANCHOR_RE = re.compile(
    r"\^\[@[\w.:-]+\](?:\s*(?:,|--|[–—])\s*\[@[\w.:-]+\])*\^"
)
# Heading / span attribute blocks pandoc appends: `{#sec1}`, `{.unnumbered}`,
# `{#id .class key=val}`. Strip the whole trailing brace block (leading ws too).
_JATS_ATTR_BLOCK_RE = re.compile(r"[ \t]*\{[#.][^}\n]*\}")
# Escaped allele star: pandoc emits `\*` for a literal `*` (e.g. `CYP2C19\*36`,
# `UGT1A1\*28`). Unescaping RESTORES allele notation. Scoped to `\*` only — other
# pandoc escapes (`\<`, `\>`, `\[`) are left untouched.
_JATS_ESCAPED_STAR_RE = re.compile(r"\\\*")


def clean_jats_markdown(md: str) -> str:
    """Strip pandoc-JATS noise from extracted markdown.

    Removes:
      - superscript citation anchors (`^[@CR30]^`, `^[@R1],[@R2]^`) — pure noise
        that breaks byte-exact faithfulness scoring and confuses LLM extraction.
      - heading/span attribute blocks (`{#sec1}`, `{.unnumbered}`).
    Unescapes:
      - `\\*` -> `*`, restoring allele notation (`CYP2C19\\*36` -> `CYP2C19*36`).

    Deliberately does NOT touch:
      - bare `*` — semantic (allele stars and emphasis are ambiguous at this
        layer; an eval will later decide whether to strip emphasis `*...*`).
      - other pandoc escapes (`\\<`, `\\[`) — out of scope for this pass.
    """
    md = _JATS_CITE_ANCHOR_RE.sub("", md)
    md = _JATS_ATTR_BLOCK_RE.sub("", md)
    md = _JATS_ESCAPED_STAR_RE.sub("*", md)
    return md


def _extract_jats_with_pandoc(
    jats_path: Path,
    *,
    parser_config: Optional[dict],
) -> ExtractResult:
    # Fold the cleaning revision into the content-addressed config hash so cleaned
    # parses earn a NEW parser_id distinct from any raw (pre-cleaning) parse in
    # the store. Forward-only: existing raw parses are never reparsed here.
    cfg_for_hash = dict(parser_config or {})
    cfg_for_hash["_jats_clean"] = JATS_CLEAN_REVISION
    cfg_md5 = config_md5(cfg_for_hash)
    pandoc_version = _pandoc_version()
    proc = subprocess.run(
        ["pandoc", "-f", "jats", "-t", "markdown", str(jats_path)],
        check=True,
        text=True,
        capture_output=True,
    )
    markdown = clean_jats_markdown(proc.stdout).strip() + "\n"
    if len(markdown.strip()) < 100:
        raise RuntimeError(f"pandoc produced too little markdown for {jats_path}")
    return ExtractResult(
        parser_id=f"jats-pandoc@{pandoc_version}+cfg-{cfg_md5[:8]}",
        parsed_markdown=markdown,
        parser_config_md5=cfg_md5,
        page_count=None,
        char_count=len(markdown),
        extras={"jats_path": str(jats_path)},
    )


def _pandoc_version() -> str:
    proc = subprocess.run(
        ["pandoc", "--version"],
        check=True,
        text=True,
        capture_output=True,
    )
    first = (proc.stdout.splitlines() or ["pandoc unknown"])[0]
    match = re.search(r"pandoc\s+([^\s]+)", first)
    return match.group(1) if match else "unknown"


def _ingest_html_bytes(
    store: CorpusStore,
    html_bytes: bytes,
    *,
    url: str,
    source_type: str,
    title: Optional[str],
    parser: str,
    parser_config: Optional[dict],
    extra_metadata: Optional[dict],
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
) -> dict:
    import hashlib
    from .extract import html_trafilatura

    content_hash = hashlib.sha256(html_bytes).hexdigest()
    # Paper identity: a URL-fetched full text of a KNOWN paper (doi/pmid supplied)
    # lands under its canonical doi_/pmid_ id — so a consumer addressing the source
    # by DOI (e.g. phenome grounding's canonical_source_id) finds the parse. Without
    # doi/pmid it stays a content-addressed sha_ id (an identity-less webpage).
    if doi or pmid:
        source_id = store.derive_paper_id(doi=doi, pmid=pmid, pdf_sha=None)
    else:
        source_id = f"sha_{content_hash[:16]}"

    p_path = store.paper_path(source_id)
    p_path.mkdir(parents=True, exist_ok=True)

    # Idempotency guard (parity with ingest_pdf): a re-fetch of the same URL whose
    # content hash is unchanged and which already has a parse is a no-op — don't
    # rewrite. PDF/JATS had this; HTML did not, so every re-fetch rewrote.
    if store.exists(source_id):
        existing = store.get(source_id)
        if existing.metadata.get("content_hash") == content_hash and _has_active_parse(existing):
            print(f"  ✓ {source_id} already ingested (content_hash match) — no-op")
            return existing.metadata

    metadata = _initial_metadata(
        source_id,
        source_type=source_type,
        doi=doi,
        pmid=pmid,
        title=title,
        pdf_sha=None,
        content_hash=content_hash,
        extra_metadata={"source_url": url, **(extra_metadata or {})},
    )

    # Keep the first capture for diagnosis. A rejected refresh must leave
    # the raw input for the currently published parse intact.
    source_path = p_path / "source.html"
    has_previous_html = source_path.is_file()
    if not has_previous_html:
        source_path.write_bytes(html_bytes)
    result = html_trafilatura.extract_from_bytes(
        html_bytes,
        parser_config=parser_config,
        url=url,
    )
    parsed_dir = _write_parsed(p_path, result, source="html")
    if has_previous_html:
        source_path.write_bytes(html_bytes)

    metadata["parsed_sha256"] = (parsed_dir / "parsed.sha256").read_text().strip()
    metadata["parser"] = json.loads((parsed_dir / "parser.json").read_text())
    metadata["last_updated"] = ps._now()
    store.write_metadata(source_id, metadata)

    print(
        f"  ✓ {source_id} ingested from {url}  "
        f"parser_id={result.parser_id}  chars={result.char_count}"
    )
    return metadata


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_cli(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "ingest",
        help="Ingest a PDF / URL / HTML into the corpus store",
    )
    # Not required: `--reparse --paper-id <id>` re-parses an already-stored PDF
    # with no source input. _cmd_ingest validates that a source or --reparse is given.
    grp = p.add_mutually_exclusive_group(required=False)
    grp.add_argument("--pdf", help="Path to a PDF")
    grp.add_argument("--url", help="URL to fetch + extract via trafilatura")
    grp.add_argument("--html", help="Path to a local HTML file (use with --source-url)")
    grp.add_argument("--jats", help="Path to a local JATS XML full text")

    p.add_argument("--source-url", help="Origin URL when ingesting --html")
    p.add_argument("--doi", default=None)
    p.add_argument("--pmid", default=None)
    p.add_argument("--title", default=None)
    p.add_argument(
        "--source-type",
        default=None,
        help="paper|preprint|database_release|regulatory_filing|tool_output|"
        "webpage|blog_post|news|other  (default depends on input)",
    )
    p.add_argument(
        "--parser",
        default=None,
        help="marker-modal|mineru|pymupdf4llm|trafilatura|marker|gpt-vision "
        "(override default). Papers/preprints default to marker-modal "
        "(Marker 2 balanced + Gemini 3 Flash on Modal); "
        "'marker' is local fast+no-OCR opt-in (no VLM/LLM).",
    )
    p.add_argument(
        "--revise",
        action="store_true",
        help="Treat this as a revision; --paper-id required (PDF only)",
    )
    p.add_argument(
        "--reparse",
        action="store_true",
        help="Re-parse an already-ingested PDF with a different --parser: adds a "
        "parser-addressed parse and repoints the active one (prior parses kept). "
        "Identify the source with --paper-id or --doi/--pmid; no source input needed.",
    )
    p.add_argument(
        "--paper-id", default=None, help="Required with --revise / --reparse"
    )
    p.add_argument(
        "--skip-parse",
        action="store_true",
        help="Copy bytes + write metadata, skip parsing",
    )
    p.set_defaults(func=_cmd_ingest)


def _cmd_ingest(args: argparse.Namespace) -> int:
    if args.reparse:
        if args.revise:
            print("--reparse and --revise are mutually exclusive", file=sys.stderr)
            return 2
        paper_id = args.paper_id
        if not paper_id and (args.doi or args.pmid):
            paper_id = args.corpus_store.derive_paper_id(
                doi=args.doi, pmid=args.pmid, check_collision=False
            )
        if not paper_id:
            print("--reparse requires --paper-id (or --doi/--pmid)", file=sys.stderr)
            return 2
        reparse_pdf(args.corpus_store, paper_id, parser=args.parser)
        return 0
    if args.pdf:
        pdf = Path(args.pdf)
        if args.revise:
            if not args.paper_id:
                print("--revise requires --paper-id", file=sys.stderr)
                return 2
            revise_pdf(args.corpus_store, args.paper_id, pdf, parser=args.parser)
            return 0
        ingest_pdf(
            args.corpus_store,
            pdf,
            doi=args.doi,
            pmid=args.pmid,
            title=args.title,
            source_type=args.source_type or "paper",
            parser=args.parser,
            skip_parse=args.skip_parse,
        )
        return 0
    if args.url:
        ingest_url(
            args.corpus_store,
            args.url,
            source_type=args.source_type
            or ("paper" if (args.doi or args.pmid) else "webpage"),
            title=args.title,
            parser=args.parser,
            doi=args.doi,
            pmid=args.pmid,
        )
        return 0
    if args.html:
        if not args.source_url:
            print("--html requires --source-url", file=sys.stderr)
            return 2
        ingest_html(
            args.corpus_store,
            Path(args.html),
            source_url=args.source_url,
            source_type=args.source_type
            or ("paper" if (args.doi or args.pmid) else "webpage"),
            title=args.title,
            doi=args.doi,
            pmid=args.pmid,
        )
        return 0
    if args.jats:
        ingest_jats(
            args.corpus_store,
            Path(args.jats),
            doi=args.doi,
            pmid=args.pmid,
            title=args.title,
            source_url=args.source_url,
            source_type=args.source_type or "paper",
            revise=args.revise,
        )
        return 0
    print("nothing to ingest", file=sys.stderr)
    return 2
