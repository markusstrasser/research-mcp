"""Canonical corpus store helper module.

The store root is an explicit dependency. Callers construct a
``CorpusStore(root=...)`` at their process/config boundary and pass that handle
through every read/write path. There is deliberately no module-level default:
an omitted root is the production-footgun this package exists to avoid.

Key functions:
    get(paper_id) -> dict                  read metadata.json
    paper_path(paper_id) -> Path           directory for a paper_id
    derive_paper_id(doi, pmid, pdf_sha)    deterministic id (raises on collision)
    compute_parsed_sha(parsed_dir) -> str  content sha over parsed/ contents
    register_revision(paper_id, pdf)       archive current + bump to new pdf
    iter_papers() -> Iterator[str]         walk store
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from . import SCHEMA_VERSION


class CorpusError(Exception):
    """Base for expected, user-actionable corpus errors.

    The CLI catches these and prints a clean one-line message (no traceback);
    unexpected exceptions still surface their full traceback for debugging.
    """


class PaperStoreError(CorpusError):
    """Base for store errors."""


class OptionalDependencyError(CorpusError):
    """A requested parser/feature needs an optional dependency that isn't installed.

    Raised (e.g.) when `--parser marker-modal` is selected but the `modal` extra
    is absent — the message tells the caller how to install it or pick a local
    parser. modal is intentionally optional so consumers with their own pinned
    modal version are never silently upgraded.
    """


class DOICollisionError(PaperStoreError):
    """Two distinct DOIs slug-collide. Operator must disambiguate."""


class PaperNotFoundError(PaperStoreError):
    """get() called for an unknown paper_id."""


class ParseIntegrityError(PaperStoreError):
    """The pinned parse is missing or damaged on disk.

    ``metadata['parsed_sha256']`` names a parse that no ``parsed.<parser_id>/``
    carries, or the pinned dir has no ``page.md``. Reading another parse in its
    place could serve an archived or obsolete revision as the current text, so
    readers fail loud instead.
    """


class PathTraversalError(PaperStoreError):
    """A paper_id / sub-path resolved outside the corpus root.

    Raised when user-controlled id or URI sub-path contains ``..`` or absolute
    components that would escape the store root (e.g. ``doi_../../outside`` or
    ``corpus://../../etc/passwd``). Fails closed: we never mkdir/read/write
    outside the configured root.
    """


def safe_join(root: Path, *parts: str) -> Path:
    """Join ``parts`` onto ``root`` and guarantee the result stays under root.

    ``root`` is resolved canonically (following symlinks — on macOS ``/var`` →
    ``/private/var``) so the containment check is sound. Each part is rejected
    if empty, absolute, a drive/anchor, or ``..``; the fully-resolved result
    must be ``root`` itself or a descendant. Raises :class:`PathTraversalError`
    otherwise. This is the single chokepoint every root-join path uses.
    """
    root_resolved = Path(root).resolve()
    candidate = root_resolved
    for part in parts:
        part = str(part)
        # Reject obviously hostile components before the join so the error names
        # the offending id rather than a confusing resolved path.
        if part in ("", ".", ".."):
            raise PathTraversalError(
                f"path component {part!r} is not allowed (would escape corpus root)"
            )
        p = Path(part)
        if p.is_absolute() or p.drive or p.anchor:
            raise PathTraversalError(
                f"absolute path component {part!r} is not allowed under corpus root"
            )
        if ".." in p.parts:
            raise PathTraversalError(
                f"path component {part!r} contains '..' (would escape corpus root)"
            )
        candidate = candidate / part
    resolved = candidate.resolve()
    if resolved != root_resolved and not resolved.is_relative_to(root_resolved):
        raise PathTraversalError(
            f"resolved path {resolved} escapes corpus root {root_resolved}"
        )
    return resolved


# ---------------------------------------------------------------------------
# Store handle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorpusStore:
    """Explicit handle for one corpus filesystem root."""

    root: Path

    def __post_init__(self) -> None:
        root = Path(self.root).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(
                f"corpus root does not exist or is not a directory: {root}"
            )
        object.__setattr__(self, "root", root)

    @classmethod
    def default(cls) -> "CorpusStore":
        """The canonical substrate corpus root (`home.corpus_root()`), created if
        absent. Resolves $SUBSTRATE_HOME / the platform data dir — consumers use
        this instead of naming their own path."""
        from .home import corpus_root

        return cls(root=corpus_root(create=True))

    def paper_path(self, paper_id: str) -> Path:
        # Validate containment (raises PathTraversalError on `..`/absolute/escape)
        # but return the path joined onto the *un-resolved* root so existing
        # callers keep the same path semantics on the happy path.
        safe_join(self.root, paper_id)
        return self.root / paper_id

    def graph_db_path(self) -> Path:
        return self.root / "graph.duckdb"

    def derive_paper_id(
        self,
        doi: Optional[str] = None,
        pmid: Optional[str] = None,
        pdf_sha: Optional[str] = None,
        *,
        check_collision: bool = True,
    ) -> str:
        pid = derive_paper_id(doi=doi, pmid=pmid, pdf_sha=pdf_sha)
        if check_collision and doi:
            self._check_doi_collision(pid, doi)
        return pid

    def _check_doi_collision(self, pid: str, raw_doi: str) -> None:
        """Fail closed if pid already exists with a different DOI."""
        meta_path = self.paper_path(pid) / "metadata.json"
        if not meta_path.exists():
            return
        try:
            existing = json.loads(meta_path.read_text())
        except (json.JSONDecodeError, OSError) as exc:
            # An existing-but-unreadable metadata.json means we CANNOT verify the
            # new DOI doesn't collide with a different one already stored at this
            # pid. Silently returning would accept the new DOI and risk
            # overwriting / conflating two distinct papers — fail closed instead.
            raise DOICollisionError(
                f"cannot verify DOI collision for {pid!r}: metadata.json is "
                f"unreadable ({exc}). Repair or remove it before re-ingesting."
            ) from exc
        existing_doi = (existing.get("doi") or "").strip().lower()
        if existing_doi and existing_doi != raw_doi.strip().lower():
            raise DOICollisionError(
                f"DOI slug collision on {pid!r}: existing DOI {existing_doi!r} != new DOI "
                f"{raw_doi!r}. Disambiguate by appending __sha_<prefix> to the new id."
            )

    def get(self, paper_id: str) -> "PaperRecord":
        p = self.paper_path(paper_id)
        meta_path = p / "metadata.json"
        if not meta_path.exists():
            raise PaperNotFoundError(paper_id)
        return PaperRecord(
            paper_id=paper_id, metadata=json.loads(meta_path.read_text()), path=p
        )

    def exists(self, paper_id: str) -> bool:
        return (self.paper_path(paper_id) / "metadata.json").exists()

    def iter_papers(self) -> Iterator[str]:
        if not self.root.is_dir():
            # The root existed at construction; it vanishing (unmounted volume,
            # deleted dir) is a storage failure, not an empty corpus.
            raise FileNotFoundError(
                f"corpus root does not exist or is not a directory: {self.root}"
            )
        for entry in sorted(self.root.iterdir()):
            if entry.is_dir() and (entry / "metadata.json").exists():
                yield entry.name

    def write_metadata(self, paper_id: str, metadata: dict) -> None:
        p = self.paper_path(paper_id)
        p.mkdir(parents=True, exist_ok=True)
        metadata.setdefault("schema_version", SCHEMA_VERSION)
        metadata.setdefault("paper_id", paper_id)
        (p / "metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n"
        )

    def update_metadata(self, paper_id: str, **fields) -> dict:
        rec = self.get(paper_id)
        rec.metadata.update(fields)
        rec.metadata["last_updated"] = _now()
        self.write_metadata(paper_id, rec.metadata)
        return rec.metadata

    def register_revision(self, paper_id: str, new_pdf_path: Path) -> "RevisionResult":
        """Archive current paper.pdf + parsed/ and install new PDF."""
        rec = self.get(paper_id)
        if not rec.pdf_path.exists():
            raise PaperStoreError(f"no current paper.pdf for {paper_id}")
        prior_pdf_sha = rec.metadata.get("pdf_sha256") or sha256_file(rec.pdf_path)
        prior_parsed_sha = rec.metadata.get("parsed_sha256")
        prior_parser_id = (rec.metadata.get("parser", {}) or {}).get(
            "parser_id", "unknown"
        )

        new_pdf_sha = sha256_file(new_pdf_path)
        if new_pdf_sha == prior_pdf_sha:
            raise PaperStoreError(
                f"register_revision called but new PDF has same sha as current ({prior_pdf_sha[:16]}); "
                "use ingest's idempotency path instead"
            )

        # Resolve the active parse before touching anything: a damaged pin
        # (ParseIntegrityError) must abort the revision with the store intact.
        active_parse = rec.parsed_dir_active()

        # Stage the new PDF FIRST (copy to a temp file in the same dir → same
        # filesystem, so the final install is an atomic rename). Pre-fix the old
        # paper.pdf was moved to the archive BEFORE copying the new one in; a
        # copy failure (disk full, source vanished) then left the paper with no
        # active paper.pdf at all. Staging first means a copy failure preserves
        # the original untouched.
        staged = rec.path / f".paper.{new_pdf_sha[:8]}.pdf.tmp"
        try:
            shutil.copy2(str(new_pdf_path), str(staged))
        except OSError:
            staged.unlink(missing_ok=True)
            raise

        archived_pdf = rec.path / f"paper.{prior_pdf_sha[:8]}.pdf"
        shutil.move(str(rec.pdf_path), str(archived_pdf))

        archived_parsed = None
        if active_parse is not None:
            archived_parsed = rec.path / f"parsed.{prior_parser_id}.{prior_pdf_sha[:8]}"
            shutil.move(str(active_parse), str(archived_parsed))

        # Atomic swap of the staged copy into the active path.
        staged.replace(rec.pdf_path)

        revisions = list(rec.metadata.get("revisions", []))
        revisions.append(
            {
                "retired_at": _now(),
                "prior_pdf_sha256": prior_pdf_sha,
                "prior_parsed_sha256": prior_parsed_sha,
                "prior_parser_id": prior_parser_id,
            }
        )
        rec.metadata["revisions"] = revisions
        rec.metadata["pdf_sha256"] = new_pdf_sha
        rec.metadata.pop("parsed_sha256", None)
        rec.metadata["last_updated"] = _now()
        self.write_metadata(paper_id, rec.metadata)

        return RevisionResult(
            paper_id=paper_id,
            prior_pdf_sha256=prior_pdf_sha,
            prior_parsed_sha256=prior_parsed_sha,
            new_pdf_sha256=new_pdf_sha,
            archived_pdf=archived_pdf,
            archived_parsed=archived_parsed,
        )


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


def _slug_doi(doi: str) -> str:
    """Normalize a DOI into a filesystem-safe slug.

    Lowercase, then replace non-alphanumerics with `_`, then collapse consecutive
    underscores, then strip trailing `_`.

    >>> _slug_doi("10.1097/FPC.0000000000000456")
    '10_1097_fpc_0000000000000456'
    """
    s = doi.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")


def derive_paper_id(
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
    pdf_sha: Optional[str] = None,
) -> str:
    """Derive a deterministic paper_id.

    Precedence: DOI > PMID > pdf_sha. Raises DOICollisionError if a DOI slug
    collides with an existing paper that has a *different* DOI.
    """
    if doi:
        slug = _slug_doi(doi)
        return f"doi_{slug}"
    if pmid:
        pmid_clean = str(pmid).strip()
        if not pmid_clean.isdigit():
            raise PaperStoreError(f"PMID must be numeric, got: {pmid!r}")
        return f"pmid_{pmid_clean}"
    if pdf_sha:
        prefix = pdf_sha.replace("sha256:", "")[:16]
        if len(prefix) < 16:
            raise PaperStoreError("pdf_sha must be at least 16 hex chars")
        return f"sha_{prefix}"
    raise PaperStoreError("derive_paper_id requires at least one of doi, pmid, pdf_sha")


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_parsed_sha(parsed_dir: Path) -> str:
    """Content-address a parsed/ directory.

    Hashes the sorted list of (relpath, sha256) entries for all regular files
    inside parsed_dir, excluding any pre-existing `parsed.sha256` file.
    """
    if not parsed_dir.is_dir():
        raise PaperStoreError(f"parsed_dir does not exist: {parsed_dir}")
    entries = []
    for sub in sorted(parsed_dir.rglob("*")):
        if not sub.is_file():
            continue
        rel = sub.relative_to(parsed_dir).as_posix()
        if rel == "parsed.sha256":
            continue
        entries.append((rel, sha256_file(sub)))
    h = hashlib.sha256()
    for rel, file_sha in entries:
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(file_sha.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


@dataclass
class PaperRecord:
    paper_id: str
    metadata: dict
    path: Path

    @property
    def pdf_path(self) -> Path:
        return self.path / "paper.pdf"

    def parsed_dirs(self) -> list[Path]:
        """Every parser-addressed parse dir (``parsed.<parser_id>/``), sorted."""
        return sorted(d for d in self.path.glob("parsed.*") if d.is_dir())

    def parsed_dir_active(self) -> Path | None:
        """The active parse dir: the ``parsed.<parser_id>/`` whose
        ``parsed.sha256`` matches ``metadata['parsed_sha256']``.

        Parses are immutable and parser-addressed (``ingest._write_parsed``);
        the active one is pinned by ``metadata['parsed_sha256']``. No pin means
        no active parse (``None``): revisions archive the old parse as
        ``parsed.<parser_id>.<sha8>/`` and drop the pin, so any unpinned dir may
        be obsolete. A pin that matches no dir raises
        :class:`ParseIntegrityError` instead of guessing another parse.
        """
        want = (self.metadata or {}).get("parsed_sha256")
        if not want:
            return None
        for d in self.parsed_dirs():
            sha = d / "parsed.sha256"
            if sha.exists() and sha.read_text().strip() == want:
                return d
        raise ParseIntegrityError(
            f"{self.paper_id}: metadata pins parsed_sha256={want[:16]} but no "
            f"parsed.*/ dir carries it"
        )

    def unpinned_parse_dirs(self) -> list[Path]:
        """Parse dirs on disk that are not the active parse (archived revisions,
        superseded parsers, or parses whose pin was never written)."""
        try:
            active = self.parsed_dir_active()
        except ParseIntegrityError:
            active = None
        return [d for d in self.parsed_dirs() if d != active]

    def parsed_markdown_path(self) -> Path | None:
        """The active parsed markdown (``parsed.<parser_id>/page.md``), or
        ``None`` if unparsed. The sole entry point for reading parsed text —
        consumers MUST use this, never a hand-built path.

        Raises :class:`ParseIntegrityError` when the pinned parse is missing or
        has no ``page.md`` — a damaged parse is not the same as no parse."""
        d = self.parsed_dir_active()
        if d is None:
            return None
        md = d / "page.md"
        if not md.exists():
            raise ParseIntegrityError(
                f"{self.paper_id}: pinned parse {d.name} has no page.md"
            )
        return md


# ---------------------------------------------------------------------------
# Write — metadata + paths
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Revisions
# ---------------------------------------------------------------------------


@dataclass
class RevisionResult:
    paper_id: str
    prior_pdf_sha256: str
    prior_parsed_sha256: Optional[str]
    new_pdf_sha256: str
    archived_pdf: Path
    archived_parsed: Optional[Path]


# ---------------------------------------------------------------------------
# parser.json helpers
# ---------------------------------------------------------------------------


def make_parser_id(
    marker_version: str, surya_version: str, llm: Optional[str], config_md5: str
) -> str:
    llm_part = llm or "none"
    return f"marker-{marker_version}+surya-{surya_version}+llm-{llm_part}+cfg-{config_md5[:8]}"


def make_config_md5(config: dict) -> str:
    blob = json.dumps(config, sort_keys=True).encode("utf-8")
    return hashlib.md5(blob).hexdigest()
