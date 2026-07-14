"""Stable paper/source identifiers accepted by the local corpus store."""

from __future__ import annotations

import re

_SLUG_NONALNUM = re.compile(r"[^a-z0-9]+")
_SLUG_REPEATED = re.compile(r"_+")
_DOI_BARE = re.compile(r"^10\.\d{4,9}/")
_PMID_BARE = re.compile(r"^\d{6,9}$")
_PMCID_BARE = re.compile(r"^PMC\d+$", re.IGNORECASE)


def slug_doi(doi: str) -> str:
    """Convert a DOI to the filesystem-safe identifier component."""
    value = _SLUG_NONALNUM.sub("_", doi.strip().lower())
    return _SLUG_REPEATED.sub("_", value).strip("_")


def derive_source_id(
    *,
    doi: str | None = None,
    pmid: str | None = None,
    pmcid: str | None = None,
    content_sha256: str | None = None,
) -> str:
    """Derive a deterministic source id; prefer DOI, PMID, then PMCID/hash."""
    if doi:
        return f"doi_{slug_doi(doi)}"
    if pmid:
        clean = str(pmid).strip()
        if not clean.isdigit():
            raise ValueError(f"PMID must be numeric, got {pmid!r}")
        return f"pmid_{clean}"
    if pmcid:
        clean = pmcid.strip().upper()
        if not clean.startswith("PMC"):
            clean = f"PMC{clean}"
        return f"pmcid_{clean.lower()}"
    if content_sha256:
        prefix = content_sha256.removeprefix("sha256:")[:16]
        if len(prefix) < 16:
            raise ValueError("content_sha256 must be at least 16 hex chars")
        return f"sha_{prefix}"
    raise ValueError(
        "derive_source_id requires at least one of doi, pmid, pmcid, content_sha256"
    )


def parse_source_identifier(raw: str) -> dict[str, str | None]:
    """Parse DOI, PMID, or PMCID text into a canonical source id."""
    out: dict[str, str | None] = {
        "doi": None,
        "pmid": None,
        "pmcid": None,
        "raw": raw,
        "source_id": None,
    }
    value = raw.strip()
    low = value.lower()
    if low.startswith("doi:"):
        out["doi"] = value[4:].strip()
    elif _DOI_BARE.match(value):
        out["doi"] = value
    elif low.startswith("pmid:"):
        out["pmid"] = value[5:].strip()
    elif low.startswith("pmcid:"):
        rest = value[6:].strip().upper()
        out["pmcid"] = rest if rest.startswith("PMC") else f"PMC{rest}"
    elif _PMCID_BARE.match(value):
        out["pmcid"] = value.upper()
    elif _PMID_BARE.match(value):
        out["pmid"] = value
    if out["doi"] or out["pmid"] or out["pmcid"]:
        out["source_id"] = derive_source_id(
            doi=out["doi"], pmid=out["pmid"], pmcid=out["pmcid"]
        )
    return out

