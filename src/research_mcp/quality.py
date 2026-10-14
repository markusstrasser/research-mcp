"""Evidence quality assessment — mechanical checks, not composite grades.

Components:
  - Crossref retraction check with title-marker fallback
  - OpenAlex funding source lookup
  - Deterministic feature extraction with Gemini enrichment when available
  - Hard vetoes: RETRACTED, CANDIDATE_GENE
  - Informational flags: NON_HUMAN_ONLY, CASE_REPORT_ONLY
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import NamedTuple

import httpx

log = logging.getLogger(__name__)

# -- Constants ----------------------------------------------------------------

CANDIDATE_GENES_PROBLEMATIC = {
    "5-HTTLPR", "SLC6A4", "COMT", "Val158Met", "BDNF", "Val66Met",
    "DRD4", "DRD2", "MAOA", "MAOA-uVNTR", "FKBP5", "OXTR",
    "CHRNA5", "APOE",
}

INDUSTRY_KEYWORDS = {
    "pfizer", "novartis", "roche", "gsk", "merck", "abbott", "bayer",
    "sanofi", "amgen", "gilead", "herbalife", "now foods", "thorne",
    "nature's way", "garden of life", "nordic naturals", "metagenics",
    "nutricology", "jarrow", "solgar", "usana", "gnc",
}

GOV_KEYWORDS = {
    "nih", "nsf", "nhmrc", "erc", "wellcome", "mrc", "cihr", "dfg", "anr",
    "national institute", "national science",
}

_UA = "research-mcp/1.0; mailto:markus@strasser.me"
_TIMEOUT = httpx.Timeout(10.0)

_RETRACTED_TITLE_MARKERS = (
    "retracted article",
    "retracted:",
    "withdrawn:",
    "withdrawn article",
)

_ANIMAL_TERMS = (
    " mouse ", " mice ", " murine ", " rat ", " rats ", " rodent ", " rabbit ",
    " rabbits ", " zebrafish ", " drosophila ", " c. elegans ", " canine ", " porcine ",
    " macaque ", " rhesus ", " animal model",
)
_IN_VITRO_TERMS = (
    " in vitro ", " cell line ", " cell culture ", " cultured cells ",
    " organoid ", " fibroblast ", " hepatocyte ", " lymphoblastoid ",
)
_HUMAN_TERMS = (
    " human ", " humans ", " patient ", " patients ", " participant ", " participants ",
    " volunteers ", " clinical trial ", " randomized trial ", " cohort ",
)
_PGX_HINTS = (
    "pharmacogen", "pharmacokinetic", "drug metabolism", "transporter", "enzyme",
    "hla", "cyp", "ugt", "tpmt", "nudt15", "dpyd", "slco", "abcb", "vkorc1", "g6pd",
)
_GWAS_HINTS = (
    "genome-wide", "gwas", "polygenic", "whole-genome", "exome", "transcriptome-wide",
    "prs", "polygenic risk", "mendelian randomization",
)
_ASSOCIATION_HINTS = (
    "association", "associated with", "polymorphism", "variant", "genotype", "allele",
    "susceptibility", "risk factor",
)


# -- Dataclass ----------------------------------------------------------------

class QualityLookupError(Exception):
    """An upstream lookup failed (transport, non-200, unparseable body).

    Distinct from a clean negative: callers must record it as a failed check,
    never as "nothing found".
    """


class RetractionResult(NamedTuple):
    """Outcome of check_retraction.

    retracted: True / False / None (None = could not be determined).
    status: "complete" | "failed: <reason>" | "unavailable: <reason>".
      complete    — sources answered; `retracted` is a real verdict.
      failed      — a lookup errored; a False here would be a lie, so None.
      unavailable — no source covers this DOI (not in Crossref, no PMID).
    """

    retracted: bool | None
    detail: str
    status: str


@dataclass
class PaperQuality:
    paper_id: str
    # Hard vetoes (binary, high-precision)
    # retracted is None when the check did not run or could not be completed;
    # read retraction_check for why. Only False means "checked, not retracted".
    retracted: bool | None = None
    retraction_detail: str = ""
    retraction_check: str = "not_run"  # complete | failed: … | unavailable: … | not_run: …
    is_candidate_gene: bool = False
    organism: str = "unknown"
    is_case_report_only: bool = False
    # Informational context
    funding_source: str = "unknown"
    funding_entities: list[str] = field(default_factory=list)
    # Study characteristics (Flash Lite extracted)
    study_design: str = "unknown"
    sample_size: int | None = None
    is_meta_analysis: bool = False
    blinding: str = "unclear"  # double-blind | single-blind | open-label | none | unclear
    control_type: str = "unclear"  # placebo | active-control | waitlist | no-control | unclear
    is_multicenter: bool | None = None
    has_effect_size_ci: bool | None = None  # reports CIs, not just p-values
    data_availability: str = "not-mentioned"  # deposited | on-request | not-mentioned
    all_hypotheses_confirmed: bool | None = None  # suspicious if True
    # Mechanical metadata checks
    has_nct_number: bool = False  # pre-registered on ClinicalTrials.gov
    nct_number: str = ""
    author_email_institutional: bool | None = None  # False = gmail/yahoo = paper mill signal
    publisher_red_flag: str = ""  # "hindawi-retraction-wave" | "mdpi-special-issue" | ""
    # Citation context (on-demand, not implemented yet)
    citation_stance: dict | None = None
    # Hard veto summary
    vetoed: bool = False
    veto_reasons: list[str] = field(default_factory=list)
    # Missingness tracking
    missing_fields: list[str] = field(default_factory=list)
    # Checks that were attempted but whose lookup failed ("<check>: <reason>").
    # Non-empty = degraded card: the corresponding fields are unknown, not negative.
    check_failures: list[str] = field(default_factory=list)
    # Where study features came from: "heuristic" or "heuristic+gemini".
    feature_source: str = ""
    feature_enrichment_error: str = ""  # why Gemini enrichment did not apply
    # Metadata
    assessed_at: str = ""
    checks_run: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> PaperQuality:
        return cls(**json.loads(raw))


# -- DOI resolution -----------------------------------------------------------

def resolve_doi_metadata(doi: str) -> dict:
    """Resolve a DOI to paper metadata via CrossRef, fallback to Semantic Scholar.

    Returns {doi, title, journal, year, authors, status}. status is
    "resolved", "not_found" (both sources answered 404) or "error" (a lookup
    failed, so absence is unproven); on "error" the `error` key says why.
    """
    result = {"doi": doi, "title": "", "journal": "", "year": None, "authors": [], "status": "error"}
    errors: list[str] = []

    # --- CrossRef ---
    try:
        r = httpx.get(
            f"https://api.crossref.org/works/{doi}",
            headers={"User-Agent": _UA},
            timeout=_TIMEOUT,
        )
        if r.status_code == 200:
            msg = _json_dict(r, "CrossRef", key="message")
            result["title"] = (msg.get("title") or [""])[0]
            result["journal"] = (msg.get("container-title") or [""])[0]
            issued = ((msg.get("issued") or {}).get("date-parts") or [[None]])[0]
            result["year"] = issued[0] if issued else None
            result["authors"] = [
                f"{a.get('given', '')} {a.get('family', '')}".strip()
                for a in (msg.get("author") or [])
            ]
            result["status"] = "resolved"
            return result
        elif r.status_code == 404:
            log.info("CrossRef 404 for %s, trying S2", doi)
        else:
            errors.append(f"CrossRef HTTP {r.status_code}")
    except httpx.HTTPError as e:
        errors.append(f"CrossRef request error: {type(e).__name__}: {e}")
    except QualityLookupError as e:
        errors.append(str(e))

    # --- Semantic Scholar fallback ---
    try:
        r = httpx.get(
            f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}",
            params={"fields": "title,year,authors,venue"},
            headers={"User-Agent": _UA},
            timeout=_TIMEOUT,
        )
        if r.status_code == 200:
            data = _json_dict(r, "S2")
            result["title"] = data.get("title", "")
            result["journal"] = data.get("venue", "")
            result["year"] = data.get("year")
            result["authors"] = [a.get("name", "") for a in (data.get("authors") or [])]
            result["status"] = "resolved"
            return result
        elif r.status_code != 404:
            errors.append(f"S2 HTTP {r.status_code}")
    except httpx.HTTPError as e:
        errors.append(f"S2 request error: {type(e).__name__}: {e}")
    except QualityLookupError as e:
        errors.append(str(e))

    if errors:
        log.warning("DOI resolution failed for %s: %s", doi, "; ".join(errors))
        result["status"] = "error"
        result["error"] = "; ".join(errors)
    else:
        result["status"] = "not_found"
    return result


def _json_dict(r: httpx.Response, source: str, key: str | None = None) -> dict:
    """Parse a JSON object body (optionally its `key` member) or raise QualityLookupError."""
    try:
        payload = r.json()
    except ValueError as e:
        raise QualityLookupError(f"{source} returned invalid JSON: {e}") from e
    if key is not None:
        payload = payload.get(key) if isinstance(payload, dict) else None
    if not isinstance(payload, dict):
        what = f"'{key}' object" if key else "JSON object"
        raise QualityLookupError(f"{source} response has no {what}")
    return payload


# -- Mechanical checks --------------------------------------------------------

def _crossref_retraction_marker(data: dict) -> str | None:
    """Return a retraction detail if the Crossref record carries a marker."""
    # Check update-to with type "retraction"
    for update in data.get("update-to") or []:
        if update.get("type") == "retraction":
            return f"Retraction via update-to: {update.get('label', 'retracted')}"

    # Check updated-by with type "retraction" or source "retraction-watch"
    for update in data.get("updated-by") or []:
        if update.get("type") == "retraction" or update.get("source") == "retraction-watch":
            return f"Retraction via updated-by: {update.get('label', 'retracted')} (DOI: {update.get('DOI', '?')})"

    # Check relation.is-retracted-by
    retracted_by = (data.get("relation") or {}).get("is-retracted-by") or []
    if retracted_by:
        ids = [rb.get("id", "?") for rb in retracted_by]
        return f"Retracted by: {', '.join(ids)}"

    titles = data.get("title") or []
    if isinstance(titles, str):
        titles = [titles]
    title_text = " ".join(t for t in titles if isinstance(t, str)).lower()
    if data.get("subtype") != "retraction":
        if any(marker in title_text for marker in _RETRACTED_TITLE_MARKERS):
            return "Title marked as retracted"
    return None


def _openalex_pmid(doi: str) -> str | None:
    """Resolve a DOI to a PMID via OpenAlex. None = OpenAlex has no PMID.

    Raises QualityLookupError when the lookup itself failed.
    """
    try:
        oa = httpx.get(
            f"https://api.openalex.org/works/doi:{doi}",
            headers={"User-Agent": _UA},
            timeout=_TIMEOUT,
        )
    except httpx.HTTPError as e:
        raise QualityLookupError(f"OpenAlex PMID lookup error: {type(e).__name__}: {e}") from e
    if oa.status_code == 404:
        return None
    if oa.status_code != 200:
        raise QualityLookupError(f"OpenAlex PMID lookup HTTP {oa.status_code}")
    ids = _json_dict(oa, "OpenAlex").get("ids") or {}
    pmid_url = ids.get("pmid") if isinstance(ids, dict) else None
    if not pmid_url:
        return None
    return str(pmid_url).rstrip("/").split("/")[-1] or None


def check_retraction(doi: str, pmid: str | None = None) -> RetractionResult:
    """Check Crossref + PubMed for retraction status.

    Tries Crossref first (structured retraction metadata, incl. Retraction
    Watch). Falls back to PubMed (PMID given, or resolved via OpenAlex).

    A positive from any source is definitive. `retracted=False` is returned
    only when every lookup in the chain answered; if any lookup failed, the
    result is `retracted=None` with status "failed: <reason>" — a failed
    lookup is never reported as "not retracted".
    """
    failures: list[str] = []
    crossref_clean = False
    crossref_404 = False

    # --- Crossref ---
    try:
        r = httpx.get(
            f"https://api.crossref.org/works/{doi}",
            headers={"User-Agent": _UA},
            timeout=_TIMEOUT,
        )
    except httpx.HTTPError as e:
        failures.append(f"Crossref request error: {type(e).__name__}: {e}")
        r = None

    if r is not None:
        if r.status_code == 200:
            try:
                data = _json_dict(r, "Crossref", key="message")
            except QualityLookupError as e:
                failures.append(str(e))
            else:
                hit = _crossref_retraction_marker(data)
                if hit:
                    return RetractionResult(True, hit, "complete")
                crossref_clean = True
        elif r.status_code == 404:
            crossref_404 = True
        else:
            failures.append(f"Crossref HTTP {r.status_code}")

    # --- PMID resolution (skipped when Crossref has never heard of the DOI) ---
    resolved_pmid = pmid
    if not resolved_pmid and not crossref_404:
        try:
            resolved_pmid = _openalex_pmid(doi)
        except QualityLookupError as e:
            failures.append(str(e))

    # --- PubMed ---
    pubmed_clean = False
    if resolved_pmid:
        pm_retracted, pm_detail = _check_pubmed_retraction(resolved_pmid)
        if pm_retracted is True:
            return RetractionResult(True, pm_detail, "complete")
        if pm_retracted is None:
            failures.append(pm_detail)
        else:
            pubmed_clean = True

    if failures:
        clean = [name for name, ok in (("Crossref", crossref_clean), ("PubMed", pubmed_clean)) if ok]
        reason = "; ".join(failures)
        if clean:
            reason += f" ({' and '.join(clean)} showed no retraction)"
        log.warning("Retraction check incomplete for %s: %s", doi, reason)
        return RetractionResult(None, f"Retraction status unknown: {reason}", f"failed: {reason}")

    if crossref_404 and not resolved_pmid:
        reason = "DOI not in Crossref, no PMID for PubMed fallback"
        return RetractionResult(None, reason, f"unavailable: {reason}")

    if crossref_404:
        return RetractionResult(False, f"DOI not in Crossref; PubMed shows no retraction (PMID:{resolved_pmid})", "complete")
    return RetractionResult(False, "", "complete")


def _check_pubmed_retraction(pmid: str) -> tuple[bool | None, str]:
    """Check PubMed for retraction markers via E-utilities.

    Returns (True, detail) on a marker, (False, "") when the record was read and
    has none, and (None, reason) when the lookup failed.
    """
    try:
        r = httpx.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "pubmed", "id": pmid, "rettype": "xml", "retmode": "xml"},
            headers={"User-Agent": _UA},
            timeout=_TIMEOUT,
        )
    except httpx.HTTPError as e:
        return None, f"PubMed request error for PMID {pmid}: {type(e).__name__}: {e}"

    if r.status_code != 200:
        return None, f"PubMed HTTP {r.status_code} for PMID {pmid}"

    xml = r.text
    # PubMed marks retractions in PublicationType
    if "Retracted Publication" in xml:
        return True, f"PubMed: Retracted Publication (PMID:{pmid})"
    if "RetractionIn" in xml:
        return True, f"PubMed: RetractionIn notice (PMID:{pmid})"
    # Also check CommentsCorrectionsList for retraction notices
    if "RetractionOf" in xml:
        return True, f"PubMed: This is a retraction notice (PMID:{pmid})"

    # efetch answers 200 with an empty set / <ERROR> for unknown PMIDs: no
    # article record read means no evidence either way.
    if "<PubmedArticle" not in xml and "<PubmedBookArticle" not in xml:
        return None, f"PubMed returned no article record for PMID {pmid}"

    return False, ""


def check_funding(doi: str) -> tuple[str, list[str]]:
    """Check OpenAlex for funding sources. Returns (classification, funder_names).

    ("unknown", []) means OpenAlex answered with no funder metadata (or does
    not know the DOI). Raises QualityLookupError when the lookup failed.
    """
    try:
        r = httpx.get(
            f"https://api.openalex.org/works/doi:{doi}",
            headers={"User-Agent": _UA},
            timeout=_TIMEOUT,
        )
    except httpx.HTTPError as e:
        raise QualityLookupError(f"OpenAlex request error: {type(e).__name__}: {e}") from e

    if r.status_code == 404:
        return "unknown", []
    if r.status_code != 200:
        raise QualityLookupError(f"OpenAlex HTTP {r.status_code}")

    data = _json_dict(r, "OpenAlex")

    # OpenAlex has both top-level "funders" and nested "grants[].funder"
    funder_names = []

    # Top-level funders (most common)
    for f in data.get("funders") or []:
        name = f.get("display_name", "")
        if name:
            funder_names.append(name)

    # Nested grants (fallback)
    if not funder_names:
        for g in data.get("grants") or []:
            name = g.get("funder_display_name") or ""
            if not name:
                funder_obj = g.get("funder", {})
                name = funder_obj.get("display_name", "") if isinstance(funder_obj, dict) else ""
            if name:
                funder_names.append(name)

    if not funder_names:
        return "unknown", []

    has_industry = any(
        kw in name.lower() for name in funder_names for kw in INDUSTRY_KEYWORDS
    )
    has_gov = any(
        kw in name.lower() for name in funder_names for kw in GOV_KEYWORDS
    )

    if has_industry and has_gov:
        return "mixed", funder_names
    if has_industry:
        return "industry", funder_names
    if has_gov:
        return "government", funder_names
    return "independent", funder_names


# -- Mechanical metadata checks -----------------------------------------------

_NCT_RE = re.compile(r'NCT\d{8,11}')
_FREE_EMAIL_DOMAINS = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "qq.com",
                       "163.com", "126.com", "mail.ru", "yandex.ru", "protonmail.com"}

# Publishers with documented quality issues
_PUBLISHER_FLAGS = {
    "hindawi": "hindawi-retraction-wave",  # Wiley retracted ~11K Hindawi papers 2023-24
    "mdpi": "mdpi-quality-concerns",  # Guest-edited special issues, some journals delisted
}


def check_preregistration(text: str) -> tuple[bool, str]:
    """Check for ClinicalTrials.gov NCT number in text."""
    m = _NCT_RE.search(text)
    if m:
        return True, m.group(0)
    return False, ""


def check_author_email(authors_json: str) -> bool | None:
    """Check if corresponding author uses institutional email.

    Free email (gmail/yahoo) on a research paper = paper mill signal.
    Returns True=institutional, False=free-email, None=can't determine.
    """
    if not authors_json:
        return None
    try:
        authors = json.loads(authors_json) if isinstance(authors_json, str) else authors_json
    except (json.JSONDecodeError, TypeError):
        return None

    # Look for email in author affiliations or metadata
    for author in authors if isinstance(authors, list) else []:
        if not isinstance(author, dict):
            continue
        # S2 doesn't always have emails, but affiliations can hint
        for key in ("email", "affiliations"):
            val = str(author.get(key, ""))
            for domain in _FREE_EMAIL_DOMAINS:
                if domain in val.lower():
                    return False
    return None  # Can't determine (no email in metadata)


def check_publisher_flags(venue: str) -> str:
    """Check if publisher has known quality issues."""
    if not venue:
        return ""
    venue_lower = venue.lower()
    for publisher, flag in _PUBLISHER_FLAGS.items():
        if publisher in venue_lower:
            return flag
    return ""


def _normalize_text(text: str) -> str:
    return f" {re.sub(r'\\s+', ' ', text or '').lower()} "


def _find_sample_size(text: str) -> int | None:
    patterns = (
        r"\bn\s*=\s*(\d{1,6})\b",
        r"\b(\d{1,6})\s+(?:patients|participants|subjects|volunteers|individuals|mice|rats|animals)\b",
    )
    for pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                return None
    return None


def _infer_organism(text: str) -> str:
    norm = _normalize_text(text)
    has_human = any(term in norm for term in _HUMAN_TERMS)
    has_animal = any(term in norm for term in _ANIMAL_TERMS)
    has_in_vitro = any(term in norm for term in _IN_VITRO_TERMS)
    if has_human and (has_animal or has_in_vitro):
        return "mixed"
    if has_human:
        return "human"
    if has_animal:
        return "animal"
    if has_in_vitro:
        return "in_vitro"
    return "unknown"


def _infer_study_design(text: str) -> str:
    norm = _normalize_text(text)
    if "meta-analysis" in norm or "systematic review" in norm:
        return "meta-analysis"
    if "case report" in norm or "case study" in norm:
        return "case-report"
    if "randomized" in norm or "randomised" in norm or "double-blind" in norm or "open-label" in norm:
        return "RCT"
    if "case-control" in norm:
        return "case-control"
    if "cohort" in norm:
        return "cohort"
    if "observational" in norm:
        return "observational"
    organism = _infer_organism(text)
    if organism == "in_vitro":
        return "in-vitro"
    if organism == "animal":
        return "animal-study"
    if "review" in norm:
        return "review"
    return "other"


def _infer_blinding(text: str) -> str:
    norm = _normalize_text(text)
    if "double-blind" in norm or "double blind" in norm:
        return "double-blind"
    if "single-blind" in norm or "single blind" in norm:
        return "single-blind"
    if "open-label" in norm or "open label" in norm:
        return "open-label"
    if "unblinded" in norm or "no blinding" in norm:
        return "none"
    return "unclear"


def _infer_control_type(text: str) -> str:
    norm = _normalize_text(text)
    if "placebo" in norm:
        return "placebo"
    if "waitlist" in norm or "wait-list" in norm:
        return "waitlist"
    if "active control" in norm or "active comparator" in norm or "standard of care" in norm:
        return "active-control"
    if "single-arm" in norm or "single arm" in norm or "uncontrolled" in norm or "no control" in norm:
        return "no-control"
    return "unclear"


def _infer_data_availability(text: str) -> str:
    norm = _normalize_text(text)
    if "available upon request" in norm or "data available on request" in norm:
        return "on-request"
    if "deposited in" in norm or "available at geo" in norm or "available in dbgap" in norm or "figshare" in norm or "zenodo" in norm:
        return "deposited"
    if "supplementary data" in norm or "supplementary material" in norm:
        return "supplementary-only"
    return "not-mentioned"


def _infer_candidate_gene(text: str) -> bool:
    norm = _normalize_text(text)
    if any(hint in norm for hint in _GWAS_HINTS):
        return False
    if any(hint in norm for hint in _PGX_HINTS):
        return False
    has_problematic_gene = any(gene.lower() in norm for gene in CANDIDATE_GENES_PROBLEMATIC)
    has_association_language = any(hint in norm for hint in _ASSOCIATION_HINTS)
    return has_problematic_gene and has_association_language


def _heuristic_quality_features(text: str) -> dict:
    organism = _infer_organism(text)
    study_design = _infer_study_design(text)
    return {
        "study_design": study_design,
        "sample_size": _find_sample_size(text),
        "is_candidate_gene_study": _infer_candidate_gene(text),
        "organism": organism,
        "is_meta_analysis": study_design == "meta-analysis",
        "blinding": _infer_blinding(text),
        "control_type": _infer_control_type(text),
        "is_multicenter": True if re.search(r"\b(?:multicenter|multi-center|across \d+ centers)\b", text, re.IGNORECASE) else None,
        "has_effect_size_ci": True if re.search(r"\b(?:95% ci|confidence interval|confidence intervals)\b", text, re.IGNORECASE) else None,
        "data_availability": _infer_data_availability(text),
        "all_hypotheses_confirmed": True if re.search(r"\ball hypotheses (?:were )?(?:supported|confirmed)\b", text, re.IGNORECASE) else None,
    }


def _merge_feature_dicts(base: dict, enriched: dict) -> dict:
    merged = dict(base)
    for key, value in enriched.items():
        if value in ("", "unknown", "unclear", "other", "not-mentioned", None):
            continue
        merged[key] = value
    return merged


def extract_quality_features(text: str) -> dict:
    """Extract study design, sample size, organism, and risk flags.

    Deterministic heuristics run first so the card still exists without model
    access. Gemini enrichment is optional and only overwrites fields when it
    returns something more specific than the heuristic baseline.

    The returned dict carries `feature_source` ("heuristic" or
    "heuristic+gemini") and, when enrichment was attempted but did not apply,
    `feature_enrichment_error` — so a heuristic-only card is never mistaken
    for a model-enriched one.
    """
    heuristics = _heuristic_quality_features(text)
    heuristics["feature_source"] = "heuristic"

    # Skip model enrichment entirely if there is too little text.
    if not text.strip():
        return heuristics

    def _degraded(reason: str) -> dict:
        log.warning("Flash Lite enrichment did not apply: %s", reason)
        return {**heuristics, "feature_enrichment_error": reason}

    try:
        from google import genai
        from google.genai import types
    except ImportError as e:
        return _degraded(f"google-genai unavailable: {e}")

    # Use more context than the previous implementation, but still cap cost.
    truncated = text[:8000] if len(text) > 8000 else text

    prompt = (
        "Extract these fields from the paper text. Return JSON only, no markdown.\n"
        "{\n"
        '  "study_design": one of "RCT", "observational", "case-control", "cohort", '
        '"meta-analysis", "case-report", "review", "in-vitro", "animal-study", "other",\n'
        '  "sample_size": integer or null (number of human/animal participants/subjects, '
        "NOT number of studies in a meta-analysis),\n"
        '  "is_candidate_gene_study": boolean (true if pre-GWAS-era single gene '
        "association study that does NOT use genome-wide methods),\n"
        '  "organism": one of "human", "animal", "in_vitro", "mixed",\n'
        '  "is_meta_analysis": boolean (true if meta-analysis or systematic review),\n'
        '  "blinding": one of "double-blind", "single-blind", "open-label", "none", "unclear",\n'
        '  "control_type": one of "placebo", "active-control", "waitlist", "no-control", "unclear",\n'
        '  "is_multicenter": boolean or null (true if multiple sites/centers),\n'
        '  "has_effect_size_ci": boolean (true if effect sizes WITH confidence intervals are reported, not just p-values),\n'
        '  "data_availability": one of "deposited", "on-request", "not-mentioned", "supplementary-only",\n'
        '  "all_hypotheses_confirmed": boolean (true if every tested hypothesis is reported as significant/confirmed — suspicious if true)\n'
        "}\n\n"
        f"Paper text:\n{truncated}"
    )

    try:
        from . import gemini

        client = gemini.client()
        response = client.models.generate_content(
            # gemini-3.1-flash-lite-preview shut down 2026-05-25 (Google deprecations
            # page); 3.5-flash-lite is its successor. Thought tokens count against
            # max_output_tokens on Gemini 3.x, so leave room past the JSON reply.
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=1024,
                response_mime_type="application/json",
            ),
        )
        raw = response.text
    except Exception as e:
        return _degraded(f"Gemini call failed: {type(e).__name__}: {e}")

    if not raw or not raw.strip():
        return _degraded("Gemini returned empty output")
    try:
        enriched = json.loads(raw)
    except json.JSONDecodeError:
        return _degraded(f"Gemini returned non-JSON: {raw[:200]}")
    if not isinstance(enriched, dict):
        return _degraded(f"Gemini returned {type(enriched).__name__}, expected object")
    merged = _merge_feature_dicts(heuristics, enriched)
    merged["feature_source"] = "heuristic+gemini"
    return merged


# -- Main assessment ----------------------------------------------------------

def is_degraded(card: dict) -> bool:
    """True when a stored quality card cannot be trusted as a complete verdict.

    Degraded = a lookup failed (check_failures non-empty), or the card predates
    the retraction_check field, when failed lookups were stored as
    retracted=False and are indistinguishable from real negatives.
    """
    return bool(card.get("check_failures")) or "retraction_check" not in card


def _paper_pmid(paper: dict) -> str | None:
    ext = paper.get("external_ids") or {}
    pmid = ext.get("PubMed") if isinstance(ext, dict) else None
    return str(pmid) if pmid else None


def assess_paper(paper_id: str, db) -> PaperQuality:
    """Run all quality checks on a paper. Caches result in db.

    A cached card is reused only if it is not degraded; otherwise the checks
    re-run so a transient lookup failure does not stick.
    """
    # Check cache first
    cached = db.get_paper_quality(paper_id)
    if cached and not is_degraded(cached):
        return PaperQuality(**cached)

    paper = db.get_paper(paper_id)
    if paper is None:
        q = PaperQuality(paper_id=paper_id, missing_fields=["paper_not_found"])
        return q

    doi = paper.get("doi")
    abstract = paper.get("abstract", "") or ""
    full_text = paper.get("full_text", "") or ""
    text = full_text or abstract
    combined_text = "\n\n".join(part for part in (paper.get("title", ""), abstract, full_text[:20000]) if part)

    q = PaperQuality(
        paper_id=paper_id,
        assessed_at=datetime.now(timezone.utc).isoformat(),
    )

    # -- Retraction check --
    if doi:
        rr = check_retraction(doi, pmid=_paper_pmid(paper))
        q.retracted = rr.retracted
        q.retraction_detail = rr.detail
        q.retraction_check = rr.status
        if rr.status == "complete":
            q.checks_run.append("retraction")
        elif rr.status.startswith("failed: "):
            q.check_failures.append(f"retraction: {rr.status.removeprefix('failed: ')}")
        else:
            q.missing_fields.append(f"retraction_undetermined:{rr.status.removeprefix('unavailable: ')}")
    else:
        q.retraction_check = "not_run: no DOI"
        q.missing_fields.append("doi_missing:retraction_check_skipped")

    # -- Funding check --
    if doi:
        try:
            classification, entities = check_funding(doi)
        except QualityLookupError as e:
            q.check_failures.append(f"funding: {e}")
        else:
            q.funding_source = classification
            q.funding_entities = entities
            q.checks_run.append("funding")
    else:
        q.missing_fields.append("doi_missing:funding_check_skipped")

    # -- Flash Lite extraction --
    if combined_text:
        features = extract_quality_features(combined_text)
        q.study_design = features.get("study_design", "unknown")
        q.sample_size = features.get("sample_size")
        q.is_candidate_gene = bool(features.get("is_candidate_gene_study", False))
        q.organism = features.get("organism", "unknown")
        q.is_meta_analysis = bool(features.get("is_meta_analysis", False))
        q.is_case_report_only = q.study_design == "case-report"
        # New fields (blinding, control, methodology quality)
        q.blinding = features.get("blinding", "unclear")
        q.control_type = features.get("control_type", "unclear")
        q.is_multicenter = features.get("is_multicenter")
        q.has_effect_size_ci = features.get("has_effect_size_ci")
        q.data_availability = features.get("data_availability", "not-mentioned")
        q.all_hypotheses_confirmed = features.get("all_hypotheses_confirmed")
        q.feature_source = features.get("feature_source", "heuristic")
        q.feature_enrichment_error = features.get("feature_enrichment_error", "")
        q.checks_run.append("feature_extraction")
    else:
        q.missing_fields.append("no_text:feature_extraction_skipped")

    # -- Pre-registration check (NCT number) --
    search_text = full_text or abstract
    if search_text:
        has_nct, nct_id = check_preregistration(search_text)
        q.has_nct_number = has_nct
        q.nct_number = nct_id
        q.checks_run.append("preregistration")

    # -- Author email domain --
    authors_raw = paper.get("authors", "")
    q.author_email_institutional = check_author_email(authors_raw)
    if q.author_email_institutional is not None:
        q.checks_run.append("author_email")

    # -- Publisher red flags --
    venue = paper.get("venue", "") or ""
    q.publisher_red_flag = check_publisher_flags(venue)
    q.checks_run.append("publisher_flags")

    # -- Compute hard vetoes --
    # These are high-precision gates. Each veto must have low false-positive rate.
    if q.retracted:
        q.veto_reasons.append("RETRACTED")

    # CANDIDATE_GENE: only for association studies claiming disease risk from a single gene
    # WITHOUT mechanistic evidence. PGx studies (CYP2D6, CYP3A4, etc.), HLA typing,
    # and known-mechanism studies (MTHFR enzymatic, OCT1 transport) are NOT candidate gene fallacies.
    _PGX_GENES = {"cyp", "ugt", "slco", "abcb", "nat", "dpyd", "tpmt", "oct1", "slc22a1",
                  "hla", "g6pd", "vkorc1", "ifnl", "nudt15"}
    if q.is_candidate_gene:
        title_lower = f"{paper.get('title', '')} {abstract}".lower()
        # Don't veto if it's a pharmacogenomics/transporter/HLA/enzyme study
        is_pgx = any(gene in title_lower for gene in _PGX_GENES)
        is_mechanism = any(w in title_lower for w in ("pharmacokinetic", "pharmacogenomic",
                           "enzyme", "transporter", "metabolism", "catalytic", "kinetic"))
        if not is_pgx and not is_mechanism:
            q.veto_reasons.append("CANDIDATE_GENE")

    # NON_HUMAN_ONLY: NOT a hard veto. Animal/in-vitro data transfers well for
    # conserved pathways (energy metabolism, DNA repair, basic enzymatics) but poorly
    # for pharmacokinetics, behavioral endpoints, immune responses, and dose extrapolation.
    # This is case-by-case reasoning that the citing agent handles — the pipeline's job
    # is to surface the organism, not to auto-veto.
    # We only flag (not veto) biological animal/in-vitro studies.
    # Computational papers classified as in_vitro are ignored entirely.
    if q.organism in ("animal", "in_vitro"):
        biological_designs = {"RCT", "observational", "case-control", "cohort",
                              "case-report", "animal-study", "in-vitro"}
        if q.study_design in biological_designs:
            q.veto_reasons.append("NON_HUMAN_ONLY")  # informational flag, not hard veto

    if q.is_case_report_only:
        q.veto_reasons.append("CASE_REPORT_ONLY")  # informational flag

    # Only RETRACTED and CANDIDATE_GENE are hard vetoes.
    # NON_HUMAN_ONLY and CASE_REPORT_ONLY are informational — the agent decides.
    q.vetoed = any(r in ("RETRACTED", "CANDIDATE_GENE") for r in q.veto_reasons)

    # Cache result
    db.update_paper_quality(paper_id, q.to_json())

    return q


def assess_paper_by_doi(doi: str, db) -> PaperQuality | None:
    """Find paper by DOI in db and assess. Returns None if DOI not found."""
    row = db.conn.execute(
        "SELECT paper_id FROM papers WHERE doi = ?", (doi,)
    ).fetchone()
    if not row:
        return None
    return assess_paper(row["paper_id"], db)
