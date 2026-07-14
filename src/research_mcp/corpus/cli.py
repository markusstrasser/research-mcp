"""``corpus`` command-line interface owned by research-mcp.

Preserved commands: lookup, show, ingest, ingest-batch, stats, and status.
The store root stays explicit so a shell, hook, or agent cannot silently read
or write a different corpus.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import batch, ingest
from .identity import parse_source_identifier
from .parse_health import parse_health_report
from .store import CorpusError, CorpusStore, PaperStoreError

log = logging.getLogger(__name__)


def _human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024:
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}TB"


def _explicit_source_id(raw: str) -> bool:
    return raw.startswith(("doi_", "pmid_", "pmcid_", "sha_"))


def _identifier_candidate(raw: str) -> str:
    if _explicit_source_id(raw):
        return raw
    return parse_source_identifier(raw).get("source_id") or raw


def _find_record(store: CorpusStore, raw: str):
    candidate = _identifier_candidate(raw)
    if store.exists(candidate):
        return candidate, store.get(candidate)

    parsed = parse_source_identifier(raw)
    for field in ("pmid", "doi", "pmcid"):
        if not parsed.get(field):
            continue
        wanted = str(parsed[field]).strip().lower()
        for source_id in store.iter_papers():
            record = store.get(source_id)
            if str(record.metadata.get(field) or "").strip().lower() == wanted:
                return source_id, record
    return candidate, None


def _cmd_status(args: argparse.Namespace) -> int:
    store: CorpusStore = args.corpus_store
    if not store.root.exists():
        print(f"papers=0 size=0  (store does not exist at {store.root})")
        return 0

    source_ids = list(store.iter_papers())
    total_size = 0
    by_repo: dict[str, int] = {}
    no_used_by = 0
    for source_id in source_ids:
        record = store.get(source_id)
        for path in record.path.rglob("*"):
            if not path.is_file():
                continue
            try:
                total_size += path.stat().st_size
            except OSError as exc:
                log.warning("stat failed for %s (size undercounted): %s", path, exc)
        repos = record.metadata.get("used_by_repos") or []
        if not repos:
            no_used_by += 1
        for repo in repos:
            by_repo[repo] = by_repo.get(repo, 0) + 1

    print(f"papers={len(source_ids)}  size={_human_size(total_size)}")
    for repo, count in sorted(by_repo.items()):
        print(f"  by repo: {repo}={count}")
    print(f"  no used_by:  {no_used_by}")
    health = parse_health_report(store)
    print(
        "  parses: "
        f"papers={health['papers_total']} parsed={health['papers_parsed']} "
        f"unparsed={health['papers_unparsed']} unhealthy={health['unhealthy_count']}"
    )
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    source_id, record = _find_record(args.corpus_store, args.identifier)
    if record is None:
        print(
            f"paper not found: {args.identifier} (candidate source_id: {source_id})",
            file=sys.stderr,
        )
        return 1
    metadata = record.metadata
    print(f"paper_id:        {record.paper_id}")
    print(f"doi:             {metadata.get('doi')}")
    print(f"pmid:            {metadata.get('pmid')}")
    print(f"title:           {metadata.get('title')}")
    print(f"pdf_sha256:      {metadata.get('pdf_sha256')}")
    print(f"parsed_sha256:   {metadata.get('parsed_sha256')}")
    print(f"retrieved_at:    {metadata.get('retrieved_at')}")
    print(f"path:            {record.path}")
    print(f"pdf:             {record.pdf_path}")
    print(f"parsed:          {record.parsed_dir_active()}")
    parser = metadata.get("parser") or {}
    if parser:
        print(f"parser_id:       {parser.get('parser_id')}")
        print(f"  marker:        {parser.get('marker_version')}")
        print(f"  llm:           {parser.get('llm_service')}")
        print(f"  pages_total:   {parser.get('pages_total')}")
    if args.depth == "full":
        for label, filename in (
            ("citances_in", "citances_in.jsonl"),
            ("citances_out", "citances_out.jsonl"),
        ):
            path = record.path / filename
            count = sum(1 for _ in path.open()) if path.exists() else 0
            print(f"{label + ':':17}{count}")
        print(f"used_by_repos:   {metadata.get('used_by_repos') or []}")
        revisions = metadata.get("revisions") or []
        if revisions:
            print(f"revisions ({len(revisions)}):")
            for revision in revisions:
                prior = revision.get("prior_pdf_sha256", "")[:16]
                print(f"  - {revision.get('retired_at')}  prior_pdf_sha={prior}")
    return 0


def _lookup_record(store: CorpusStore, args: argparse.Namespace):
    supplied = [bool(args.source_id), bool(args.doi), bool(args.pmid)]
    if sum(supplied) != 1:
        raise PaperStoreError(
            "lookup requires exactly one of source_id, --doi, or --pmid"
        )
    if args.source_id:
        return _find_record(store, args.source_id)
    if args.doi:
        candidate = store.derive_paper_id(doi=args.doi)
        if store.exists(candidate):
            return candidate, store.get(candidate)
        return _find_record(store, f"doi:{args.doi}")
    candidate = store.derive_paper_id(pmid=args.pmid)
    if store.exists(candidate):
        return candidate, store.get(candidate)
    return _find_record(store, f"pmid:{args.pmid}")


def _cmd_lookup(args: argparse.Namespace) -> int:
    try:
        source_id, record = _lookup_record(args.corpus_store, args)
    except PaperStoreError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if record is None:
        payload = {"present": False, "source_id": source_id}
        if args.json:
            print(json.dumps(payload, sort_keys=True))
        else:
            print("present:         false")
            print(f"source_id:       {source_id}")
        return 1

    metadata = record.metadata
    parsed = record.parsed_markdown_path()
    payload = {
        "present": True,
        "source_id": record.paper_id,
        "doi": metadata.get("doi"),
        "pmid": metadata.get("pmid"),
        "title": metadata.get("title"),
        "parsed": parsed is not None,
        "parsed_path": str(parsed) if parsed else None,
        "path": str(record.path),
        "parser_id": (metadata.get("parser") or {}).get("parser_id"),
        "parsed_sha256": metadata.get("parsed_sha256"),
        "retraction_status": metadata.get("retraction_status"),
    }
    if args.json:
        print(json.dumps(payload, sort_keys=True))
        return 0
    print("present:         true")
    for label in (
        "source_id",
        "doi",
        "pmid",
        "title",
        "parsed",
        "parsed_path",
        "path",
        "parser_id",
        "parsed_sha256",
    ):
        value = payload[label]
        if isinstance(value, bool):
            value = str(value).lower()
        print(f"{label + ':':17}{value}")
    print(f"{'retraction:':17}{payload['retraction_status']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="corpus", description="Canonical local paper store CLI"
    )
    parser.add_argument(
        "--corpus-root",
        required=True,
        type=Path,
        help="Explicit corpus store root. Required; no production default exists.",
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    ingest.add_cli(subparsers)
    batch.add_cli(subparsers)

    for name in ("stats", "status"):
        command = subparsers.add_parser(name, help="Store and parse summary")
        command.set_defaults(func=_cmd_status)

    command = subparsers.add_parser(
        "show", help="Show metadata for one source by source_id, DOI, or PMID"
    )
    command.add_argument("identifier")
    command.add_argument("--depth", choices=["meta", "full"], default="meta")
    command.set_defaults(func=_cmd_show)

    command = subparsers.add_parser(
        "lookup", help="Resolve DOI/PMID/source_id and report corpus presence"
    )
    command.add_argument(
        "source_id", nargs="?", help="source_id, DOI, PMID, doi:<id>, or pmid:<id>"
    )
    command.add_argument("--doi", default=None)
    command.add_argument("--pmid", default=None)
    command.add_argument("--json", action="store_true")
    command.set_defaults(func=_cmd_lookup)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.corpus_store = CorpusStore(args.corpus_root)
    try:
        return args.func(args) or 0
    except CorpusError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
