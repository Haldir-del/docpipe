from __future__ import annotations

import html
import json
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# Synthetic English corpus
#
# The goal is not to fake a real dataset, but to have a reproducible corpus
# with enough vocabulary diversity, noise, PDFs, HTML, near-duplicates and
# topic-level relevance labels to benchmark the pipeline end to end.
# ---------------------------------------------------------------------------

DOMAINS: dict[str, dict[str, Any]] = {
    "legal": {
        "orgs": ["Nexus Legal LLP", "Meridian Group", "Aranda & Partners", "Delta Holdings"],
        "topics": [
            ("nda", "confidentiality agreement", ["confidentiality", "disclosure", "privileged information", "penalty", "jurisdiction"]),
            ("merger", "merger agreement", ["merger", "shares", "due diligence", "closing", "indemnity"]),
            ("lease", "lease agreement", ["landlord", "tenant", "rent", "deposit", "renewal"]),
            ("employment", "employment contract", ["working hours", "salary", "notice period", "collective agreement", "exclusivity"]),
            ("dpa", "data processing agreement", ["personal data", "processor", "GDPR", "sub-processor", "transfer"]),
        ],
        "templates": [
            "The parties agree that {org} shall assume the obligations set out in this instrument.",
            "Any breach of these clauses shall trigger a penalty of {amount} USD.",
            "The agreement remains in force for {n} months from the signature date and may be renewed in writing.",
            "Any dispute shall be submitted to the jurisdiction of the courts of {city}.",
            "The receiving party shall return all documentation within {n} days.",
            "Prior written consent is required for any assignment to third parties.",
            "This document supersedes any previous agreement between the parties.",
            "Confidentiality obligations shall survive termination of the agreement.",
        ],
        "opener": "This legal instrument has been reviewed by the legal department of {org}.",
    },
    "medical": {
        "orgs": ["Central Hospital", "St. Raphael Clinic", "North Medical Center", "University Hospital"],
        "topics": [
            ("cardio", "cardiology report", ["chest pain", "electrocardiogram", "hypertension", "troponin", "angina"]),
            ("onco", "oncology report", ["chemotherapy", "biopsy", "tumor", "metastasis", "immunotherapy"]),
            ("pediatrics", "pediatrics report", ["vaccination", "fever", "infant", "growth", "development"]),
            ("radiology", "radiology report", ["MRI", "CT scan", "lesion", "contrast", "findings"]),
            ("diabetes", "endocrinology report", ["blood glucose", "insulin", "glycated hemoglobin", "hypoglycemia", "diet"]),
        ],
        "templates": [
            "The patient reports progressive symptoms over the last {n} days.",
            "Physical examination shows no immediate red flags, although follow-up is recommended.",
            "A full blood panel and an outpatient follow-up in {n} weeks are requested.",
            "Findings are consistent with the initial diagnosis and require confirmation.",
            "Treatment is adjusted and the patient is advised about potential adverse effects.",
            "No contraindications for the proposed procedure were identified.",
            "The {org} clinical team will review the case on {date}.",
            "Relative rest and avoidance of intense exertion are recommended.",
        ],
        "opener": "Confidential clinical report issued by the {org} department.",
    },
    "technical": {
        "orgs": ["CloudForge", "DataRiver", "Nimbus Labs", "Atlas Engineering"],
        "topics": [
            ("auth", "OAuth authentication guide", ["token", "refresh", "scope", "client", "redirect"]),
            ("migration", "database migration", ["schema", "index", "replica", "maintenance window", "rollback"]),
            ("deploy", "continuous deployment", ["container", "canary", "rollback", "pipeline", "observability"]),
            ("cache", "caching strategy", ["TTL", "invalidation", "Redis", "latency", "hit rate"]),
            ("observability", "observability and alerting", ["metrics", "traces", "Prometheus", "SLO", "alerts"]),
        ],
        "templates": [
            "The service exposes an idempotent endpoint that returns {n} records per page.",
            "Validate the token before propagating the request to internal services.",
            "The maintenance window is scheduled for {date} at 02:00 UTC.",
            "The pipeline runs integration tests and a canary deployment for 5% of traffic.",
            "If p95 latency exceeds the threshold, rollback completes in under {n} minutes.",
            "Metrics are exported every 15 seconds and aggregated by service and region.",
            "The {org} platform team documented the procedure in the internal runbook.",
            "The cache must be invalidated by key, never by a full flush.",
        ],
        "opener": "Internal technical documentation maintained by the {org} platform team.",
    },
    "finance": {
        "orgs": ["Iberia Finance", "Aster Group", "Nova Treasury", "Central Accounting"],
        "topics": [
            ("invoice", "commercial invoice", ["VAT", "taxable base", "due date", "bank transfer", "invoice number"]),
            ("payroll", "monthly payroll", ["gross salary", "withholding", "social security", "bonus", "net pay"]),
            ("quarterly", "quarterly report", ["revenue", "margin", "EBITDA", "treasury", "forecast"]),
            ("expense", "expense report", ["per diem", "mileage", "receipt", "reimbursement", "policy"]),
        ],
        "templates": [
            "The total amount is {amount} USD, with the breakdown attached in the appendix.",
            "Payment shall be made by bank transfer within {n} calendar days.",
            "The invoice includes itemized line items and the applicable tax rate.",
            "A deviation of {n}% from the previous period forecast was detected.",
            "The {org} finance department validated the receipts before the accounting close.",
            "Any expense above {amount} USD requires management approval.",
            "Treasury remains stable despite the seasonality of the quarter.",
            "Review the withholding taxes applied in the latest payroll run.",
        ],
        "opener": "Accounting document generated by the finance team at {org}.",
    },
    "hr": {
        "orgs": ["PeopleFirst", "Horizon Group", "Talent 360", "Nova Human Resources"],
        "topics": [
            ("remote", "remote work policy", ["remote work", "equipment", "availability", "office", "VPN"]),
            ("vacation", "vacation policy", ["days", "request", "calendar", "coverage", "approval"]),
            ("conduct", "code of conduct", ["harassment", "confidentiality", "integrity", "whistleblowing channel", "sanctions"]),
            ("onboarding", "onboarding process", ["onboarding", "access", "training", "mentor", "first day"]),
        ],
        "templates": [
            "Employees shall communicate their availability {n} days in advance.",
            "The company will provide the necessary equipment and remote technical support.",
            "Requests are approved by the direct manager according to the team calendar.",
            "The whistleblowing channel guarantees confidentiality and protection against retaliation.",
            "{org} onboarding includes a mandatory training session during the first week.",
            "Transparent communication is expected and incidents should be documented.",
            "Breaches of this policy may result in disciplinary action.",
            "Every new hire is assigned a mentor for the first {n} days.",
        ],
        "opener": "Internal people policy published by {org}.",
    },
    "support": {
        "orgs": ["Atlas Support", "Nova Help Desk", "Delta Customer Care", "Customer Service"],
        "topics": [
            ("login", "access incident", ["password", "lockout", "MFA", "session", "reset"]),
            ("billing", "billing issue", ["duplicate charge", "refund", "invoice", "subscription", "payment gateway"]),
            ("export", "data export", ["CSV", "limit", "download", "format", "API"]),
            ("performance", "performance issue", ["latency", "timeout", "database", "cache", "CPU"]),
        ],
        "templates": [
            "The user reports an intermittent issue that started on {date}.",
            "Service status has been checked and no widespread outage is observed.",
            "The {org} team escalated the case to the second level for analysis.",
            "As a workaround, clear the cache and sign in again.",
            "The ticket remains open pending customer confirmation.",
            "A partial refund was issued and the user was notified by email.",
            "The export exceeds the {n} MB limit and must be split into multiple files.",
            "P95 response time dropped after optimizing the main query.",
        ],
        "opener": "Customer support record managed by {org}.",
    },
    "real_estate": {
        "orgs": ["Sol Realty", "Urban Patrimony", "Casa & Terra", "Central Rentals"],
        "topics": [
            ("apartment", "residential lease", ["rent", "deposit", "homeowners association", "furniture", "term"]),
            ("commercial", "commercial lease", ["premises", "rent", "transfer", "works", "license"]),
            ("purchase", "property purchase", ["deed", "notary", "mortgage", "registry", "earnest money"]),
        ],
        "templates": [
            "The property is located in {city} and has {n} bedrooms.",
            "The tenant agrees to keep the property in good condition.",
            "The deposit equals one month's rent and is returned at the end of the lease.",
            "Improvement works require written authorization from the owner.",
            "Rent is adjusted according to the applicable legal index.",
            "Keys will be handed over before a notary on {date}.",
            "Homeowners association fees are paid by the landlord unless agreed otherwise.",
            "An inventory of furniture and condition report is attached.",
        ],
        "opener": "Real estate document prepared by {org}.",
    },
    "news": {
        "orgs": ["TechWire", "Economic Daily", "Meridian Agency", "Central Newsroom"],
        "topics": [
            ("launch", "product launch", ["beta", "users", "features", "pricing", "availability"]),
            ("funding", "funding round", ["investors", "valuation", "capital", "Series A", "growth"]),
            ("regulation", "new regulation", ["regulation", "compliance", "fine", "deadline", "authority"]),
        ],
        "templates": [
            "The company announced the news during an event held in {city}.",
            "According to the press release, year-over-year growth reached {n}%.",
            "Investors highlighted the strength of the team and product traction.",
            "The regulation takes effect on {date} and applies to all operators.",
            "Non-compliance could lead to fines of up to {amount} USD.",
            "The beta will be available to {n} thousand selected users.",
            "Industry analysts consider the transaction relevant for the market.",
            "{org} declined to comment further.",
        ],
        "opener": "Article published by {org}.",
    },
}

CITIES = ["London", "Berlin", "Madrid", "Paris", "Amsterdam", "Dublin", "Lisbon", "Milan"]
PERSONS = ["Alice Morgan", "Daniel Reed", "Lucia Torres", "James Carter", "Marta Bennett", "Diego Navarro"]
PRODUCTS = ["DocPipe Cloud", "Atlas Index", "Nova Search", "VectorFlow"]

QUERIES: list[dict[str, str]] = [
    {"query": "confidentiality clause and penalty for disclosure", "domain": "legal", "topic": "nda"},
    {"query": "due diligence requirements to close the merger", "domain": "legal", "topic": "merger"},
    {"query": "chest pain with electrocardiogram changes", "domain": "medical", "topic": "cardio"},
    {"query": "chemotherapy treatment and metastasis follow-up", "domain": "medical", "topic": "onco"},
    {"query": "OAuth token refresh and scope permissions", "domain": "technical", "topic": "auth"},
    {"query": "schema migration without a maintenance window", "domain": "technical", "topic": "migration"},
    {"query": "SLO, traces and Prometheus alerts", "domain": "technical", "topic": "observability"},
    {"query": "invoice with VAT, taxable base and due date", "domain": "finance", "topic": "invoice"},
    {"query": "payroll with withholding and social security contributions", "domain": "finance", "topic": "payroll"},
    {"query": "duplicate charge on the payment gateway and refund request", "domain": "support", "topic": "billing"},
    {"query": "data export limit in CSV", "domain": "support", "topic": "export"},
    {"query": "remote work policy, equipment and VPN", "domain": "hr", "topic": "remote"},
    {"query": "vacation request and team coverage", "domain": "hr", "topic": "vacation"},
    {"query": "deposit, lease term and furniture", "domain": "real_estate", "topic": "apartment"},
    {"query": "Series A funding round and valuation", "domain": "news", "topic": "funding"},
]


@dataclass
class GeneratedDoc:
    path: Path
    domain: str
    topic: str
    title: str
    text: str
    duplicate: bool = False


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return normalized or "doc"


def _context(rng: random.Random, org: str) -> dict[str, str]:
    return {
        "org": org,
        "person": rng.choice(PERSONS),
        "amount": f"{rng.randint(5, 500) * 1000:,}",
        "date": f"{rng.randint(2024, 2027)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        "n": str(rng.randint(3, 60)),
        "city": rng.choice(CITIES),
        "product": rng.choice(PRODUCTS),
    }


def _build_document(
    rng: random.Random, domain: str, topic: tuple[str, str, list[str]], index: int
) -> GeneratedDoc:
    config = DOMAINS[domain]
    topic_slug, topic_title, keywords = topic
    org = rng.choice(config["orgs"])
    ctx = _context(rng, org)

    focus = [
        f"This document covers {topic_title} and its operational scope.",
        f"It details obligations and controls related to {keywords[0]} and {keywords[1]}.",
        f"The review of {keywords[2]} is scheduled for {ctx['date']}.",
        f"The team responsible for {keywords[3]} recorded {keywords[4]}.",
        f"Any decision on {keywords[0]} requires validation from the relevant area.",
    ]
    paragraphs = [" ".join(focus), config["opener"].format(**ctx)]
    for _ in range(rng.randint(5, 8)):
        sentences = [
            rng.choice(config["templates"]).format(**ctx)
            for _ in range(rng.randint(3, 6))
        ]
        paragraphs.append(" ".join(sentences))
    paragraphs.append("Key terms: " + ", ".join(keywords) + ".")
    paragraphs.append(
        f"Internal reference: {domain.upper()}-{index:04d}. "
        f"Prepared by {ctx['person']} on {ctx['date']}."
    )

    title = f"{topic_title.title()} - {org}"
    text = title + "\n\n" + "\n\n".join(paragraphs)
    filename = f"{domain}__{topic_slug}__{index:04d}"
    return GeneratedDoc(
        path=Path(filename),
        domain=domain,
        topic=topic_slug,
        title=title,
        text=text,
    )


def _split_pages(text: str, limit: int = 1800) -> list[str]:
    pages: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in text.split("\n\n"):
        if size + len(paragraph) > limit and current:
            pages.append("\n\n".join(current))
            current = []
            size = 0
        current.append(paragraph)
        size += len(paragraph) + 2
    if current:
        pages.append("\n\n".join(current))
    return pages


def _write_pdf(path: Path, title: str, text: str, rng: random.Random) -> None:
    import pymupdf  # type: ignore

    document = pymupdf.open()
    # The synthetic corpus is English/ASCII, so the built-in Helvetica avoids
    # embedding a full font in every PDF (~1 MB per file otherwise).
    fontname = "helv"

    pages = _split_pages(text)
    for page_number, page_text in enumerate(pages, start=1):
        page = document.new_page()
        page.insert_text(
            (50, 45),
            "ACME CORP - CONFIDENTIAL",
            fontsize=8,
            fontname=fontname,
        )
        page.insert_text((50, 75), title, fontsize=14, fontname=fontname)
        page.insert_textbox(
            pymupdf.Rect(50, 95, 545, 760),
            page_text,
            fontsize=10,
            fontname=fontname,
            lineheight=1.35,
        )
        page.insert_text(
            (50, 800),
            "Generated by DocPipe Demo",
            fontsize=8,
            fontname=fontname,
        )
        page.insert_text(
            (500, 800),
            f"{page_number}/{len(pages)}",
            fontsize=8,
            fontname=fontname,
        )
    document.set_metadata({"title": title, "author": "DocPipe Demo"})
    document.save(str(path))
    document.close()


def _write_html(path: Path, title: str, text: str) -> None:
    paragraphs = "".join(
        f"<p>{html.escape(paragraph)}</p>" for paragraph in text.split("\n\n")
    )
    content = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<script>window.tracking = {{enabled: true}};</script>
<style>body {{ font-family: sans-serif; }}</style></head>
<body><nav>Home | Products | Contact</nav>
<h1>{html.escape(title)}</h1>{paragraphs}
<footer>© ACME Corp. All rights reserved.</footer></body></html>"""
    path.write_text(content, encoding="utf-8")


def _perturb(text: str, rng: random.Random, changes: int = 3) -> str:
    words = text.split()
    replacements = ["moreover", "however", "therefore", "in addition", "consequently"]
    for _ in range(changes):
        index = rng.randrange(len(words))
        words[index] = rng.choice(replacements)
    return " ".join(words)


def generate_corpus(
    out_dir: Path | str,
    n_docs: int = 200,
    seed: int = 42,
    formats: Iterable[str] = ("txt", "pdf", "html"),
) -> dict[str, Any]:
    """Generate a reproducible English corpus and return its manifest.

    If the output directory was produced by a previous run (it contains a
    ``manifest.json``), it is replaced so stale files cannot pollute dedup or
    benchmark numbers.
    """
    out_dir = Path(out_dir)
    if (out_dir / "manifest.json").exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    format_list = list(formats)
    domains = list(DOMAINS)
    generated: list[GeneratedDoc] = []

    for index in range(n_docs):
        domain = domains[index % len(domains)]
        topic = DOMAINS[domain]["topics"][(index // len(domains)) % len(DOMAINS[domain]["topics"])]
        generated.append(_build_document(rng, domain, topic, index))

    # Add a few near-duplicates on purpose (~5%) to exercise SimHash dedup.
    duplicates: list[GeneratedDoc] = []
    for original in rng.sample(generated, k=max(1, n_docs // 20)):
        variant = GeneratedDoc(
            path=original.path.with_name(original.path.name + "_dup"),
            domain=original.domain,
            topic=original.topic,
            title=original.title + " (copy)",
            text=_perturb(original.text, rng),
            duplicate=True,
        )
        duplicates.append(variant)

    manifest_docs: list[dict[str, Any]] = []
    for doc in generated + duplicates:
        domain_dir = out_dir / doc.domain
        domain_dir.mkdir(parents=True, exist_ok=True)
        extension = rng.choice(format_list)
        path = domain_dir / f"{doc.path.name}.{extension}"
        if extension == "pdf":
            _write_pdf(path, doc.title, doc.text, rng)
        elif extension == "html":
            _write_html(path, doc.title, doc.text)
        else:
            path.write_text(doc.text, encoding="utf-8")
        manifest_docs.append(
            {
                "path": str(path.relative_to(out_dir)).replace("\\", "/"),
                "domain": doc.domain,
                "topic": doc.topic,
                "title": doc.title,
                "format": extension,
                "duplicate": doc.duplicate,
                "bytes": path.stat().st_size,
            }
        )

    manifest = {
        "seed": seed,
        "generated_documents": len(manifest_docs),
        "unique_documents": n_docs,
        "duplicates": len(duplicates),
        "formats": sorted({doc["format"] for doc in manifest_docs}),
        "domains": domains,
        "total_bytes": sum(doc["bytes"] for doc in manifest_docs),
        "queries": QUERIES,
        "documents": manifest_docs,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def evaluate_retrieval(
    search: Any, queries: list[dict[str, str]], k: int = 5
) -> dict[str, Any]:
    """Evaluate topic-level retrieval. ``search`` is ``Ingestor.search``."""
    per_query: list[dict[str, Any]] = []
    for item in queries:
        hits = search(item["query"], k=k)
        marker = f"__{item['topic']}__"
        relevant = [marker in hit.source.replace("\\", "/") for hit in hits]
        precision_at_k = sum(relevant) / k if k else 0.0
        hit_rate = 1.0 if any(relevant) else 0.0
        precision_at_1 = 1.0 if relevant and relevant[0] else 0.0
        reciprocal_rank = next(
            (1.0 / (index + 1) for index, flag in enumerate(relevant) if flag), 0.0
        )
        per_query.append(
            {
                "query": item["query"],
                "topic": item["topic"],
                "precision_at_k": round(precision_at_k, 3),
                "hit_rate": hit_rate,
                "precision_at_1": precision_at_1,
                "mrr": round(reciprocal_rank, 3),
                "top_source": hits[0].source if hits else None,
                "top_score": round(hits[0].score, 4) if hits else None,
            }
        )
    count = max(1, len(per_query))
    return {
        "k": k,
        "queries": len(per_query),
        "precision_at_k": round(
            sum(q["precision_at_k"] for q in per_query) / count, 3
        ),
        "hit_rate": round(sum(q["hit_rate"] for q in per_query) / count, 3),
        "precision_at_1": round(sum(q["precision_at_1"] for q in per_query) / count, 3),
        "mrr": round(sum(q["mrr"] for q in per_query) / count, 3),
        "per_query": per_query,
    }
