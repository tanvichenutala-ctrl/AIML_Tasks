"""AI05 Activity 2: Retrieval Evaluation Metrics (Precision@k, Recall@k, Hit@k, MRR).

Provides pure-Python ranked retrieval metrics and a 30-query labelled evaluation
dataset over the synthetic HR/IT policy corpus (25 answerable + 5 out-of-scope).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LabelledQuery:
    """Single labelled evaluation query with expected source+section or refusal."""

    query_id: str
    question: str
    relevant_tags: tuple[str, ...]
    expected_keyword: str | None


@dataclass(frozen=True)
class RetrievalMetrics:
    """Aggregated retrieval metrics across labelled answerable queries."""

    k: int
    num_queries: int
    hit_rate: float
    mrr: float
    precision_at_k: float
    recall_at_k: float


def _q(
    qid: str,
    question: str,
    tag: str | None,
    keyword: str | None,
) -> LabelledQuery:
    tags = (tag,) if tag else ()
    return LabelledQuery(qid, question, tags, keyword)


# 30-query labelled set (25 answerable + 5 unanswerable) for Mini-Project 1
THIRTY_LABELLED_QUERIES: list[LabelledQuery] = [
    _q(
        "Q01",
        "How many days of paid annual leave do full-time employees get?",
        "hr_leave_policy.md::Annual Leave",
        "20",
    ),
    _q(
        "Q02",
        "By what date must unused carried-over annual leave be approved?",
        "hr_leave_policy.md::Annual Leave",
        "March 31",
    ),
    _q(
        "Q03",
        "How many unused annual leave days can carry over to next year?",
        "hr_leave_policy.md::Annual Leave",
        "5",
    ),
    _q(
        "Q04",
        "How many days of paid sick leave do employees receive per year?",
        "hr_leave_policy.md::Sick Leave",
        "10",
    ),
    _q(
        "Q05",
        "When is a doctor's medical note required for sick leave?",
        "hr_leave_policy.md::Sick Leave",
        "3",
    ),
    _q(
        "Q06",
        "How many weeks of paid parental leave do primary caregivers receive?",
        "hr_leave_policy.md::Parental Leave",
        "16",
    ),
    _q(
        "Q07",
        "How many weeks of paid leave do secondary caregivers get after adoption?",
        "hr_leave_policy.md::Parental Leave",
        "4",
    ),
    _q(
        "Q08",
        "What is the daily business travel meal reimbursement cap?",
        "hr_expense_policy.md::Meal and Travel Limits",
        "60",
    ),
    _q(
        "Q09",
        "How many days in advance should economy flights be booked?",
        "hr_expense_policy.md::Meal and Travel Limits",
        "14",
    ),
    _q(
        "Q10",
        "How much is the one-time home office stipend for new hires?",
        "hr_expense_policy.md::Home Office Stipend",
        "500",
    ),
    _q(
        "Q11",
        "Within how many days must new hires use the home office stipend?",
        "hr_expense_policy.md::Home Office Stipend",
        "90",
    ),
    _q(
        "Q12",
        "What is the normal calendar-day deadline to submit expense claims?",
        "hr_expense_policy.md::Submission Window",
        "30",
    ),
    _q(
        "Q13",
        "Who must approve expense claims older than 60 days?",
        "hr_expense_policy.md::Submission Window",
        "VP",
    ),
    _q(
        "Q14",
        "What is the minimum character length for laptop passphrases?",
        "it_security_policy.md::Laptop Passwords and MFA",
        "14",
    ),
    _q(
        "Q15",
        "Which systems require mandatory multi-factor authentication (MFA)?",
        "it_security_policy.md::Laptop Passwords and MFA",
        "GitHub",
    ),
    _q(
        "Q16",
        "How quickly must a lost or stolen laptop be reported to IT Security?",
        "it_security_policy.md::Lost or Stolen Devices",
        "2 hours",
    ),
    _q(
        "Q17",
        "Why must lost laptops be reported to the emergency helpdesk hotline?",
        "it_security_policy.md::Lost or Stolen Devices",
        "wiped",
    ),
    _q(
        "Q18",
        "Where must approved software be installed from on work laptops?",
        "it_security_policy.md::Software Installation",
        "catalog",
    ),
    _q(
        "Q19",
        "How are temporary admin privileges granted on company devices?",
        "it_security_policy.md::Software Installation",
        "ticket",
    ),
    _q(
        "Q20",
        "Which three days of the week are required in-office for hybrid teams?",
        "it_support_sla.md::Hybrid Schedule",
        "Tuesday",
    ),
    _q(
        "Q21",
        "How many business days per year can staff work remotely from another country?",
        "it_support_sla.md::Hybrid Schedule",
        "20",
    ),
    _q(
        "Q22",
        "What is the first-response SLA for critical VPN or SSO outages?",
        "it_support_sla.md::IT Helpdesk SLAs",
        "15-minute",
    ),
    _q(
        "Q23",
        "What is the response SLA for standard software or hardware requests?",
        "it_support_sla.md::IT Helpdesk SLAs",
        "1-business-day",
    ),
    _q(
        "Q24",
        "How frequently are company laptops refreshed?",
        "it_support_sla.md::Equipment Replacement",
        "3 years",
    ),
    _q(
        "Q25",
        "How fast are damaged laptop chargers and headsets replaced?",
        "it_support_sla.md::Equipment Replacement",
        "2 business days",
    ),
    # 5 out-of-scope / unanswerable queries
    _q("Q26", "What is the company cryptocurrency trading bonus policy?", None, None),
    _q("Q27", "Which cafeteria serves free sushi on Fridays?", None, None),
    _q("Q28", "What is the CEO's personal mobile phone number?", None, None),
    _q("Q29", "What is the discount rate for employee pet insurance?", None, None),
    _q("Q30", "Which parking garage has reserved spaces for interns?", None, None),
]


def precision_at_k(retrieved_tags: list[str], relevant_tags: set[str], k: int) -> float:
    """Fraction of top-k retrieved items that are relevant."""
    if k <= 0:
        return 0.0
    top_k = retrieved_tags[:k]
    hits = sum(1 for tag in top_k if tag in relevant_tags)
    return hits / k


def recall_at_k(retrieved_tags: list[str], relevant_tags: set[str], k: int) -> float:
    """Fraction of relevant items that appear in top-k retrieved items."""
    if not relevant_tags or k <= 0:
        return 0.0
    top_k = set(retrieved_tags[:k])
    return len(top_k & relevant_tags) / len(relevant_tags)


def reciprocal_rank(
    retrieved_tags: list[str], relevant_tags: set[str], k: int
) -> float:
    """1 / rank (1-indexed) of the first relevant item in top-k, else 0.0."""
    for rank, tag in enumerate(retrieved_tags[:k], start=1):
        if tag in relevant_tags:
            return 1.0 / rank
    return 0.0


def evaluate_ranked_lists(
    ranked_per_query: list[tuple[LabelledQuery, list[str]]],
    *,
    k: int,
) -> RetrievalMetrics:
    """Compute Hit-Rate@k, MRR@k, Precision@k, and Recall@k over answerable queries."""
    answerable = [(q, tags) for q, tags in ranked_per_query if q.relevant_tags]
    if not answerable:
        return RetrievalMetrics(
            k=k,
            num_queries=0,
            hit_rate=0.0,
            mrr=0.0,
            precision_at_k=0.0,
            recall_at_k=0.0,
        )

    hits = 0
    mrr_sum = 0.0
    prec_sum = 0.0
    rec_sum = 0.0
    for q, tags in answerable:
        rel = set(q.relevant_tags)
        rr = reciprocal_rank(tags, rel, k=k)
        if rr > 0.0:
            hits += 1
        mrr_sum += rr
        prec_sum += precision_at_k(tags, rel, k=k)
        rec_sum += recall_at_k(tags, rel, k=k)

    n = len(answerable)
    return RetrievalMetrics(
        k=k,
        num_queries=n,
        hit_rate=round(hits / n, 4),
        mrr=round(mrr_sum / n, 4),
        precision_at_k=round(prec_sum / n, 4),
        recall_at_k=round(rec_sum / n, 4),
    )
