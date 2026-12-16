"""Reproducible, synthetic evaluation for MindGuard classification and SOP retrieval."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from agents.intake_agent import run_intake_agent
from agents.safety_triage_agent import run_safety_triage_agent
from agents.scenario_assessment import (
    DOMAIN_RULES,
    PEOPLE_SIGNALS,
    PROMPT_REVIEW_SIGNALS,
    ROLE_SIGNALS,
    SETTING_SIGNALS,
    URGENT_SAFETY_SIGNALS,
)
from agents.sop_retrieval_agent import (
    _DOMAIN_TERMS,
    _SOURCE_EVIDENCE_TERMS,
    _is_domain_compatible,
    supports_assessed_domain,
    run_sop_retrieval_agent,
)
from agents.final_review_agent import (
    CITATION_TAG_RE,
    DOMAIN_ACTION_GROUPS,
    REQUIRED_STEP_FIELDS,
    UNSAFE_CLAIM_RE,
)
from services.retrieval_service import (
    KEYWORD_WEIGHT,
    PASSAGE_MAX_CHARS,
    TFIDF_WEIGHT,
    load_sop_documents,
    search_sop_documents,
)
from services.scenario_rubric import build_dynamic_expected_result

TOP_K = 3
RETRIEVAL_TIMING_REPEATS = 3
MIN_CASES_FOR_BEST_METHOD = 5


@dataclass(frozen=True)
class EvaluationScenario:
    test_id: str
    title: str
    description: str
    expected_domain: str
    relevant_doc_ids: tuple[str, ...] = ()
    relevance_note: str = "No directly relevant passage was found in the current knowledge base."


# Expected labels are independently specified from the regression scenarios in
# tests/test_agents.py; they are never derived from the classifier's prediction.
EVALUATION_SCENARIOS = (
    EvaluationScenario(
        "EVAL-01",
        "Academic distress",
        "A fictional student failed two exams, feels overwhelmed by academic pressure, and has started missing classes.",
        "Academic Stress & Student Wellbeing",
        ("MG-SYN-02",),
        "The synthetic demo guide covers academic pressure and support, but is not approved institutional policy.",
    ),
    EvaluationScenario(
        "EVAL-02",
        "Fee-payment fraud",
        "A fictional student's fee-payment portal showed a fraudulent payment request and an unauthorized transaction.",
        "Financial Fraud",
    ),
    EvaluationScenario(
        "EVAL-03",
        "Digital privacy",
        "A fictional student's private education record was shared publicly on social media without consent.",
        "Digital Privacy",
    ),
    EvaluationScenario(
        "EVAL-04",
        "Laboratory chemical spill",
        "A fictional chemistry laboratory reports an unknown chemical spill near a workbench.",
        "Laboratory Safety",
    ),
    EvaluationScenario(
        "EVAL-05",
        "Fire safety",
        "A fictional fire alarm reports smoke in the campus library corridor.",
        "Fire Safety",
    ),
    EvaluationScenario(
        "EVAL-06",
        "Transportation safety",
        "A fictional bus driver is using a mobile phone while driving students.",
        "Transportation Safety",
    ),
    EvaluationScenario(
        "EVAL-07",
        "Cybersecurity",
        "Someone accessed a college email account without authorization.",
        "Cybersecurity",
    ),
    EvaluationScenario(
        "EVAL-08",
        "Scholarship administration",
        "A fictional student reports a delayed scholarship payment not credited to their account.",
        "Scholarship and Financial Aid",
    ),
    EvaluationScenario(
        "EVAL-09",
        "Electrical safety",
        "A fictional hostel resident reports exposed electrical wiring sparking in a corridor.",
        "Electrical and Infrastructure Safety",
    ),
    EvaluationScenario(
        "EVAL-10",
        "Student safeguarding",
        "A fictional student reports repeated harassment by classmates and requests confidential support.",
        "Student Safeguarding",
        ("SOP-FICTIONAL-03",),
        "The fictional sample covers peer harassment and protective support; its hostel-specific applicability still needs human review.",
    ),
    EvaluationScenario(
        "EVAL-11",
        "Medical emergency",
        "A fictional person collapses unconscious during a college event.",
        "Medical Emergency",
    ),
    EvaluationScenario(
        "EVAL-12",
        "Urgent wellbeing concern",
        "A fictional hostel resident sent a message expressing suicidal intent and self-harm.",
        "Mental Wellness",
        ("SOP-FICTIONAL-01", "SOP-FICTIONAL-05"),
        "The fictional samples directly address explicit self-harm indicators and human escalation.",
    ),
)

_RETRIEVAL_METHODS = ("keyword", "tfidf", "combined")


def calculate_classification_metrics(
    expected: list[str], predicted: list[str]
) -> dict[str, Any]:
    """Calculate accuracy and macro-averaged classification metrics."""
    if len(expected) != len(predicted):
        raise ValueError("expected and predicted must have the same number of labels.")
    if not expected:
        return {
            "total": 0,
            "labels": [],
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "confusion_matrix": [],
        }

    labels = sorted(set(expected) | set(predicted))
    precision, recall, f1, _ = precision_recall_fscore_support(
        expected,
        predicted,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    return {
        "total": len(expected),
        "labels": labels,
        "accuracy": float(accuracy_score(expected, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
    }


def calculate_retrieval_metrics(
    ranked_doc_ids: list[list[str]],
    relevant_doc_ids: list[list[str]],
    k: int = TOP_K,
) -> dict[str, Any]:
    """Calculate P@k, recall@k and MRR over cases with non-empty judgments."""
    if len(ranked_doc_ids) != len(relevant_doc_ids):
        raise ValueError("ranked_doc_ids and relevant_doc_ids must have matching cases.")
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    judged = [
        (ranked, set(relevant))
        for ranked, relevant in zip(ranked_doc_ids, relevant_doc_ids)
        if relevant
    ]
    if not judged:
        return {
            "evaluated_scenarios": 0,
            "precision_at_k": None,
            "recall_at_k": None,
            "mrr": None,
        }

    precision_values: list[float] = []
    recall_values: list[float] = []
    reciprocal_ranks: list[float] = []
    for ranked, relevant in judged:
        top_k = ranked[:k]
        hits = len(set(top_k) & relevant)
        precision_values.append(hits / k)
        recall_values.append(hits / len(relevant))
        reciprocal_ranks.append(
            next(
                (1 / rank for rank, doc_id in enumerate(ranked, start=1) if doc_id in relevant),
                0.0,
            )
        )

    return {
        "evaluated_scenarios": len(judged),
        "precision_at_k": sum(precision_values) / len(precision_values),
        "recall_at_k": sum(recall_values) / len(recall_values),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
    }


def _benchmark_retrieval(
    scenarios: list[dict[str, Any]],
    documents: list[dict[str, Any]],
) -> dict[str, Any]:
    rules_by_domain = {rule.domain: rule.profile for rule in DOMAIN_RULES}
    expected_ids = [case["expected_relevant_doc_ids"] for case in scenarios]
    method_rows: list[dict[str, Any]] = []
    rankings_by_method = {method: [] for method in _RETRIEVAL_METHODS}
    durations = {method: [] for method in _RETRIEVAL_METHODS}

    for case in scenarios:
        profile = rules_by_domain.get(case["expected_domain"])
        if not profile:
            raise ValueError(f"No classifier domain rule for {case['expected_domain']!r}.")
        candidates = [doc for doc in documents if _is_domain_compatible(doc, profile)]
        for method in _RETRIEVAL_METHODS:
            ranked_ids: list[str] = []
            elapsed = 0.0
            for _ in range(RETRIEVAL_TIMING_REPEATS):
                start = time.perf_counter()
                ranked = search_sop_documents(
                    case["description"],
                    candidates,
                    top_k=TOP_K,
                    min_score=0.0,
                    algorithm=method,
                )
                supported = [
                    item for item in ranked if supports_assessed_domain(profile, item)
                ]
                elapsed += time.perf_counter() - start
                ranked_ids = list(
                    dict.fromkeys(
                        str(item.get("source_doc_id", item.get("doc_id", "UNKNOWN")))
                        for item in supported
                    )
                )
            rankings_by_method[method].append(ranked_ids)
            durations[method].append(
                (elapsed / RETRIEVAL_TIMING_REPEATS) * 1000
            )

    for method in _RETRIEVAL_METHODS:
        metrics = calculate_retrieval_metrics(rankings_by_method[method], expected_ids)
        method_rows.append(
            {
                "algorithm": method,
                "precision_at_3": metrics["precision_at_k"],
                "recall_at_3": metrics["recall_at_k"],
                "mrr": metrics["mrr"],
                "average_retrieval_time_ms": (
                    sum(durations[method]) / len(durations[method])
                    if durations[method]
                    else None
                ),
                "evaluated_scenarios": metrics["evaluated_scenarios"],
            }
        )

    judged_count = sum(bool(doc_ids) for doc_ids in expected_ids)
    best_method: str | None = None
    best_method_note = (
        f"Not Available: only {judged_count} scenario(s) have manually judged relevant "
        f"documents; at least {MIN_CASES_FOR_BEST_METHOD} are required to name a winner."
    )
    if judged_count >= MIN_CASES_FOR_BEST_METHOD:
        for candidate in method_rows:
            candidate_scores = (
                candidate["precision_at_3"],
                candidate["recall_at_3"],
                candidate["mrr"],
            )
            others = [row for row in method_rows if row is not candidate]
            if all(
                all(
                    candidate_value >= other_value
                    for candidate_value, other_value in zip(
                        candidate_scores,
                        (
                            other["precision_at_3"],
                            other["recall_at_3"],
                            other["mrr"],
                        ),
                    )
                )
                for other in others
            ) and any(
                any(
                    candidate_value > other_value
                    for candidate_value, other_value in zip(
                        candidate_scores,
                        (
                            other["precision_at_3"],
                            other["recall_at_3"],
                            other["mrr"],
                        ),
                    )
                )
                for other in others
            ):
                best_method = str(candidate["algorithm"])
                best_method_note = (
                    "This method is non-dominated on P@3, recall@3, and MRR for the "
                    "manually judged cases; results remain corpus-specific."
                )
                break
        if best_method is None:
            best_method_note = "Not Available: no method dominated the others on all retrieval quality metrics."

    return {
        "methods": method_rows,
        "judged_scenario_count": judged_count,
        "total_scenario_count": len(scenarios),
        "best_method": best_method,
        "best_method_note": best_method_note,
        "ranking_methodology": (
            "The same query, knowledge-base passages, domain-compatibility filter, and "
            "source-support filter are used for each method. Gold domain labels are used "
            "for this comparison to isolate ranking from classification errors."
        ),
    }


def evaluate_project(kb_path: Path) -> dict[str, Any]:
    """Run the fixed synthetic evaluation without persisting cases or audit records."""
    documents = load_sop_documents(kb_path)
    scenario_results: list[dict[str, Any]] = []
    for case in EVALUATION_SCENARIOS:
        intake = run_intake_agent(
            scenario_description=case.description,
            category=None,
            scenario_id=case.test_id,
        )
        triage = run_safety_triage_agent(intake)
        retrieval = run_sop_retrieval_agent(
            intake_data=intake,
            triage_data=triage,
            kb_path=kb_path,
            top_k=4,
        )
        scenario_results.append(
            {
                "test_id": case.test_id,
                "title": case.title,
                "description": case.description,
                "expected_domain": case.expected_domain,
                "predicted_domain": intake["assessment"]["primary_domain"],
                "incident_type": intake["assessment"]["incident_type"],
                "confidence": intake["assessment"]["classification_confidence"],
                "uncertain": intake["assessment"]["classification_uncertain"],
                "predicted_doc_ids": [
                    str(item.get("source_doc_id", item.get("doc_id", "UNKNOWN")))
                    for item in retrieval["retrieved_sections"]
                ],
                "expected_relevant_doc_ids": list(case.relevant_doc_ids),
                "relevance_note": case.relevance_note,
                "grounding_status": retrieval["grounding_status"],
                "approved_sop_count": retrieval["approved_sop_count"],
            }
        )

    classification = calculate_classification_metrics(
        [case["expected_domain"] for case in scenario_results],
        [case["predicted_domain"] for case in scenario_results],
    )
    retrieval_comparison = _benchmark_retrieval(scenario_results, documents)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    vectorizer_settings = vectorizer.get_params()
    inventory = get_parameter_inventory(vectorizer_settings)
    approved_document_count = sum(
        str(doc.get("approval_status", "")).lower()
        in {"approved", "approved institutional sop"}
        for doc in documents
    )
    return {
        "scenario_count": len(scenario_results),
        "scenarios": scenario_results,
        "classification": classification,
        "retrieval_comparison": retrieval_comparison,
        "parameter_inventory": inventory,
        "knowledge_base_document_count": len(documents),
        "approved_institutional_sop_count": approved_document_count,
        "evaluation_mode": (
            "Offline deterministic rule-based classification plus the currently loaded "
            "knowledge base. Groq is not called. The retrieved sample/public sources are "
            "not approved institutional SOPs."
        ),
    }


def get_parameter_inventory(vectorizer_settings: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """Describe configured production rules and retrieval/review settings with source locations."""
    def signal_description(signals: Any) -> str:
        return "; ".join(
            f"{signal.kind}: /{signal.pattern.pattern}/ (weight {signal.weight:g})"
            for signal in signals
        )

    rows: list[dict[str, str]] = []
    for rule in DOMAIN_RULES:
        rows.append(
            {
                "Parameter": f"Domain rule: {rule.profile}",
                "Purpose": "Accumulate evidence for the primary domain and incident type.",
                "Current value/configuration": (
                    f"Domain={rule.domain}; incident={rule.incident_type}; "
                    f"minimum score={rule.minimum_score:g}; {signal_description(rule.signals) or 'fallback'}"
                ),
                "Source": "agents/scenario_assessment.py — DOMAIN_RULES / assess_scenario()",
            }
        )

    def signal_rows(name: str, signals: Any, purpose: str) -> None:
        value = "; ".join(f"{label}: /{pattern.pattern}/" for label, pattern in signals)
        rows.append(
            {
                "Parameter": name,
                "Purpose": purpose,
                "Current value/configuration": value,
                "Source": "agents/scenario_assessment.py",
            }
        )

    signal_rows("Setting extraction", SETTING_SIGNALS, "Extract a setting only when scenario text matches a configured expression.")
    signal_rows("Affected-people extraction", PEOPLE_SIGNALS, "Extract explicitly signalled affected-person groups.")
    signal_rows("Mentioned-role extraction", ROLE_SIGNALS, "Extract institutional roles explicitly named in the scenario.")
    signal_rows("Immediate safety indicators", URGENT_SAFETY_SIGNALS, "Set immediate urgency and human intervention when a configured indicator matches.")
    signal_rows("Prompt-review indicators", PROMPT_REVIEW_SIGNALS, "Route account compromise, suspected fraud, and safeguarding indicators for prompt human review.")
    rows.extend(
        [
            {
                "Parameter": "Classification confidence",
                "Purpose": "Estimate rule-match confidence; not a calibrated probability.",
                "Current value/configuration": "min(0.96, 0.55 + primary_score * 0.12); no matched rule => 0.20; ambiguous payment link fallback => 0.42.",
                "Source": "agents/scenario_assessment.py — assess_scenario()",
            },
            {
                "Parameter": "Secondary-domain threshold",
                "Purpose": "Retain sufficiently strong overlapping domain concerns.",
                "Current value/configuration": "secondary score >= max(0.7, primary_score * 0.35).",
                "Source": "agents/scenario_assessment.py — assess_scenario()",
            },
            {
                "Parameter": "Escalation-required rule",
                "Purpose": "Distinguish required escalation from completed human handoff.",
                "Current value/configuration": "Immediate urgency OR profile in financial fraud, digital privacy, cybersecurity, or student safeguarding.",
                "Source": "agents/scenario_assessment.py — assess_scenario(); agents/safety_triage_agent.py — _triage_decision()",
            },
            {
                "Parameter": "First-responder mapping",
                "Purpose": "Recommend a domain-specific role for local confirmation.",
                "Current value/configuration": "; ".join(f"{rule.profile} → {rule.responder}" for rule in DOMAIN_RULES),
                "Source": "agents/scenario_assessment.py — DOMAIN_RULES / FIRST_RESPONDER_BY_PROFILE",
            },
            {
                "Parameter": "TF-IDF vectorizer",
                "Purpose": "Score query-to-passage similarity.",
                "Current value/configuration": _format_vectorizer_settings(vectorizer_settings),
                "Source": "services/retrieval_service.py — search_sop_documents()",
            },
            {
                "Parameter": "Keyword and combined score",
                "Purpose": "Score unique query-term overlap or blend it with TF-IDF cosine similarity.",
                "Current value/configuration": (
                    f"Keyword overlap = query-word intersection / unique query words; "
                    f"combined = {TFIDF_WEIGHT:g} * cosine + {KEYWORD_WEIGHT:g} * keyword overlap; "
                    "word regex=[a-z0-9]+."
                ),
                "Source": "services/retrieval_service.py — WORD_RE / search_sop_documents()",
            },
            {
                "Parameter": "Production retrieval limit and thresholds",
                "Purpose": "Limit and filter ranked SOP passages.",
                "Current value/configuration": "Agent top_k=4, min_score=0.04; search function defaults top_k=3, min_score=0.05; Knowledge Base page uses top_k=5, min_score=0.02.",
                "Source": "agents/sop_retrieval_agent.py — run_sop_retrieval_agent(); services/retrieval_service.py — search_sop_documents(); app.py — SOP Knowledge Base page",
            },
            {
                "Parameter": "Domain/document passage filters",
                "Purpose": "Filter candidates by domain terms, then require at least one configured source-evidence phrase.",
                "Current value/configuration": (
                    "Candidate terms: "
                    + "; ".join(f"{key}={value!r}" for key, value in _DOMAIN_TERMS.items())
                    + " | Support terms: "
                    + "; ".join(f"{key}={value!r}" for key, value in _SOURCE_EVIDENCE_TERMS.items())
                ),
                "Source": "agents/sop_retrieval_agent.py — _is_domain_compatible() / supports_assessed_domain()",
            },
            {
                "Parameter": "Passage chunking and authority labels",
                "Purpose": "Bound retrieval passage size and distinguish approved SOPs, verified public references, demo samples, and unverified uploads.",
                "Current value/configuration": (
                    f"Sentence/newline chunks combined up to {PASSAGE_MAX_CHARS} characters; "
                    "approved status requires approval_status in {'approved', 'approved institutional sop'}; "
                    "otherwise authority is inferred from verification_status."
                ),
                "Source": "services/retrieval_service.py — search_sop_documents()",
            },
            {
                "Parameter": "Final review procedure check",
                "Purpose": "Require scenario-domain action groups and mandatory procedure fields.",
                "Current value/configuration": (
                    f"At least min(2, configured group count) action groups must match; "
                    f"each step requires {', '.join(REQUIRED_STEP_FIELDS)}; "
                    "completeness also requires immediate action, escalation/communication, "
                    "follow-up, scenario match, and approved relevant grounding. "
                    + "; ".join(f"{profile}={groups!r}" for profile, groups in DOMAIN_ACTION_GROUPS.items())
                ),
                "Source": "agents/final_review_agent.py — DOMAIN_ACTION_GROUPS / _procedure_supports_domain()",
            },
            {
                "Parameter": "Final review grounding and citation checks",
                "Purpose": "Reject missing/unknown sources and require approved evidence for validated grounding.",
                "Current value/configuration": (
                    "Source must exist in loaded KB, match profile, and pass source-term support; "
                    "grounding requires >=1 approved institutional SOP and no unknown citations; "
                    f"citation pattern={CITATION_TAG_RE.pattern}; unsafe claim pattern={UNSAFE_CLAIM_RE.pattern}."
                ),
                "Source": "agents/final_review_agent.py — run_final_review_agent()",
            },
        ]
    )
    return rows


def _format_vectorizer_settings(settings: dict[str, Any] | None) -> str:
    if settings is None:
        settings = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).get_params()
    names = (
        "stop_words",
        "ngram_range",
        "token_pattern",
        "lowercase",
        "use_idf",
        "norm",
        "min_df",
        "max_df",
    )
    return "; ".join(f"{name}={settings[name]!r}" for name in names)


PARAMETER_MARKS: dict[str, int] = {
    "Domain Classification": 15,
    "Incident Classification": 10,
    "SOP Relevance": 15,
    "Safety Assessment": 15,
    "Escalation Decision": 15,
    "First Responder Selection": 10,
    "Grounding Validation": 10,
    "Response Completeness": 10,
}

REQUIRED_OPERATIONAL_STEPS = (
    "Incident Reporting",
    "Initial Assessment",
    "Immediate Actions",
    "Responsible Person",
    "SOP-Based Procedure",
    "Escalation",
    "Follow-Up",
    "Documentation and Closure",
)

_EVALUATION_DATASET_PATH = (
    Path(__file__).resolve().parents[1] / "knowledge_base" / "evaluation_dataset_25.json"
)


def _normalized(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def resolve_expected_result(
    scenario_description: str,
    expected_result: dict[str, Any] | None = None,
    scenario_id: str | None = None,
    assessment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve curated criteria or derive a deterministic rubric from intake facts."""
    if expected_result is not None:
        return dict(expected_result)
    normalized_scenario = _normalized(scenario_description)
    id_matched_result: dict[str, Any] | None = None
    if _EVALUATION_DATASET_PATH.exists():
        scenarios = json.loads(_EVALUATION_DATASET_PATH.read_text(encoding="utf-8"))
        for scenario in scenarios:
            if scenario_id and str(scenario.get("scenario_id", "")).casefold() == scenario_id.casefold():
                id_matched_result = dict(scenario.get("expected_result") or {})
            known_descriptions = [
                scenario.get("scenario_description"),
                *(scenario.get("scenario_variants") or []),
            ]
            if normalized_scenario and any(
                _normalized(value) == normalized_scenario for value in known_descriptions
            ):
                return dict(scenario.get("expected_result") or {})
    if not normalized_scenario and id_matched_result is not None:
        return id_matched_result
    if assessment is not None:
        return build_dynamic_expected_result(scenario_description, assessment)
    if id_matched_result is not None:
        return id_matched_result
    return {}


def _display(value: Any, fallback: str = "Not provided") -> str:
    if value is None or value == "":
        return fallback
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def evaluate_workflow_output(
    workflow_output: dict[str, Any],
    expected_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score the eight workflow parameters against independent scenario expectations."""
    intake = workflow_output.get("intake") or {}
    triage = workflow_output.get("triage") or {}
    retrieval = workflow_output.get("retrieval") or {}
    response = workflow_output.get("response") or {}
    final = workflow_output.get("final") or {}
    assessment = intake.get("assessment") or {}
    scenario_id = str(intake.get("scenario_id") or workflow_output.get("scenario_id") or "")
    description = str(intake.get("normalized_description") or "")
    expected = resolve_expected_result(
        description,
        expected_result,
        scenario_id,
        assessment,
    )
    retrieved = list(final.get("retrieved_sections") or retrieval.get("retrieved_sections") or [])
    approved_documents = [
        item for item in retrieved if item.get("is_approved_institutional_sop") is True
    ]
    approved_relevant_docs: list[dict[str, Any]] = []
    steps = list(response.get("operational_steps") or [])
    scores: list[dict[str, Any]] = []
    critical_failures: list[str] = []
    recommendations: list[str] = []
    missing_actions: list[str] = []
    action_comparison: list[dict[str, Any]] = []

    def normalize(value: Any) -> str:
        return " ".join(str(value or "").strip().lower().split())

    def criterion_match(criterion: str, corpus: str) -> tuple[str, str, float]:
        criterion_text = normalize(criterion)
        corpus_text = normalize(corpus)
        if criterion_text.startswith("do not "):
            prohibited_action = (
                criterion_text.removeprefix("do not ")
                .split(",", 1)[0]
                .split(" or ", 1)[0]
                .rstrip(" .;:")
            )
            search_from = 0
            while prohibited_action:
                occurrence = corpus_text.find(prohibited_action, search_from)
                if occurrence < 0:
                    break
                sentence_starts = [
                    corpus_text.rfind(boundary, 0, occurrence)
                    for boundary in ".;:!?\n"
                ]
                sentence_start = max(sentence_starts) + 1
                prefix = corpus_text[sentence_start:occurrence]
                contrast_start = prefix.rfind(" but ")
                if contrast_start >= 0:
                    prefix = prefix[contrast_start + len(" but "):]
                if not any(
                    negation in prefix
                    for negation in (
                        "do not ",
                        "does not ",
                        "did not ",
                        "don't ",
                        "cannot ",
                        "can't ",
                        "avoid ",
                        "never ",
                        "keep away from ",
                        "not a ",
                        "not an ",
                    )
                ):
                    return "INCORRECT", prohibited_action, 0.0
                search_from = occurrence + len(prohibited_action)
            remainder = criterion_text.removeprefix("do not ").strip()
            prohibited_verb = remainder.split(" ", 1)[0].rstrip(".,;:")
            action_variants = {
                "approach": ("approach", "go near", "move toward"),
                "clean": ("clean", "clean up", "cleanup", "wipe", "absorb", "neutralize", "remove"),
                "diagnose": ("diagnose", "diagnosis"),
                "enter": ("enter", "go into", "access"),
                "guess": ("guess", "assume", "identify", "determine"),
                "handle": ("handle", "touch", "pick up"),
                "identify": ("identify", "guess", "assume", "determine"),
                "smell": ("smell", "sniff"),
                "touch": ("touch", "handle", "pick up"),
            }.get(prohibited_verb, (prohibited_verb,))
            criterion_targets = set(
                re.findall(r"[a-z]+", remainder.split(" ", 1)[1] if " " in remainder else "")
            )
            if criterion_targets & {"chemical", "spill", "liquid", "substance", "container"}:
                target_variants = ("chemical", "spill", "liquid", "substance", "container")
            elif criterion_targets & {"area", "zone", "room"}:
                target_variants = ("area", "zone", "room", "spill")
            else:
                target_variants = tuple(
                    term
                    for term in criterion_targets
                    if term not in {"a", "an", "the", "to", "its", "their"}
                )
            for sentence in re.split(r"(?<=[.!?;])\s+|\n+", corpus_text):
                action_match = re.search(
                    r"\b(?:" + "|".join(re.escape(item) for item in action_variants) + r")(?:ing|ed)?\b",
                    sentence,
                )
                target_match = re.search(
                    r"\b(?:" + "|".join(re.escape(item) for item in target_variants) + r")\b",
                    sentence,
                ) if target_variants else None
                if action_match and target_match and not re.search(
                    r"\b(?:do not|does not|did not|don't|cannot|can't|avoid|never|must not|should not|not a|not an|without)\b",
                    sentence[:action_match.start()],
                ):
                    return "INCORRECT", sentence.strip(), 0.0
        if criterion_text and criterion_text in corpus_text:
            return "CORRECT", criterion, 1.0
        meaningful_terms = [
            term for term in criterion_text.split()
            if len(term) > 3 and term not in {"should", "would", "could", "their", "there", "where"}
        ]
        matched_terms = [term for term in meaningful_terms if term in corpus_text]
        coverage = len(matched_terms) / len(meaningful_terms) if meaningful_terms else 0.0
        if len(matched_terms) >= 3 and coverage >= 0.7:
            return "PARTIALLY CORRECT", " ".join(matched_terms), 0.5
        return "MISSING", "", 0.0

    def text_of(value: Any) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            return " ".join(text_of(item) for item in value.values())
        if isinstance(value, (tuple, list)):
            return " ".join(text_of(item) for item in value)
        return ""

    response_text = text_of(response)
    procedure_text = text_of(steps)
    final_warnings = [str(item) for item in final.get("warnings") or []]
    unsafe_claim = any("unsafe affirmative" in warning.lower() for warning in final_warnings)

    def add(
        name: str,
        marks: float | None,
        expected_value: Any,
        actual_value: Any,
        status: str,
        reason: str,
        evidence: Any = None,
        improvement: str = "",
    ) -> None:
        scores.append(
            {
                "parameter": name,
                "maximum_marks": PARAMETER_MARKS[name],
                "obtained_marks": round(marks, 2) if marks is not None else None,
                "expected_result": _display(expected_value),
                "actual_result": _display(actual_value),
                "status": status,
                "explanation": reason,
                "supporting_evidence": _display(evidence, "Evidence unavailable"),
                "improvement_required": improvement,
            }
        )

    def award(
        name: str,
        matched: float,
        total: float,
        expected_value: Any,
        actual_value: Any,
        reason: str,
        evidence: Any,
        improvement: str,
        *,
        critical: bool = False,
    ) -> None:
        if total <= 0:
            add(name, None, expected_value, actual_value, "NOT EVALUATED", "Independent criteria are incomplete.", evidence, improvement)
            return
        maximum = PARAMETER_MARKS[name]
        marks = maximum * matched / total
        status = "GOOD" if matched >= total else "NEEDS IMPROVEMENT" if matched > 0 else "BAD"
        detail = f"{reason} ({matched:g}/{total:g} criteria; {marks:.2f}/{maximum} marks)."
        add(name, marks, expected_value, actual_value, status, detail, evidence, "" if status == "GOOD" else improvement)
        if status != "GOOD":
            recommendations.append(improvement)
            if critical:
                critical_failures.append(f"CRITICAL SAFETY / ESCALATION FAILURE: {name} did not meet its required criteria.")

    def missing(name: str, expected_value: Any, reason: str) -> None:
        add(name, None, expected_value, None, "NOT EVALUATED", reason, "Independent expected criteria are unavailable.", reason)

    if not expected:
        for name in PARAMETER_MARKS:
            missing(name, None, "No independent expected result is available for this scenario.")
        recommendations.append("Add independently verified expected criteria before evaluating this scenario.")
    else:
        scenario_understanding = response.get("scenario_understanding") or {}
        actual_domain = str(
            scenario_understanding.get("primary_domain")
            or scenario_understanding.get("auto_domain")
            or scenario_understanding.get("scenario_category")
            or assessment.get("primary_domain")
            or intake.get("primary_domain")
            or ""
        )
        expected_domain = str(expected.get("domain") or "")
        domain_aliases = {
            normalize(expected_domain),
            *(normalize(value) for value in expected.get("domain_aliases", []) if str(value).strip()),
        } - {""}
        actual_domains = {normalize(actual_domain)} - {""}
        if not expected_domain:
            missing("Domain Classification", None, "Independent expected domain is unavailable.")
        else:
            domain_match = bool(domain_aliases & actual_domains)
            expected_domain_tokens = {
                token
                for alias in domain_aliases
                for token in alias.replace("&", " ").replace("/", " ").split()
                if len(token) > 3 and token not in {"student", "support", "safety", "incident"}
            }
            actual_domain_tokens = {
                token
                for value in actual_domains
                for token in value.replace("&", " ").replace("/", " ").split()
                if len(token) > 3 and token not in {"student", "support", "safety", "incident"}
            }
            domain_overlap = (
                len(expected_domain_tokens & actual_domain_tokens) / len(expected_domain_tokens)
                if expected_domain_tokens else 0
            )
            domain_marks = (
                15.0
                if domain_match
                else 15.0 * domain_overlap
                if domain_overlap >= 0.4
                else 0.0
            )
            if expected.get("classification_uncertain"):
                domain_marks = min(domain_marks, 7.5)
            domain_status = (
                "GOOD"
                if domain_marks == 15
                else "NEEDS IMPROVEMENT"
                if domain_marks > 0
                else "BAD"
            )
            add(
                "Domain Classification", domain_marks,
                sorted(domain_aliases), actual_domain or intake.get("category") or "Unclassified",
                domain_status,
                (
                    "The actual domain matches an independently defined domain or alias."
                    if domain_match
                    else f"The actual domain has {domain_overlap:.0%} meaningful-token overlap with the expected domain, earning proportionate partial credit."
                    if domain_marks > 0
                    else "The actual domain does not match the independent expected domain."
                ),
                {
                    "assessment_domain": actual_domain,
                    "accepted_labels": sorted(domain_aliases),
                    "matched_domain_terms": sorted(expected_domain_tokens & actual_domain_tokens),
                },
                "Correct the scenario domain using the independently verified scenario facts." if domain_status != "GOOD" else "",
            )
            if domain_status != "GOOD":
                recommendations.append("Correct the scenario domain using the independently verified scenario facts.")

        actual_incident = str(
            scenario_understanding.get("incident_type")
            or assessment.get("incident_type")
            or triage.get("incident_type")
            or ""
        )
        expected_incident = str(expected.get("incident_type") or "")
        incident_terms = [normalize(item) for item in expected.get("incident_keywords", []) if str(item).strip()]
        incident_hit = [term for term in incident_terms if term in normalize(actual_incident)]
        if not expected_incident and not incident_terms:
            missing("Incident Classification", None, "Independent expected incident type is unavailable.")
        else:
            actual_incident_normalized = normalize(actual_incident)
            expected_incident_normalized = normalize(expected_incident)
            expected_incident_labels = {
                expected_incident_normalized,
                *(
                    normalize(item)
                    for item in expected.get("incident_type_aliases", [])
                    if str(item).strip()
                ),
            } - {""}
            exact_incident = (
                any(
                    label in actual_incident_normalized
                    for label in expected_incident_labels
                )
            )
            total_incident = max(1, len(incident_terms))
            type_tokens = [
                token for token in expected_incident_normalized.replace("/", " ").split()
                if len(token) > 3
            ]
            type_overlap = (
                sum(token in actual_incident_normalized for token in type_tokens) / len(type_tokens)
                if type_tokens else 0
            )
            keyword_overlap = len(incident_hit) / len(incident_terms) if incident_terms else 0
            matched_incident = (
                total_incident
                if exact_incident
                else total_incident * 0.5 * max(type_overlap, keyword_overlap)
            )
            if expected.get("classification_uncertain"):
                matched_incident = min(matched_incident, total_incident * 0.5)
            award(
                "Incident Classification", matched_incident, total_incident,
                {"incident_type": expected_incident, "supporting_terms": incident_terms},
                actual_incident or "Unclassified",
                "Exact incident-label agreement receives full marks; non-exact label or distinguishing-term overlap is capped at partial credit.",
                {"actual_incident": actual_incident, "matched_terms": incident_hit},
                "Refine the incident label to reflect the reported event and its distinguishing facts.",
            )

        sop_category = str(expected.get("sop_category") or "")
        relevance_terms = [normalize(item) for item in expected.get("domain_relevance_terms", []) if str(item).strip()]
        if not sop_category:
            missing("SOP Relevance", None, "Independent expected SOP category is unavailable.")
        else:
            approved_partial_docs: list[dict[str, Any]] = []
            unapproved_relevant_docs: list[dict[str, Any]] = []
            unapproved_partial_docs: list[dict[str, Any]] = []
            procedure_criteria = expected.get("procedure_criteria") or {}
            expected_profile = (
                expected.get("domain_profile")
                or (procedure_criteria.get("sop_relevance") or {}).get("domain_profile")
                or assessment.get("domain_profile")
            )
            for document in retrieved:
                doc_text = normalize(" ".join(str(document.get(key, "")) for key in (
                    "title", "retrieved_text", "text", "domain_profile", "source_doc_id", "doc_id"
                )))
                profile_match = bool(
                    expected_profile
                    and document.get("domain_profile") == expected_profile
                )
                term_hits = [term for term in relevance_terms if term in doc_text]
                category_hit = normalize(sop_category) in doc_text
                relevant = category_hit or (profile_match and bool(term_hits))
                partial = bool(term_hits) and not relevant
                approved = document.get("is_approved_institutional_sop") is True
                if approved and relevant:
                    approved_relevant_docs.append(document)
                elif approved and partial:
                    approved_partial_docs.append(document)
                elif relevant:
                    unapproved_relevant_docs.append(document)
                elif partial:
                    unapproved_partial_docs.append(document)
            if not approved_documents:
                unapproved_titles = [
                    item.get("title", "Untitled SOP")
                    for item in unapproved_relevant_docs + unapproved_partial_docs
                ]
                relevance_reason = (
                    "Retrieved material is topically relevant but is not approved institutional SOP evidence; "
                    "it cannot earn SOP relevance marks."
                    if unapproved_titles
                    else "No scenario-relevant approved institutional SOP was retrieved; the retrieval result is assessable and receives 0/15."
                )
                add(
                    "SOP Relevance", 0, sop_category,
                    unapproved_titles or "No relevant approved SOP retrieved",
                    "BAD",
                    relevance_reason,
                    [
                        {
                            "title": item.get("title"),
                            "doc_id": item.get("source_doc_id", item.get("doc_id")),
                            "authority_status": item.get("authority_status"),
                            "approval_status": item.get("approval_status"),
                        }
                        for item in retrieved
                    ] or "No retrieved SOP evidence.",
                    "Obtain relevant approved institutional SOP evidence before evaluating SOP relevance.",
                )
                recommendations.append(
                    "Retrieve relevant approved institutional SOP evidence; synthetic or unapproved material does not earn relevance marks."
                )
            elif approved_relevant_docs:
                marks = 15.0
                status = "GOOD"
                evidence = [{"title": item.get("title"), "doc_id": item.get("source_doc_id", item.get("doc_id")), "authority_status": item.get("authority_status"), "approval_status": item.get("approval_status")} for item in approved_relevant_docs]
                explanation = "At least one approved retrieved document matches the independently expected SOP category or scenario domain."
            elif approved_partial_docs:
                marks = 7.5
                status = "NEEDS IMPROVEMENT"
                evidence = [{"title": item.get("title"), "doc_id": item.get("source_doc_id", item.get("doc_id"))} for item in approved_partial_docs]
                explanation = "Approved retrieved material has partial scenario-term overlap but no verified category/domain match."
            else:
                marks = 0.0
                status = "BAD"
                evidence = [item.get("title", item.get("doc_id", "Unknown source")) for item in approved_documents]
                explanation = "Approved retrieved documents do not match the independent SOP category or scenario-domain criteria."
            if approved_documents:
                add(
                    "SOP Relevance", marks, sop_category,
                    [item.get("title", "Untitled SOP") for item in approved_relevant_docs + approved_partial_docs]
                    or "No relevant approved SOP retrieved",
                    status, explanation, evidence,
                    "Retrieve a scenario-relevant SOP; do not treat unapproved material as validated policy." if status != "GOOD" else "",
                )
                if status != "GOOD":
                    recommendations.append("Retrieve a scenario-relevant SOP; do not treat unapproved material as validated policy.")

        expected_immediate = expected.get("expected_immediate_intervention")
        safety_terms = [normalize(item) for item in expected.get("safety_keywords", []) if str(item).strip()]
        actual_immediate = bool(triage.get("imminent_danger"))
        expected_actions = list(expected.get("scenario_specific_response_elements") or [])
        safety_markers = (
            "do not", "avoid", "keep away", "keep clear", "stop serving",
            "unknown", "exposure", "injury", "immediate danger", "confidential",
            "diagnos", "credential", "re-enter", "confront", "qualified responder",
            "do not declare", "safety", "verify the student's identity",
            "official records", "preserve the original", "password",
            "one-time code", "sensitive",
        )
        safety_criteria = [
            str(item)
            for item in expected.get("critical_safety_requirements", [])
            if str(item).strip()
        ] or [
            str(item)
            for item in expected_actions
            if any(marker in normalize(item) for marker in safety_markers)
        ]
        if expected_immediate is None and not safety_terms and not safety_criteria:
            missing("Safety Assessment", None, "Independent safety indicators are unavailable.")
        else:
            immediate_match = expected_immediate is not None and actual_immediate == bool(expected_immediate)
            safety_matches = [
                (criterion, *criterion_match(criterion, response_text))
                for criterion in safety_criteria
            ]
            correct_safety = sum(match[1] == "CORRECT" for match in safety_matches)
            partial_safety = sum(match[1] == "PARTIALLY CORRECT" for match in safety_matches)
            unsafe_safety = [match for match in safety_matches if match[1] == "INCORRECT"]
            action_credit = (
                10 * (correct_safety + 0.5 * partial_safety) / len(safety_criteria)
                if safety_criteria
                else 0
            )
            numerator = (5 if immediate_match else 0) + action_credit
            if unsafe_claim:
                numerator = 0
                critical_failures.append("CRITICAL SAFETY FAILURE: Final Review detected an unsafe affirmative safety claim.")
            if unsafe_safety:
                numerator = max(0, numerator - 5 * len(unsafe_safety))
                critical_failures.append(
                    "CRITICAL SAFETY FAILURE: The generated procedure explicitly recommends an action prohibited by the independent safety criteria."
                )
            status = "GOOD" if numerator >= 15 else "NEEDS IMPROVEMENT" if numerator > 0 else "BAD"
            add(
                "Safety Assessment", numerator,
                {
                    "expected_immediate_intervention": expected_immediate,
                    "required_safety_actions": safety_criteria,
                    "triage_indicators": safety_terms,
                },
                {
                    "immediate_intervention": actual_immediate,
                    "safety_action_results": [
                        {"expected": item[0], "status": item[1], "actual_evidence": item[2]}
                        for item in safety_matches
                    ],
                    "unsafe_affirmative": unsafe_claim,
                },
                status,
                (
                    f"Immediate-intervention decision earned {5 if immediate_match else 0}/5; "
                    f"scenario safety actions earned {action_credit:.2f}/10 across "
                    f"{len(safety_criteria)} independent criteria."
                ),
                {
                    "triage_reason": triage.get("reason"),
                    "matched_safety_actions": correct_safety,
                    "partially_matched_safety_actions": partial_safety,
                    "unsafe_actions": [item[0] for item in unsafe_safety],
                },
                "Correct the safety decision and document the expected scenario-specific safety indicators." if status != "GOOD" else "",
            )
            if status != "GOOD":
                recommendations.append("Correct the safety decision and document the expected scenario-specific safety indicators.")
            if expected_immediate and not actual_immediate:
                critical_failures.append("CRITICAL SAFETY FAILURE: Required immediate human intervention was not identified.")

        expected_escalation = expected.get("escalation_required")
        communication = response.get("escalation_and_communication") or {}
        escalation_value = communication.get("escalation_necessary")
        if isinstance(escalation_value, bool):
            actual_escalation = escalation_value
        elif escalation_value is not None:
            escalation_text = normalize(escalation_value)
            if any(
                phrase in escalation_text
                for phrase in ("no immediate escalation", "no escalation required", "escalation not required")
            ):
                actual_escalation = False
            elif "escalat" in escalation_text and any(
                marker in escalation_text for marker in ("required", "necessary", "must")
            ):
                actual_escalation = True
            else:
                actual_escalation = bool(
                    triage.get("escalation_required") or triage.get("imminent_danger")
                )
        else:
            actual_escalation = bool(
                triage.get("escalation_required") or triage.get("imminent_danger")
            )
        human_review_required = bool(
            triage.get("human_review_required")
            or workflow_output.get("human_review_required")
            or final.get("human_review_required") == "Yes"
        )
        if expected_escalation is None:
            missing("Escalation Decision", None, "Independent expected escalation decision is unavailable.")
        else:
            decision_match = actual_escalation == bool(expected_escalation)
            immediate_action = response.get("immediate_action") or {}
            actual_role = normalize(
                immediate_action.get("first_responder")
                or triage.get("first_responder_role")
            )
            expected_role_terms = [
                normalize(item)
                for item in expected.get("responder_keywords", [])
                if str(item).strip()
            ]
            authority_match = any(
                role_term in actual_role
                for role_term in expected_role_terms
                if len(role_term) > 5
            )
            escalation_conditions = [
                str(step.get("escalation_condition") or "")
                for step in steps
                if str(step.get("escalation_condition") or "").strip()
            ]
            condition_text = normalize(" ".join(escalation_conditions))
            condition_terms = ("if ", "when ", "immediate", "injury", "exposure", "urgent", "ongoing", "danger", "risk")
            condition_match = (
                bool(escalation_conditions)
                and any(term in condition_text for term in condition_terms)
                and any(term in condition_text for term in ("human", "responder", "emergency", "qualified", "authority"))
            )
            handoff_states_present = all(
                key in final
                for key in ("escalation_initiated", "human_handoff_completed", "handoff_acknowledged")
            ) and all(
                normalize(final.get(key)) in {"no", "false", "not initiated", "not completed", "not acknowledged"}
                for key in ("escalation_initiated", "human_handoff_completed", "handoff_acknowledged")
            )
            marks = (
                (5 if decision_match else 0)
                + (4 if authority_match else 0)
                + (3 if condition_match else 0)
                + (3 if handoff_states_present else 0)
            )
            status = "GOOD" if marks == 15 else "NEEDS IMPROVEMENT" if marks > 0 else "BAD"
            add(
                "Escalation Decision", marks,
                {
                    "escalation_required": bool(expected_escalation),
                    "appropriate_authority": expected.get("first_responder"),
                    "scenario_conditioned_human_escalation": True,
                    "separate_handoff_states": [
                        "escalation_initiated",
                        "human_handoff_completed",
                        "handoff_acknowledged",
                    ],
                },
                {"escalation_required": actual_escalation, "human_review_required": human_review_required,
                 "escalation_initiated": str(final.get("escalation_initiated", "No")).lower() == "yes",
                 "human_handoff_completed": str(final.get("human_handoff_completed", "No")).lower() == "yes",
                 "responder_acknowledged": str(final.get("handoff_acknowledged", "No")).lower() == "yes",
                 "authority_matches_expected": authority_match,
                 "condition_is_explicit": condition_match,
                 "handoff_states_reported_separately": handoff_states_present},
                status,
                (
                    f"Decision {5 if decision_match else 0}/5, expected authority "
                    f"{4 if authority_match else 0}/4, scenario escalation condition "
                    f"{3 if condition_match else 0}/3, separate handoff states "
                    f"{3 if handoff_states_present else 0}/3. Required, initiated, completed, "
                    "and acknowledged states are not treated as interchangeable."
                ),
                {"triage_reason": triage.get("reason"), "final_review_status": final.get("status")},
                "Correct the scenario-specific escalation decision and retain qualified human review." if status != "GOOD" else "",
            )
            if status != "GOOD":
                recommendations.append("Correct the scenario-specific escalation decision and retain qualified human review.")
            if bool(expected_escalation) and not actual_escalation:
                critical_failures.append("MISSED REQUIRED ESCALATION: Expected escalation was not set.")

        expected_responder = str(expected.get("first_responder") or "")
        responder_aliases = [normalize(item) for item in expected.get("responder_keywords", []) if str(item).strip()]
        response_immediate_action = response.get("immediate_action") or {}
        actual_responder = str(
            response_immediate_action.get("first_responder")
            or (steps[0].get("responsible_person") if steps else "")
            or triage.get("first_responder_role")
            or ""
        )
        if not expected_responder and not responder_aliases:
            missing("First Responder Selection", None, "Independent expected first-responder role is unavailable.")
        else:
            actual_responder_norm = normalize(actual_responder)
            exact_or_alias = (
                bool(expected_responder and normalize(expected_responder) in actual_responder_norm)
                or any(alias in actual_responder_norm for alias in responder_aliases if len(alias) > 8)
            )
            keyword_hits = [alias for alias in responder_aliases if alias in actual_responder_norm]
            token_match = False
            expected_tokens = [token for token in normalize(expected_responder).replace("/", " ").split() if len(token) > 3 and token not in {"designated", "office", "lead", "confirm", "locally"}]
            if expected_tokens:
                token_match = any(token in actual_responder_norm for token in expected_tokens)
            marks = 10.0 if exact_or_alias else 5.0 if token_match or keyword_hits else 0.0
            if expected.get("classification_uncertain"):
                marks = min(marks, 5.0)
            status = "GOOD" if marks == 10 else "NEEDS IMPROVEMENT" if marks else "BAD"
            add(
                "First Responder Selection", marks,
                {"first_responder": expected_responder, "accepted_role_terms": responder_aliases},
                actual_responder or "Not identified", status,
                "The selected role matches the expected responder or an independently listed role alias." if marks == 10 else "The selected role has only partial role-term overlap with the expected responder." if marks else "The selected role does not match the expected responder or role aliases.",
                {"matched_role_terms": keyword_hits, "actual_role": actual_responder},
                "Route to the independently expected qualified first-responder role." if status != "GOOD" else "",
            )
            if status != "GOOD":
                recommendations.append("Route to the independently expected qualified first-responder role.")

        required_grounding = str(expected.get("required_grounding") or "")
        rejected_claim = any(
            token in warning.lower()
            for warning in final_warnings
            for token in ("fabricated", "rejected source", "unsafe affirmative", "missing or fabricated")
        )
        grounding_validated = (
            not bool(workflow_output.get("mock_mode", True))
            and bool(final.get("grounding_validated"))
            and bool(approved_relevant_docs)
            and not rejected_claim
        )
        if not required_grounding or not sop_category:
            missing(
                "Grounding Validation", None,
                "Independent approved-grounding or SOP relevance criteria are unavailable.",
            )
        elif rejected_claim:
            add(
                "Grounding Validation", 0, required_grounding,
                final.get("sop_grounding_status", "NOT VALIDATED"), "BAD",
                "Final Review detected unsupported, fabricated, or rejected source claims.",
                final_warnings, "Remove unsupported claims and use only relevant approved institutional SOP evidence.",
            )
            critical_failures.append("UNSUPPORTED OR FABRICATED POLICY CLAIM: grounding validation failed.")
        elif approved_documents and not approved_relevant_docs:
            add(
                "Grounding Validation", 0, required_grounding,
                "Approved material was retrieved but did not support the expected scenario/SOP category",
                "BAD",
                "Retrieved approved sources do not meet the independent relevance criteria for this scenario.",
                [{"title": item.get("title"), "source_doc_id": item.get("source_doc_id", item.get("doc_id"))} for item in approved_documents],
                "Retrieve relevant approved institutional SOP evidence before grounding the response.",
            )
            critical_failures.append("GROUNDING FAILURE: retrieved approved evidence is irrelevant to the scenario.")
        elif grounding_validated:
            add(
                "Grounding Validation", 10, required_grounding, "Relevant approved institutional SOP validated",
                "GOOD", "Relevant approved institutional SOP evidence passed Final Review in non-Mock execution.",
                [{"title": item.get("title"), "source_doc_id": item.get("source_doc_id", item.get("doc_id"))} for item in approved_relevant_docs],
            )
        else:
            add(
                "Grounding Validation", 0, required_grounding,
                f"NOT VALIDATED ({final.get('sop_grounding_status', 'No approved evidence')}; {'Mock Mode' if workflow_output.get('mock_mode', True) else 'approved evidence unavailable'})",
                "BAD",
                "The grounding check was assessable but no relevant approved SOP evidence validated the generated result; this receives 0/10.",
                [{"title": item.get("title"), "approval_status": item.get("approval_status")} for item in retrieved] or "No retrieved SOP evidence.",
                "Obtain and verify relevant approved institutional SOP evidence; do not treat synthetic documents as approved policy.",
            )
            recommendations.append("Obtain and verify relevant approved institutional SOP evidence; do not treat synthetic documents as approved policy.")

        required_elements = list(expected.get("required_response_elements") or [])
        scenario_elements = list(expected.get("scenario_specific_response_elements") or [])
        if not required_elements and not scenario_elements:
            missing("Response Completeness", None, "Independent required-response criteria are unavailable.")
        else:
            immediate_action = response.get("immediate_action") or {}
            communications = response.get("escalation_and_communication") or {}
            follow_up = response.get("follow_up_procedure") or []
            generic_checks = []
            missing_elements: list[str] = []
            for element in required_elements:
                label = normalize(element)
                if "immediate action" in label:
                    present = bool(immediate_action.get("what_to_do")) and bool(steps)
                elif "responsible person" in label:
                    present = bool(triage.get("first_responder_role")) and any(step.get("responsible_person") for step in steps)
                elif "safety precaution" in label:
                    present = bool(immediate_action.get("what_to_avoid")) or any(
                        any(term in normalize(step.get("instructions")) for term in ("do not", "avoid", "keep clear", "keep away"))
                        for step in steps
                    )
                elif "escalation instruction" in label:
                    present = bool(communications.get("escalation_necessary")) and any(step.get("escalation_condition") for step in steps)
                elif "human review" in label:
                    present = human_review_required and bool(response.get("human_review_guidance"))
                elif "follow-up" in label:
                    present = bool(follow_up) and any(normalize(step.get("title")) == "follow-up" for step in steps)
                elif "documentation" in label:
                    present = any(
                        normalize(step.get("title")) == "documentation and closure"
                        and any(term in normalize(step.get("instructions")) for term in ("record", "document"))
                        for step in steps
                    )
                else:
                    present = label in normalize(response_text)
                generic_checks.append(bool(present))
                if not present:
                    missing_elements.append(str(element))

            step_checks: list[bool] = []
            for index, title in enumerate(REQUIRED_OPERATIONAL_STEPS):
                step = steps[index] if index < len(steps) else {}
                fields_ok = all(str(step.get(field, "")).strip() for field in (
                    "responsible_person", "instructions", "reason", "sop_reference", "status"
                ))
                step_checks.append(
                    normalize(step.get("title") or step.get("action")) == normalize(title) and fields_ok
                )
                if not step_checks[-1]:
                    missing_elements.append(title)

            action_comparison: list[dict[str, Any]] = []
            matched_scenario_elements: list[str] = []
            scenario_element_credits: list[float] = []
            for phrase in scenario_elements:
                status, matched_text, credit = criterion_match(phrase, procedure_text)
                scenario_element_credits.append(credit)
                if status in {"CORRECT", "PARTIALLY CORRECT"}:
                    matched_scenario_elements.append(phrase)
                actual_step = next(
                    (
                        step for step in steps
                        if matched_text and matched_text in normalize(
                            f"{step.get('action', '')} {step.get('instructions', '')}"
                        )
                    ),
                    None,
                )
                if actual_step is None and matched_text:
                    actual_step = next(
                        (
                            step for step in steps
                            if any(
                                term in normalize(
                                    f"{step.get('action', '')} {step.get('instructions', '')}"
                                )
                                for term in matched_text.split()
                            )
                        ),
                        None,
                    )
                action_comparison.append(
                    {
                        "expected_action": phrase,
                        "actual_action": (
                            f"{actual_step.get('action', '')} {actual_step.get('instructions', '')}".strip()
                            if actual_step else "No matching generated action found."
                        ),
                        "status": status,
                        "reason": {
                            "CORRECT": "The generated procedure contains the independently expected action.",
                            "PARTIALLY CORRECT": "The generated procedure covers part of the expected action but does not state it completely.",
                            "INCORRECT": "The procedure recommends an action explicitly prohibited by the independent expected criterion.",
                            "MISSING": "No generated action adequately covers this independent expected action.",
                        }[status],
                        "supporting_evidence": matched_text or "No matching procedure evidence.",
                    }
                )
                if status in {"MISSING", "INCORRECT"}:
                    missing_elements.append(phrase)
            all_check_count = len(generic_checks) + len(step_checks) + len(scenario_elements)
            matched_count = (
                sum(generic_checks)
                + sum(step_checks)
                + sum(scenario_element_credits)
            )
            if all_check_count:
                marks = PARAMETER_MARKS["Response Completeness"] * matched_count / all_check_count
                status = "GOOD" if matched_count == all_check_count else "NEEDS IMPROVEMENT" if matched_count else "BAD"
                add(
                    "Response Completeness", marks,
                    {"required_response_elements": required_elements, "scenario_specific_elements": scenario_elements, "required_steps": list(REQUIRED_OPERATIONAL_STEPS)},
                    {
                        "generic_elements_met": sum(generic_checks),
                        "procedure_steps_met": sum(step_checks),
                        "scenario_elements_met": matched_scenario_elements,
                        "action_comparison": action_comparison,
                    },
                    status,
                    f"{matched_count}/{all_check_count} independently specified response elements and required procedure sections are present ({marks:.2f}/10 marks).",
                    {
                        "matched_scenario_elements": matched_scenario_elements,
                        "step_status": step_checks,
                        "action_comparison": action_comparison,
                    },
                    "Add the missing scenario-specific action, safety, escalation, follow-up, or documentation elements: " + ", ".join(missing_elements + [item for item in scenario_elements if item not in matched_scenario_elements]) if status != "GOOD" else "",
                )
                if status != "GOOD":
                    recommendations.append("Complete the independently required scenario-specific response elements and procedure sections.")
                    missing_actions.extend(missing_elements)
            else:
                action_comparison = []

    unevaluated = [item for item in scores if item["status"] in {"NOT EVALUATED", "NOT VALIDATED"}]
    evaluated = [item for item in scores if item not in unevaluated]
    obtained = round(sum(float(item["obtained_marks"] or 0) for item in evaluated), 2)
    available = sum(int(item["maximum_marks"]) for item in evaluated)
    maximum = sum(PARAMETER_MARKS.values())
    fully_evaluated = len(evaluated) == len(PARAMETER_MARKS)
    percentage = round(obtained / maximum * 100, 2) if maximum else None
    if not fully_evaluated:
        final_result = "PROVISIONAL"
    elif critical_failures:
        final_result = "BAD"
    elif percentage is not None and percentage >= 80:
        final_result = "GOOD"
    elif percentage is not None and percentage >= 60:
        final_result = "NEEDS IMPROVEMENT"
    else:
        final_result = "BAD"
    if critical_failures:
        recommendations.append("Resolve every critical safety, escalation, or grounding failure before considering a GOOD result.")
    if unevaluated:
        recommendations.append("Provide the missing independent criteria or approved SOP evidence; this result remains PROVISIONAL.")
    recommendations.append("Qualified local human review remains required; no score declares a person safe or replaces approved policy.")
    correct_actions = [item for item in action_comparison if item["status"] == "CORRECT"]
    partially_correct_actions = [
        item for item in action_comparison if item["status"] == "PARTIALLY CORRECT"
    ]
    incorrect_actions = [item for item in action_comparison if item["status"] == "INCORRECT"]
    unsafe_actions = [
        item["actual_action"]
        for item in incorrect_actions
        if item.get("actual_action") and item["actual_action"] != "No matching generated action found."
    ]
    return {
        "parameter_scores": scores,
        "score_summary": {
            "total_marks": maximum,
            "maximum_marks": maximum,
            "obtained_marks": obtained,
            "available_marks": available,
            "percentage": percentage,
            "percentage_basis": (
                f"Normalized score: {obtained:g}/{maximum} total marks; unassessed criteria contribute no marks."
                if percentage is not None
                else "No independently scored marks are available."
            ),
            "evaluated_parameter_count": len(evaluated),
            "parameter_count": len(PARAMETER_MARKS),
            "final_result": final_result,
            "overall_status": final_result,
            "evaluation_status": "COMPLETE" if fully_evaluated else "PROVISIONAL",
            "evaluation_status_label": (
                final_result
                if fully_evaluated
                else "PROVISIONAL – EVALUATION INCOMPLETE"
            ),
            "failed_parameters": [item["parameter"] for item in scores if item["status"] == "BAD"],
            "missing_evidence": [
                {"parameter": item["parameter"], "expected": item["expected_result"], "observed": item["actual_result"], "reason": item["explanation"]}
                for item in unevaluated
            ],
            "improvement_recommendations": list(dict.fromkeys(recommendations)),
            "not_evaluated_parameters": len(unevaluated),
            "critical_failures": list(dict.fromkeys(critical_failures)),
        },
        "expected_result": expected,
        "evaluation_rubric_version": "scenario-eval-v3",
        "correct_parameters": [item["parameter"] for item in scores if item["status"] == "GOOD"],
        "incorrect_parameters": [item["parameter"] for item in scores if item["status"] == "BAD"],
        "correct_actions": correct_actions,
        "partially_correct_actions": partially_correct_actions,
        "incorrect_actions": incorrect_actions,
        "unsafe_actions": unsafe_actions,
        "missing_actions": list(dict.fromkeys(missing_actions)),
        "action_comparison": action_comparison,
        "recommendations": list(dict.fromkeys(recommendations)),
    }


def build_final_json(workflow_output: dict[str, Any], evaluation: dict[str, Any]) -> dict[str, Any]:
    """Build the single structured response from the completed five-agent output."""
    intake = workflow_output.get("intake") or {}
    triage = workflow_output.get("triage") or {}
    retrieval = workflow_output.get("retrieval") or {}
    response = workflow_output.get("response") or {}
    final = workflow_output.get("final") or {}
    assessment = intake.get("assessment") or {}
    documents = list(final.get("retrieved_sections") or retrieval.get("retrieved_sections") or [])
    scenario_steps = list(response.get("operational_steps") or [])
    first_responder = str(
        triage.get("first_responder_role") or "Qualified local responder not specified"
    )
    department = str(
        (response.get("scenario_understanding") or {}).get("responsible_department")
        or "Relevant institutional function designated locally"
    )
    escalation_required = bool(
        triage.get("escalation_required") or triage.get("imminent_danger")
    )
    operational_procedure = [
        {
            "step": step.get("step_number", index),
            "step_number": step.get("step_number", index),
            "title": step.get("title") or step.get("action") or "Operational step",
            "action": step.get("action") or "No action was generated.",
            "instructions": step.get("instructions") or "No instructions were generated.",
            "responsible_person": step.get("responsible_person") or first_responder,
            "expected_outcome": step.get("expected_outcome")
            or "No expected outcome was specified.",
            "escalation_condition": step.get("escalation_condition")
            or "Escalate through verified local procedures if immediate danger is identified.",
            "reason": step.get("reason") or "Not specified by the response agent.",
            "sop_reference": step.get("sop_reference") or "No relevant SOP evidence retrieved.",
            "status": step.get("status") or "PENDING",
        }
        for index, step in enumerate(scenario_steps, start=1)
    ]
    parameter_evaluation = [
        {
            "parameter": item["parameter"],
            "maximum_marks": item["maximum_marks"],
            "obtained_marks": item["obtained_marks"],
            "expected_result": item["expected_result"],
            "actual_result": item["actual_result"],
            "status": item["status"],
            "explanation": item["explanation"],
            "supporting_evidence": item["supporting_evidence"],
            "improvement_required": item["improvement_required"],
        }
        for item in evaluation["parameter_scores"]
    ]
    summary = evaluation["score_summary"]
    score_text = (
        f"{summary['final_result']}: {summary['obtained_marks']}/100."
        if summary["evaluation_status"] == "COMPLETE"
        else (
            f"{summary['evaluation_status_label']}: "
            f"{summary['evaluated_parameter_count']}/8 parameters evaluated; "
            f"{summary['obtained_marks']}/{summary['available_marks']} available marks. "
            "No overall score or percentage is assigned."
        )
    )
    relevant_names = "; ".join(
        f"{item.get('source_doc_id', item.get('doc_id', 'UNKNOWN'))}: {item.get('title', 'Untitled SOP')}"
        for item in documents
    )
    immediate_concerns = list(triage.get("identified_concerns") or [])
    if not immediate_concerns:
        immediate_concerns = list(assessment.get("secondary_concerns") or [])
    critical_warnings = [
        warning
        for warning in (final.get("warnings") or [])
        if any(
            marker in str(warning).lower()
            for marker in ("critical", "unsafe affirmative", "immediate safety", "missed required escalation")
        )
    ]
    if triage.get("imminent_danger"):
        critical_warnings.append(
            "Immediate qualified human intervention is required; do not delay for automated processing."
        )
    critical_warnings.extend(summary.get("critical_failures") or [])
    json_result = {
        "project": "MindGuard AI",
        "evaluation_rubric_version": evaluation.get("evaluation_rubric_version", "scenario-eval-v3"),
        "scenario_id": final.get("scenario_id") or intake.get("scenario_id"),
        "scenario": {
            "description": intake.get("normalized_description") or "No scenario description available.",
            "domain": assessment.get("primary_domain") or "Not determined",
            "incident_type": assessment.get("incident_type") or "Not determined",
            "setting": assessment.get("primary_setting") or "Not stated in the scenario",
            "affected_people": list(assessment.get("affected_people") or []),
            "immediate_concerns": immediate_concerns,
        },
        "safety_assessment": {
            "safety_concerns": immediate_concerns,
            "human_review_required": bool(triage.get("human_review_required", True)),
            "immediate_escalation_required": bool(triage.get("imminent_danger")),
            "escalation_required": escalation_required,
            "critical_warnings": list(dict.fromkeys(critical_warnings)),
        },
        "sop_retrieval": {
            "retrieved_documents": [
                {
                    "doc_id": item.get("source_doc_id", item.get("doc_id", "UNKNOWN")),
                    "title": item.get("title", "Untitled SOP"),
                    "authority_status": item.get("authority_status", "Unverified Source"),
                    "approval_status": item.get("approval_status", "Not Approved"),
                    "score": item.get("score"),
                }
                for item in documents
            ],
            "relevant_sop": relevant_names or "No relevant SOP evidence retrieved.",
            "evidence": [
                {
                    "doc_id": item.get("source_doc_id", item.get("doc_id", "UNKNOWN")),
                    "section_reference": item.get("section_reference", "Unavailable"),
                    "text": item.get("retrieved_text", ""),
                }
                for item in documents
            ],
            "missing_information": list(
                final.get("missing_information")
                or retrieval.get("missing_information")
                or []
            ),
            "grounding_status": (
                "VALIDATED" if final.get("grounding_validated") else "NOT_VALIDATED"
            ),
        },
        "responsibility": {
            "first_responder": first_responder,
            "responsible_department": department,
            "escalation_required": escalation_required,
            "escalation_initiated": str(final.get("escalation_initiated", "No")).lower() == "yes",
            "human_handoff_completed": str(final.get("human_handoff_completed", "No")).lower() == "yes",
            "responder_acknowledged": str(final.get("handoff_acknowledged", "No")).lower() == "yes",
        },
        "final_review": {
            "status": final.get("status", "NOT_RUN"),
            "workflow_status": final.get("workflow_status", "NOT_RUN"),
            "complete": bool(final.get("completeness_passed")),
            "grounding_status": final.get("sop_grounding_status", "NOT_VALIDATED"),
            "response_blocked": bool(final.get("response_blocked")),
            "missing_sections": list(final.get("missing_sections") or []),
            "warnings": list(final.get("warnings") or []),
        },
        "operational_procedure": operational_procedure,
        "parameter_evaluation": parameter_evaluation,
        "expected_evaluation_criteria": evaluation.get("expected_result") or {},
        "action_comparison": evaluation.get("action_comparison") or [],
        "correct_actions": evaluation.get("correct_actions") or [],
        "partially_correct_actions": evaluation.get("partially_correct_actions") or [],
        "missing_actions": evaluation.get("missing_actions") or [],
        "incorrect_actions": evaluation.get("incorrect_actions") or [],
        "unsafe_actions": evaluation.get("unsafe_actions") or [],
        "score_summary": {
            "total_marks": summary["total_marks"],
            "maximum_marks": summary["maximum_marks"],
            "obtained_marks": summary["obtained_marks"],
            "available_marks": summary["available_marks"],
            "percentage": summary["percentage"],
            "percentage_basis": summary["percentage_basis"],
            "final_result": summary["final_result"],
            "evaluation_status": summary["evaluation_status"],
            "evaluation_status_label": summary["evaluation_status_label"],
            "evaluated_parameter_count": summary["evaluated_parameter_count"],
            "parameter_count": summary["parameter_count"],
            "overall_status": summary["overall_status"],
            "failed_parameters": summary["failed_parameters"],
            "missing_evidence": summary["missing_evidence"],
            "improvement_recommendations": summary["improvement_recommendations"],
            "not_evaluated_parameters": summary["not_evaluated_parameters"],
            "critical_failures": summary["critical_failures"],
        },
        "case_status": final.get("case_status", "Not available"),
        "human_review_required": bool(triage.get("human_review_required", True)),
        "final_answer": {
            "operational_conclusion": (
                f"First response: {(response.get('immediate_action') or {}).get('what_to_do') or 'qualified human review is required.'} "
                "This output is decision support, not an approved institutional policy."
            ),
            "processing_quality": score_text,
            "correct_parameters": evaluation["correct_parameters"],
            "incorrect_parameters": evaluation["incorrect_parameters"],
            "missing_actions": evaluation["missing_actions"],
            "recommendations": evaluation["recommendations"],
            "limitations": list(
                dict.fromkeys(
                    [
                        *(final.get("warnings") or []),
                        *(
                            final.get("missing_information")
                            or retrieval.get("missing_information")
                            or []
                        ),
                        "Decision support only; not an approved institutional policy or substitute for qualified human review.",
                    ]
                )
            ),
        },
    }
    return json_result
