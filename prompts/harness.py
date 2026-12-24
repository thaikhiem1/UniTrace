"""Modular four-tier additive prompt harness for UniTrace and baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

from engine.schemas import RequirementArtifact, TestArtifact


DOMAIN_CONTEXTS: Dict[str, Dict[str, str]] = {
    "easyclinic": {
        "role_context": (
            "clinical hospital management and medical software V&V (patient records, "
            "ambulatory visits, laboratory analyses, operator authentication)"
        ),
        "taxonomy": (
            "Domain Rules & Glossary (EasyClinic):\n"
            "- UC / Uc* labels reference system Use Cases (e.g., UcValOp = Validate Operator, "
            "UcAnnPre = Cancel Reservation, SIO = Hospital Information System, Anagrafica = Patient/Lab Registry).\n"
            "- Verify actor authorization preconditions, CRUD state persistence, input validation, "
            "and error/cancellation paths."
        ),
    },
    "ebt": {
        "role_context": (
            "event-based requirements and safety/functional verification systems "
            "(event subscription, notification, constraint validation)"
        ),
        "taxonomy": (
            "Domain Rules & Glossary (EBT):\n"
            "- Requirements specify event triggers, subscriber updates, and state propagation.\n"
            "- Check both nominal event flow and boundary/error handling."
        ),
    },
    "libest": {
        "role_context": (
            "RFC 7030 Enrollment over Secure Transport (EST) security protocols, "
            "TLS/PKI certificate lifecycle, and CUnit test suites"
        ),
        "taxonomy": (
            "Domain Rules & Glossary (LibEST):\n"
            "- EST endpoints include /cacerts, /simpleenroll, /simplereenroll, /csrattrs, and /serverkeygen.\n"
            "- CUnit test functions (us*_test*) verify TLS mutual authentication, HTTP Basic/Digest auth, "
            "CSR validation, proxy mode, and error status codes.\n"
            "- Shared crypto/TLS boilerplate in test setup does NOT imply a trace link unless the test "
            "assertions directly verify the requirement's specific protocol behavior."
        ),
    },
    "dronology": {
        "role_context": (
            "safety-critical Unmanned Aerial Vehicle (UAV) flight control and airspace "
            "management aligned with RTCA DO-178C principles"
        ),
        "taxonomy": (
            "Domain Rules & Glossary (Dronology):\n"
            "- GCS = Ground Control Station; SITL = Software-in-the-Loop; FlightRoute/Waypoint, "
            "UAV telemetry, battery/altitude safety bounds, fail-safe hover/RTL (Return-to-Launch).\n"
            "- Strictly check physical tolerance bounds, fail-safe transitions, and timing invariants."
        ),
    },
    "itrust": {
        "role_context": (
            "electronic healthcare record (EHR) systems governed by HIPAA/clinical data integrity and security V&V"
        ),
        "taxonomy": (
            "Domain Rules & Glossary (iTrust):\n"
            "- Roles: LHCP (Licensed Health Care Professional), HCP, Patient, Admin, UAP.\n"
            "- Check role-based access control, audit logging, and clinical workflow preconditions."
        ),
    },
    "general": {
        "role_context": (
            "high-integrity software systems governed by ISO 26262, CENELEC EN 50128, and RTCA DO-178C"
        ),
        "taxonomy": (
            "Domain Rules:\n"
            "- Evaluate against operational constraints, fail-safe modes, boundary limits, and error handling."
        ),
    },
}


@dataclass(frozen=True)
class AblationConfig:
    """Controls which tiers (1..5) of the UniTrace prompt harness are active."""

    tier1_schema: bool = True
    tier2_role: bool = True
    tier3_domain: bool = True
    tier4_cot: bool = True
    tier5_strict_specificity: bool = False

    @property
    def name(self) -> str:
        if self.tier5_strict_specificity:
            return "T1_T5_strict"
        if not self.tier2_role and not self.tier3_domain and not self.tier4_cot:
            return "T1_base"
        if self.tier2_role and not self.tier3_domain and not self.tier4_cot:
            return "T1_T2_role"
        if self.tier2_role and self.tier3_domain and not self.tier4_cot:
            return "T1_T2_T3_domain"
        if self.tier2_role and self.tier3_domain and self.tier4_cot:
            return "T1_T4_full"
        return f"custom_{int(self.tier1_schema)}{int(self.tier2_role)}{int(self.tier3_domain)}{int(self.tier4_cot)}"


def format_artifact_pair(req: RequirementArtifact, test: TestArtifact) -> str:
    test_body = (
        f"Title: {test.title}\n"
        f"Preconditions: {test.preconditions or 'N/A'}\n"
        f"Steps: {test.steps or test.raw_text}\n"
        f"Expected: {test.expected or 'N/A'}"
    )
    if not test.preconditions and not test.steps and not test.expected:
        test_body = test.raw_text
    return (
        "[INPUT ARTIFACT PAIR]\n"
        f"Requirement ID: {req.id}\n"
        f"Requirement Text:\n{req.full_text()}\n\n"
        f"Test Case ID: {test.id}\n"
        f"Test Case Specification:\n{test_body}"
    )


def build_unitrace_prompt(
    req: RequirementArtifact,
    test: TestArtifact,
    domain: str = "general",
    config: AblationConfig = AblationConfig(),
) -> Tuple[str, str]:
    """Assemble (system_prompt, user_prompt) for a given ablation configuration."""
    dom = DOMAIN_CONTEXTS.get(domain.lower(), DOMAIN_CONTEXTS["general"])

    system_parts = []
    if config.tier2_role:
        system_parts.append(
            "You are a Principal Software Quality Assurance and V&V Expert specializing in "
            f"{dom['role_context']}."
        )
    else:
        system_parts.append("You are a software engineering assistant evaluating requirement-to-test pairs.")

    if config.tier3_domain:
        system_parts.append(dom["taxonomy"])

    system_prompt = "\n\n".join(system_parts)

    rules = []
    if config.tier4_cot:
        rules.append(
            "1. Populate \"reasoning_steps\" BEFORE emitting final decisions:\n"
            "   (a) Split the requirement into atomic verifiable assertions (nominal, boundary, error/fault handling).\n"
            "   (b) Map the test case preconditions, steps, and expected outcomes to each atomic assertion.\n"
            "   (c) Determine coverage completeness and enumerate concrete unverified gaps."
        )
    else:
        rules.append(
            '1. Set "reasoning_steps" to a brief summary list (or single concise sentence) explaining your decision.'
        )

    if config.tier5_strict_specificity:
        rules.extend([
            "2. Strict Link & Evidence Rule: Set trace_link = true ONLY IF the Test Case's Steps and Expected/Postconditions directly execute and assert AT LEAST ONE primary behavioral obligation of the Requirement. Shared domain nouns, setup boilerplate, or precondition mentions alone MUST yield trace_link = false.",
            "3. Mandatory Evidence Grounding: Populate evidence_quotes with 1-2 short verbatim phrases copied from the Test Case that prove the link. If no direct verbatim test evidence exists, you MUST set trace_link = false, coverage_verdict = \"NONE\", and evidence_quotes = [].",
            "4. Coverage Rule: NONE if trace_link is false; PARTIAL if it tests nominal behavior but misses boundary, negative, or error checks; FULL only if nominal, boundary, and error assertions are all verified.",
            "5. Consistency Invariant: trace_link == false <=> coverage_verdict == \"NONE\"; trace_link == true <=> coverage_verdict in {\"PARTIAL\", \"FULL\"}.",
            "6. Calibrated Confidence Rubric: Use the full [0.0, 1.0] scale: 0.05-0.30 clear non-link; 0.31-0.55 uncertain/weak overlap; 0.56-0.75 plausible partial match; 0.76-0.95 strong verified match with direct evidence.",
            "7. Output ONLY valid JSON (concise strings, <= 25 words per item) with keys: requirement_id (str), test_id (str), reasoning_steps (list of 3 concise strings), trace_link (bool), coverage_verdict (FULL|PARTIAL|NONE), confidence_score (float 0..1), identified_gaps (list of str), recommended_tests (list of str), evidence_quotes (list of str).",
        ])
    else:
        rules.extend([
            "2. Link rule: Set trace_link = true if the Test Case's Steps and Expected/Postconditions verify AT LEAST ONE primary action of the Requirement; set trace_link = false if it tests a different action (even if mentioned in Preconditions).",
            "3. Coverage rule: NONE if trace_link is false; PARTIAL if it tests nominal behavior but misses boundary, negative, or error checks; FULL only if nominal, boundary, and error assertions are all verified.",
            "4. Consistency Invariant: trace_link == false <=> coverage_verdict == \"NONE\"; trace_link == true <=> coverage_verdict in {\"PARTIAL\", \"FULL\"}.",
            "5. Output ONLY valid JSON (concise strings, <= 25 words per item) with keys: requirement_id (str), test_id (str), reasoning_steps (list of 3 concise strings), trace_link (bool), coverage_verdict (FULL|PARTIAL|NONE), confidence_score (float 0..1), identified_gaps (list of str), recommended_tests (list of str).",
        ])

    icl_block = ""
    if config.tier4_cot:
        icl_block = (
            "\n\n[CONCISE REFERENCE EXAMPLES]\n"
            "Example A (Positive Partial): Req='Users shall reset passwords via email token.' | "
            "Test='Steps: Request reset, submit valid token. Expected: Password updated.' -> "
            '{"requirement_id":"EX1","test_id":"T1","reasoning_steps":["1. Nominal reset + invalid/expired token error checks.","2. Steps verify valid token reset only.","3. Nominal action covered; error path missing -> PARTIAL."],'
            '"trace_link":true,"coverage_verdict":"PARTIAL","confidence_score":0.82,"identified_gaps":["Expired or invalid token rejection not tested"],"recommended_tests":["Test password reset with expired token"],"evidence_quotes":["submit valid token","Password updated"]}\n'
            "Example B (Negative Precondition-Only): Req='Users shall authenticate before viewing invoices.' | "
            "Test='Pre: User is authenticated. Steps: Export invoice to PDF. Expected: PDF downloaded.' -> "
            '{"requirement_id":"EX2","test_id":"T2","reasoning_steps":["1. Requirement governs authentication enforcement.","2. Test only assumes authenticated precondition and tests PDF export.","3. Primary action unrelated -> NONE."],'
            '"trace_link":false,"coverage_verdict":"NONE","confidence_score":0.18,"identified_gaps":[],"recommended_tests":[],"evidence_quotes":[]}'
        )
        if config.tier5_strict_specificity:
            icl_block += (
                "\nExample C (Hard-Negative Lexical Overlap): Req='The event broker shall retry failed subscriber notifications up to 3 times.' | "
                "Test='Steps: Register a new subscriber to topic A. Expected: Subscriber appears in active list.' -> "
                '{"requirement_id":"EX3","test_id":"T3","reasoning_steps":["1. Requirement asserts retry policy on failed notifications.","2. Test shares subscriber/event terms but only checks registration.","3. No retry behavior verified -> NONE."],'
                '"trace_link":false,"coverage_verdict":"NONE","confidence_score":0.12,"identified_gaps":[],"recommended_tests":[],"evidence_quotes":[]}'
            )

    user_prompt = (
        f"{format_artifact_pair(req, test)}\n\n"
        "[EVALUATION RULES]\n" + "\n".join(rules) + icl_block
    )
    return system_prompt, user_prompt


def build_link_only_prompt(
    req: RequirementArtifact, test: TestArtifact, domain: str = "general"
) -> Tuple[str, str]:
    """Single-task LLM baseline: binary trace link prediction only."""
    dom = DOMAIN_CONTEXTS.get(domain.lower(), DOMAIN_CONTEXTS["general"])
    system_prompt = (
        "You are a Principal Software QA Expert specializing in "
        f"{dom['role_context']}.\n\n{dom['taxonomy']}"
    )
    user_prompt = (
        f"{format_artifact_pair(req, test)}\n\n"
        "[TASK]\n"
        "Determine whether the Test Case verifies or traces to the Requirement.\n"
        "Output ONLY valid JSON:\n"
        "{\n"
        f'  "requirement_id": "{req.id}",\n'
        f'  "test_id": "{test.id}",\n'
        '  "reasoning": "<concise rationale>",\n'
        '  "trace_link": <boolean: true or false>,\n'
        '  "confidence_score": <float between 0.0 and 1.0>\n'
        "}"
    )
    return system_prompt, user_prompt


def build_coverage_only_prompt(
    req: RequirementArtifact, test: TestArtifact, domain: str = "general"
) -> Tuple[str, str]:
    """Single-task LLM baseline: standalone test coverage adequacy verdict only."""
    dom = DOMAIN_CONTEXTS.get(domain.lower(), DOMAIN_CONTEXTS["general"])
    system_prompt = (
        "You are a Principal Software QA Expert specializing in "
        f"{dom['role_context']}.\n\n{dom['taxonomy']}"
    )
    user_prompt = (
        f"{format_artifact_pair(req, test)}\n\n"
        "[TASK]\n"
        "Assess how completely the Test Case covers the Requirement's behavioral assertions.\n"
        "Classify coverage_verdict as FULL, PARTIAL, or NONE, and list identified_gaps.\n"
        "Output ONLY valid JSON:\n"
        "{\n"
        f'  "requirement_id": "{req.id}",\n'
        f'  "test_id": "{test.id}",\n'
        '  "reasoning": "<concise rationale>",\n'
        '  "coverage_verdict": "<NONE | PARTIAL | FULL>",\n'
        '  "identified_gaps": ["<missing assertion or empty list>"],\n'
        '  "confidence_score": <float between 0.0 and 1.0>\n'
        "}"
    )
    return system_prompt, user_prompt


def format_requirement_suite(
    req: RequirementArtifact, tests: Sequence[TestArtifact], max_chars_per_test: int = 900
) -> str:
    """Format a requirement alongside its full candidate/linked test suite."""
    blocks = [
        "[REQUIREMENT]",
        f"Requirement ID: {req.id}",
        f"Requirement Text:\n{req.full_text()}",
        "",
        f"[CANDIDATE TEST SUITE ({len(tests)} tests)]",
    ]
    for idx, t in enumerate(tests, 1):
        body = t.full_text()
        if len(body) > max_chars_per_test:
            body = body[:max_chars_per_test] + " ... [truncated]"
        blocks.append(f"--- Test {idx} | ID: {t.id} ---\n{body}")
    return "\n".join(blocks)


def build_suite_coverage_prompt(
    req: RequirementArtifact,
    tests: Sequence[TestArtifact],
    domain: str = "general",
) -> Tuple[str, str]:
    """Assemble prompt for joint suite-level traceability and coverage assessment."""
    dom = DOMAIN_CONTEXTS.get(domain.lower(), DOMAIN_CONTEXTS["general"])
    system_prompt = (
        "You are a Principal Software Quality Assurance and V&V Expert specializing in "
        f"{dom['role_context']}.\n\n{dom['taxonomy']}"
    )
    cand_ids = [t.id for t in tests]
    rules = [
        "1. Decompose the Requirement into atomic verifiable assertions (nominal, boundary, error/fault handling).",
        "2. Inspect ALL candidate test cases jointly. Identify ONLY the subset of test IDs that directly verify at least one primary assertion (ignore setup/precondition-only or vocabulary-only overlap).",
        "3. Build assertion_matrix listing each atomic assertion and which test ID(s) cover it, or MISSING if uncovered across the entire suite.",
        "4. Determine suite_coverage_verdict across the COMBINED linked tests: NONE if linked_test_ids is empty; FULL if the linked tests collectively verify all nominal, boundary, and error assertions (even if no single test covers all assertions alone); PARTIAL otherwise.",
        "5. Consistency Invariant: linked_test_ids == [] <=> suite_coverage_verdict == \"NONE\"; non-empty linked_test_ids <=> suite_coverage_verdict in {\"PARTIAL\", \"FULL\"}.",
        f"6. Every ID in linked_test_ids MUST be chosen from candidate_test_ids = {cand_ids}.",
        "7. Output ONLY valid JSON with keys: requirement_id (str), candidate_test_ids (list of str), linked_test_ids (list of str), assertion_matrix (list of str), suite_coverage_verdict (FULL|PARTIAL|NONE), confidence_score (float 0..1), identified_gaps (list of str), recommended_tests (list of str).",
    ]
    user_prompt = (
        f"{format_requirement_suite(req, tests)}\n\n"
        "[SUITE-LEVEL EVALUATION RULES]\n" + "\n".join(rules)
    )
    return system_prompt, user_prompt
