"""Pydantic output schemas and semantic-consistency invariant checks for UniTrace."""

from __future__ import annotations

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, StrictBool, field_validator


class CoverageVerdict(str, Enum):
    FULL = "FULL"
    PARTIAL = "PARTIAL"
    NONE = "NONE"


class UniTraceRecord(BaseModel):
    """Unified dual-head output mapping Phi(R_i, T_j) -> (L, C, sigma, G, S)."""

    requirement_id: str
    test_id: str
    reasoning_steps: List[str] = Field(
        default_factory=list,
        description="Step-by-step assertion decomposition, mapping, and gap verdict.",
    )
    trace_link: StrictBool
    coverage_verdict: CoverageVerdict
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    identified_gaps: List[str] = Field(default_factory=list)
    recommended_tests: List[str] = Field(default_factory=list)
    evidence_quotes: List[str] = Field(
        default_factory=list,
        description="Verbatim spans from the test artifact justifying trace_link=True.",
    )

    @field_validator("confidence_score", mode="before")
    @classmethod
    def clamp_confidence(cls, v: float) -> float:
        if isinstance(v, (bool, str)) or not isinstance(v, (int, float)):
            raise ValueError("confidence_score must be a numeric float/int, not string or bool")
        val = float(v)
        return max(0.0, min(1.0, val))

    def invariant_ok(self) -> bool:
        """Check Eq. (2): (L=False <=> C=NONE) and (L=True <=> C in {FULL, PARTIAL})."""
        if not self.trace_link:
            return self.coverage_verdict == CoverageVerdict.NONE
        return self.coverage_verdict in (CoverageVerdict.FULL, CoverageVerdict.PARTIAL)


class SuiteCoverageRecord(BaseModel):
    """Suite-level dual-head output evaluating a requirement against all candidate tests jointly."""

    requirement_id: str
    candidate_test_ids: List[str] = Field(default_factory=list)
    linked_test_ids: List[str] = Field(default_factory=list)
    assertion_matrix: List[str] = Field(
        default_factory=list,
        description="Mapping from atomic requirement assertions to covering test IDs or MISSING.",
    )
    suite_coverage_verdict: CoverageVerdict
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    identified_gaps: List[str] = Field(default_factory=list)
    recommended_tests: List[str] = Field(default_factory=list)

    @field_validator("confidence_score", mode="before")
    @classmethod
    def clamp_suite_confidence(cls, v: float) -> float:
        if isinstance(v, (bool, str)) or not isinstance(v, (int, float)):
            raise ValueError("confidence_score must be a numeric float/int, not string or bool")
        val = float(v)
        return max(0.0, min(1.0, val))

    def invariant_ok(self) -> bool:
        """Suite invariant: (linked_test_ids == [] <=> NONE) and linked IDs subset of candidates."""
        if self.candidate_test_ids and not set(self.linked_test_ids).issubset(set(self.candidate_test_ids)):
            return False
        if not self.linked_test_ids:
            return self.suite_coverage_verdict == CoverageVerdict.NONE
        return self.suite_coverage_verdict in (CoverageVerdict.FULL, CoverageVerdict.PARTIAL)


class LinkOnlyRecord(BaseModel):
    """Single-task baseline output for binary trace-link prediction."""

    requirement_id: str
    test_id: str
    reasoning: str = ""
    trace_link: bool
    confidence_score: float = Field(default=0.5, ge=0.0, le=1.0)


class CoverageOnlyRecord(BaseModel):
    """Single-task baseline output for standalone coverage adequacy assessment."""

    requirement_id: str
    test_id: str
    reasoning: str = ""
    coverage_verdict: CoverageVerdict
    identified_gaps: List[str] = Field(default_factory=list)
    confidence_score: float = Field(default=0.5, ge=0.0, le=1.0)


class RequirementArtifact(BaseModel):
    id: str
    title: str = ""
    text: str
    domain: str = ""
    metadata: dict = Field(default_factory=dict)

    def full_text(self) -> str:
        return f"{self.title}\n{self.text}".strip() if self.title else self.text.strip()


class TestArtifact(BaseModel):
    id: str
    title: str = ""
    preconditions: str = ""
    steps: str = ""
    expected: str = ""
    raw_text: str = ""
    metadata: dict = Field(default_factory=dict)

    def full_text(self) -> str:
        structured = [p for p in [self.preconditions, self.steps, self.expected] if p]
        if structured:
            parts = ([self.title] if self.title else []) + structured
            return "\n".join(parts).strip()
        raw = self.raw_text.strip()
        if raw:
            if self.title and self.title.strip() not in raw:
                return f"{self.title.strip()}\n{raw}"
            return raw
        return self.title.strip()
