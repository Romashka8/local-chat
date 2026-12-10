from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)


def utc_now() -> datetime:
    """Return an aware UTC timestamp suitable for persisted snapshots."""
    return datetime.now(timezone.utc)


class PlanStatus(str, Enum):
    DRAFT = "draft"
    AWAITING_APPROVAL = "awaiting_approval"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


class EvidenceMode(str, Enum):
    """Minimum independently observable evidence required for a step."""

    REASONING = "reasoning"
    TOOL = "tool"
    ARTIFACT = "artifact"


class StrictPlanModel(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )


class PlannerStepDraft(StrictPlanModel):
    """A planner-authored step. Its UUID survives publication and revisions."""

    id: UUID = Field(default_factory=uuid4)
    title: str = Field(min_length=1, max_length=300)
    description: str = Field(default="", max_length=20_000)
    completion_criteria: str = Field(min_length=1, max_length=20_000)
    evidence_mode: EvidenceMode = EvidenceMode.REASONING
    required_tools: list[str] = Field(default_factory=list, max_length=20)
    expected_artifacts: list[str] = Field(default_factory=list, max_length=20)
    depends_on: list[UUID] = Field(default_factory=list)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("title", "description", "completion_criteria")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip() and value:
            raise ValueError("text fields cannot contain only whitespace")
        return value

    @model_validator(mode="after")
    def validate_dependencies(self) -> PlannerStepDraft:
        if self.id in self.depends_on:
            raise ValueError("a step cannot depend on itself")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError("step dependencies must be unique")
        if len(set(self.required_tools)) != len(self.required_tools):
            raise ValueError("required tools must be unique")
        if len(set(self.expected_artifacts)) != len(self.expected_artifacts):
            raise ValueError("expected artifacts must be unique")
        if self.evidence_mode is EvidenceMode.TOOL and not self.required_tools:
            raise ValueError("tool evidence requires at least one required tool")
        if self.evidence_mode is EvidenceMode.ARTIFACT and not self.expected_artifacts:
            raise ValueError("artifact evidence requires an expected artifact pattern")
        return self


class PlannerDraft(StrictPlanModel):
    title: str = Field(min_length=1, max_length=300)
    objective: str = Field(min_length=1, max_length=20_000)
    steps: list[PlannerStepDraft] = Field(min_length=1)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("title", "objective")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("title and objective cannot be blank")
        return value

    @model_validator(mode="after")
    def validate_step_graph(self) -> PlannerDraft:
        _validate_step_graph(self.steps)
        return self


class EvidenceRecord(StrictPlanModel):
    id: UUID = Field(default_factory=uuid4)
    kind: str = Field(min_length=1, max_length=100)
    content: str = Field(min_length=1, max_length=100_000)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("kind", "content")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("evidence fields cannot be blank")
        return value


class PlanStepSnapshot(StrictPlanModel):
    id: UUID
    position: int = Field(ge=0)
    title: str = Field(min_length=1, max_length=300)
    description: str = Field(default="", max_length=20_000)
    completion_criteria: str = Field(min_length=1, max_length=20_000)
    evidence_mode: EvidenceMode = EvidenceMode.REASONING
    required_tools: list[str] = Field(default_factory=list, max_length=20)
    expected_artifacts: list[str] = Field(default_factory=list, max_length=20)
    depends_on: list[UUID] = Field(default_factory=list)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    status: StepStatus = StepStatus.PENDING
    execution_thread_id: str | None = Field(default=None, min_length=1)
    response: str | None = Field(default=None, max_length=200_000)
    error: str | None = Field(default=None, max_length=100_000)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @property
    def step_id(self) -> UUID:
        return self.id

    @property
    def result(self) -> str | None:
        return self.response

    @model_validator(mode="after")
    def validate_evidence(self) -> PlanStepSnapshot:
        evidence_ids = [record.id for record in self.evidence]
        if len(set(evidence_ids)) != len(evidence_ids):
            raise ValueError("evidence ids must be unique within a step")
        return self


class PlanSnapshot(StrictPlanModel):
    id: UUID
    user_id: str = Field(min_length=1, max_length=500)
    chat_id: str = Field(min_length=1, max_length=500)
    agent_id: str = Field(min_length=1, max_length=500)
    status: PlanStatus
    revision: int = Field(ge=1)
    version: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=300)
    objective: str = Field(min_length=1, max_length=20_000)
    steps: list[PlanStepSnapshot] = Field(min_length=1)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    final_response: str | None = Field(default=None, max_length=200_000)
    error: str | None = Field(default=None, max_length=100_000)
    created_at: datetime
    updated_at: datetime
    approved_at: datetime | None = None
    completed_at: datetime | None = None

    @property
    def plan_id(self) -> UUID:
        return self.id

    @model_validator(mode="after")
    def validate_steps(self) -> PlanSnapshot:
        _validate_step_graph(self.steps)
        positions = [step.position for step in self.steps]
        if sorted(positions) != list(range(len(self.steps))):
            raise ValueError("step positions must be contiguous and unique")
        return self


def _validate_step_graph(steps: list[PlannerStepDraft | PlanStepSnapshot]) -> None:
    ids = [step.id for step in steps]
    if len(set(ids)) != len(ids):
        raise ValueError("step ids must be unique")

    known = set(ids)
    for step in steps:
        unknown = set(step.depends_on) - known
        if unknown:
            raise ValueError(f"step {step.id} has unknown dependencies")

    dependencies = {step.id: step.depends_on for step in steps}
    visiting: set[UUID] = set()
    visited: set[UUID] = set()

    def visit(step_id: UUID) -> None:
        if step_id in visiting:
            raise ValueError("step dependency graph contains a cycle")
        if step_id in visited:
            return
        visiting.add(step_id)
        for dependency_id in dependencies[step_id]:
            visit(dependency_id)
        visiting.remove(step_id)
        visited.add(step_id)

    for step_id in ids:
        visit(step_id)


# Short aliases are convenient at API boundaries while the explicit Planner*
# names make it clear which models may come directly from planner output.
PlanDraft = PlannerDraft
PlanStepDraft = PlannerStepDraft


__all__ = [
    "EvidenceMode",
    "EvidenceRecord",
    "PlanDraft",
    "PlanSnapshot",
    "PlanStatus",
    "PlanStepDraft",
    "PlanStepSnapshot",
    "PlannerDraft",
    "PlannerStepDraft",
    "StepStatus",
    "utc_now",
]
