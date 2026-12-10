from __future__ import annotations

import asyncio
import fnmatch
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from time import monotonic
from typing import Any, Protocol
from uuid import UUID, uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from .agent_registry import ToolDescriptor
from .plan_models import (
    EvidenceMode,
    EvidenceRecord,
    PlanSnapshot,
    PlanStatus,
    PlannerDraft,
    PlannerStepDraft,
    StepStatus,
)
from .plan_store import InvalidTransitionError
from .runtime import ChatBinding, ToolObservation


StateUpdate = Callable[[PlanSnapshot], Awaitable[None] | None]


class PlanServiceError(RuntimeError):
    """Base error raised at the planning service boundary."""


class PlanCapabilityError(PlanServiceError):
    pass


class PlanValidationError(PlanServiceError):
    pass


class PlanExecutionCancelled(PlanServiceError):
    pass


class PlanExecutionTimeout(PlanServiceError):
    pass


class ToolCallBudgetExceeded(PlanServiceError):
    pass


class _Registry(Protocol):
    def supports_plan_mode(self, agent_id: str) -> bool: ...
    def tool_descriptors(self, agent_id: str) -> Sequence[ToolDescriptor]: ...
    def system_prompt(self, agent_id: str) -> str: ...
    def create_model(self, agent_id: str, *, temperature: float | None = None) -> Any: ...


class _Runtime(Protocol):
    async def recent_context(self, binding: ChatBinding, *, limit: int = 12, max_chars: int = 12_000) -> str: ...
    async def run(
        self,
        binding: ChatBinding,
        text: str,
        *,
        selected_tool: str | None = None,
        temperature: float | None = None,
        on_tool_result: Callable[[ToolObservation], Awaitable[None]] | None = None,
        record_history: bool = True,
    ) -> str: ...


class _ArtifactStore(Protocol):
    async def list_artifacts(self, chat_id: str) -> Sequence[Any]: ...


class _PlanStore(Protocol):
    async def create_draft(self, *, draft: PlannerDraft, **owner: str) -> PlanSnapshot: ...
    async def publish_plan(self, plan_id: UUID | str, **owner: str) -> PlanSnapshot: ...
    async def approve_plan(self, plan_id: UUID | str, **owner: str) -> PlanSnapshot: ...
    async def get_plan(self, plan_id: UUID | str, **owner: str) -> PlanSnapshot: ...
    async def revise_plan(
        self, plan_id: UUID | str, *, draft: PlannerDraft, **owner: str
    ) -> PlanSnapshot: ...
    async def claim_step(
        self, plan_id: UUID | str, step_id: UUID | str, *, execution_thread_id: str,
        **owner: str,
    ) -> PlanSnapshot: ...
    async def record_evidence(
        self, plan_id: UUID | str, step_id: UUID | str, *, evidence: EvidenceRecord,
        **owner: str,
    ) -> PlanSnapshot: ...
    async def complete_step(
        self, plan_id: UUID | str, step_id: UUID | str, *, response: str,
        **owner: str,
    ) -> PlanSnapshot: ...
    async def fail_step(
        self, plan_id: UUID | str, step_id: UUID | str, *, error: str,
        response: str | None = None, **owner: str,
    ) -> PlanSnapshot: ...
    async def block_step(
        self, plan_id: UUID | str, step_id: UUID | str, *, error: str,
        **owner: str,
    ) -> PlanSnapshot: ...
    async def finalize_plan(
        self, plan_id: UUID | str, *, final_response: str | None = None,
        **owner: str,
    ) -> PlanSnapshot: ...
    async def cancel_plan(
        self, plan_id: UUID | str, *, reason: str | None = None, **owner: str
    ) -> PlanSnapshot: ...


class ReasoningEvaluation(BaseModel):
    """Small structured verdict used only when reasoning evaluation is enabled."""

    model_config = ConfigDict(extra="forbid")
    complete: bool
    explanation: str = Field(min_length=1, max_length=10_000)


class _PlannerStepOutput(BaseModel):
    """Tolerant LLM schema converted into strict persisted domain models."""

    model_config = ConfigDict(extra="forbid")
    id: str | None = None
    title: str = Field(min_length=1, max_length=300)
    description: str = Field(default="", max_length=20_000)
    completion_criteria: str = Field(min_length=1, max_length=20_000)
    evidence_mode: EvidenceMode = EvidenceMode.REASONING
    required_tools: list[str] = Field(default_factory=list, max_length=20)
    expected_artifacts: list[str] = Field(default_factory=list, max_length=20)
    depends_on: list[str] = Field(default_factory=list)


class _PlannerOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=300)
    objective: str = Field(min_length=1, max_length=20_000)
    steps: list[_PlannerStepOutput] = Field(min_length=1)


class _EvidenceChoiceOutput(BaseModel):
    """Independent evidence classification keeps planning actionable on small LLMs."""

    model_config = ConfigDict(extra="forbid")
    step_number: int = Field(ge=1)
    evidence_mode: EvidenceMode
    required_tools: list[str] = Field(default_factory=list, max_length=20)
    expected_artifacts: list[str] = Field(default_factory=list, max_length=20)


class _EvidencePlanOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    steps: list[_EvidenceChoiceOutput] = Field(min_length=1)


class _RequiredToolOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    required_tools: list[str] = Field(min_length=1, max_length=20)
    expected_artifacts: list[str] = Field(default_factory=list, max_length=20)


@dataclass(frozen=True, slots=True)
class PlanServiceLimits:
    max_steps: int = 12
    max_tool_calls_per_step: int = 20
    wall_timeout_seconds: float = 300.0

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be positive")
        if self.max_tool_calls_per_step < 0:
            raise ValueError("max_tool_calls_per_step must not be negative")
        if self.wall_timeout_seconds <= 0:
            raise ValueError("wall_timeout_seconds must be positive")


class PlanService:
    """Create, revise, approve, and execute plans for any capable agent.

    The service deliberately owns orchestration, while persistence, agent execution,
    models, and artifact discovery are injected. This keeps the evidence gates
    deterministic and makes the class usable without a live model in tests.
    """

    def __init__(
        self,
        registry: _Registry,
        runtime: _Runtime,
        store: _PlanStore,
        *,
        artifacts: _ArtifactStore | None = None,
        limits: PlanServiceLimits | None = None,
        max_steps: int | None = None,
        max_tool_calls_per_step: int | None = None,
        wall_timeout_seconds: float | None = None,
        evaluate_reasoning: bool = False,
    ) -> None:
        base = limits or PlanServiceLimits()
        self._limits = PlanServiceLimits(
            max_steps=max_steps if max_steps is not None else base.max_steps,
            max_tool_calls_per_step=(
                max_tool_calls_per_step
                if max_tool_calls_per_step is not None
                else base.max_tool_calls_per_step
            ),
            wall_timeout_seconds=(
                wall_timeout_seconds
                if wall_timeout_seconds is not None
                else base.wall_timeout_seconds
            ),
        )
        self._registry = registry
        self._runtime = runtime
        self._store = store
        self._artifacts = artifacts
        self._evaluate_reasoning = evaluate_reasoning
        self._cancel_events: dict[UUID, asyncio.Event] = {}

    async def create_plan(
        self,
        binding: ChatBinding,
        objective: str,
        *,
        selected_tool: str | None = None,
        on_state_update: StateUpdate | None = None,
    ) -> PlanSnapshot:
        self._require_capability(binding.agent_id)
        if not objective.strip():
            raise ValueError("цель плана не может быть пустой")
        context = await self._runtime.recent_context(binding)
        draft = await self._generate_draft(
            binding,
            request=objective,
            context=context,
            previous=None,
            selected_tool=selected_tool,
        )
        self._validate_draft(binding.agent_id, draft, selected_tool=selected_tool)
        plan = await self._store.create_draft(
            user_id=binding.user_id,
            chat_id=binding.chat_id,
            agent_id=binding.agent_id,
            draft=draft,
        )
        await self._notify(on_state_update, plan)
        plan = await self._store.publish_plan(plan.id, **self._owner(binding))
        await self._notify(on_state_update, plan)
        return plan

    async def revise_plan(
        self,
        binding: ChatBinding,
        plan_id: UUID | str,
        revision_request: str,
        *,
        selected_tool: str | None = None,
        on_state_update: StateUpdate | None = None,
    ) -> PlanSnapshot:
        self._require_capability(binding.agent_id)
        if not revision_request.strip():
            raise ValueError("описание изменений не может быть пустым")
        current = await self._store.get_plan(plan_id, **self._owner(binding))
        context = await self._runtime.recent_context(binding)
        draft = await self._generate_draft(
            binding,
            request=revision_request,
            context=context,
            previous=current,
            selected_tool=selected_tool,
        )
        self._validate_draft(binding.agent_id, draft, selected_tool=selected_tool)
        revised = await self._store.revise_plan(
            current.id, draft=draft, **self._owner(binding)
        )
        await self._notify(on_state_update, revised)
        published = await self._store.publish_plan(revised.id, **self._owner(binding))
        await self._notify(on_state_update, published)
        return published

    async def approve_and_execute(
        self,
        binding: ChatBinding,
        plan_id: UUID | str,
        *,
        selected_tool: str | None = None,
        temperature: float | None = None,
        on_state_update: StateUpdate | None = None,
    ) -> PlanSnapshot:
        self._require_capability(binding.agent_id)
        plan = await self._store.get_plan(plan_id, **self._owner(binding))
        self._validate_snapshot(binding.agent_id, plan, selected_tool=selected_tool)
        plan = await self._store.approve_plan(plan.id, **self._owner(binding))
        await self._notify(on_state_update, plan)

        cancel_event = self._cancel_events.setdefault(plan.id, asyncio.Event())
        deadline = monotonic() + self._limits.wall_timeout_seconds
        try:
            for original_step in plan.steps:
                if cancel_event.is_set():
                    raise PlanExecutionCancelled("выполнение плана отменено")
                plan = await self._store.get_plan(plan.id, **self._owner(binding))
                step = next(item for item in plan.steps if item.id == original_step.id)
                if step.status is not StepStatus.PENDING:
                    continue
                by_id = {item.id: item for item in plan.steps}
                bad_dependencies = [
                    by_id[item]
                    for item in step.depends_on
                    if by_id[item].status is not StepStatus.COMPLETED
                ]
                if bad_dependencies:
                    reason = "шаг заблокирован из-за невыполненной зависимости: " + ", ".join(
                        dependency.title for dependency in bad_dependencies
                    )
                    plan = await self._store.block_step(
                        plan.id, step.id, error=reason, **self._owner(binding)
                    )
                    await self._notify(on_state_update, plan)
                    continue
                await self._execute_step(
                    binding,
                    plan,
                    step,
                    cancel_event=cancel_event,
                    deadline=deadline,
                    selected_tool=selected_tool,
                    temperature=temperature,
                    on_state_update=on_state_update,
                )

            if cancel_event.is_set():
                raise PlanExecutionCancelled("выполнение плана отменено")
            plan = await self._store.get_plan(plan.id, **self._owner(binding))
            if plan.status is PlanStatus.CANCELLED:
                return plan
            final_response = self._honest_final_response(plan)
            plan = await self._store.finalize_plan(
                plan.id,
                final_response=final_response,
                **self._owner(binding),
            )
            await self._notify(on_state_update, plan)
            return plan
        except PlanExecutionCancelled:
            current = await self._store.get_plan(plan.id, **self._owner(binding))
            return await self._persist_cancellation(
                binding,
                current,
                reason="выполнение плана отменено",
                on_state_update=on_state_update,
            )
        except (TimeoutError, PlanExecutionTimeout):
            return await self._abort_running_plan(
                binding,
                plan.id,
                "превышено допустимое время выполнения плана",
                on_state_update,
            )
        except asyncio.CancelledError:
            current = await self._store.get_plan(plan.id, **self._owner(binding))
            await self._persist_cancellation(
                binding,
                current,
                reason="задача выполнения отменена",
                on_state_update=on_state_update,
            )
            raise
        finally:
            self._cancel_events.pop(plan.id, None)

    async def cancel_plan(
        self,
        binding: ChatBinding,
        plan_id: UUID | str,
        *,
        reason: str = "отменено пользователем",
        on_state_update: StateUpdate | None = None,
    ) -> PlanSnapshot:
        self._require_capability(binding.agent_id)
        plan = await self._store.get_plan(plan_id, **self._owner(binding))
        event = self._cancel_events.get(plan.id)
        if event is not None:
            event.set()
        return await self._persist_cancellation(
            binding,
            plan,
            reason=reason,
            on_state_update=on_state_update,
        )

    # Friendly aliases for API/UI callers.
    create = create_plan
    revise = revise_plan
    approve = approve_and_execute
    approve_plan = approve_and_execute
    execute = approve_and_execute
    execute_plan = approve_and_execute
    request_revision = revise_plan
    cancel = cancel_plan

    async def _generate_draft(
        self,
        binding: ChatBinding,
        *,
        request: str,
        context: str,
        previous: PlanSnapshot | None,
        selected_tool: str | None,
    ) -> PlannerDraft:
        descriptors = self._available_descriptors(binding.agent_id, selected_tool)
        tool_text = "\n".join(
            f"- {item.name}: {item.description}" for item in descriptors
        ) or "- No tools are available."
        previous_text = (
            previous.model_dump_json(indent=2) if previous is not None else "None"
        )
        system = (
            f"{self._registry.system_prompt(binding.agent_id)}\n\n"
            "You are also a strict execution planner. Return only the requested "
            "structured plan. Give each step a stable short id such as 'step-1' "
            "and reference those ids in depends_on. Reuse UUID ids from the previous "
            "plan for preserved steps. A step must never depend on itself; the first "
            "step normally has an empty depends_on list. Build an acyclic, executable "
            "plan. Any step that reads, searches, inspects, calculates, writes, or "
            "generates external data MUST use evidence_mode 'tool' or 'artifact' and "
            "name the exact available tools. Use 'reasoning' only to synthesize from "
            "already completed dependencies without any external action. Evidence "
            "mode 'tool' requires successful real tool output; mode 'artifact' "
            "requires a newly observed artifact; use 'reasoning' only when no "
            "external action is needed. required_tools must use only the tool names "
            "listed below. Write every user-facing field (plan title, objective, step titles, "
            "descriptions, and completion criteria) in the language of the latest "
            "user request. For a Russian request, use natural Russian and do not "
            "turn internal English tool names into user-facing step titles. "
            f"The plan may contain at most {self._limits.max_steps} steps.\n"
            f"Available tools:\n{tool_text}"
        )
        human = (
            f"Planning request:\n{request}\n\n"
            f"Recent chat context:\n{context or '(none)'}\n\n"
            f"Previous plan (preserve useful step IDs and completed history when revising):\n"
            f"{previous_text}"
        )
        model = self._registry.create_model(binding.agent_id, temperature=0.0)
        structured = model.with_structured_output(_PlannerOutput)
        last_error: Exception | None = None
        for attempt in range(2):
            correction = (
                "\n\nThe previous output was invalid. Correct it: " + str(last_error)
                if last_error is not None
                else ""
            )
            try:
                result = await structured.ainvoke(
                    [SystemMessage(content=system), HumanMessage(content=human + correction)]
                )
                if isinstance(result, PlannerDraft):
                    self._validate_user_language(result, request)
                    self._validate_draft(
                        binding.agent_id, result, selected_tool=selected_tool
                    )
                    return result
                output = (
                    result
                    if isinstance(result, _PlannerOutput)
                    else _PlannerOutput.model_validate(result)
                )
                draft = self._to_domain_draft(output, previous=previous)
                self._validate_user_language(draft, request)
                draft = await self._enrich_draft_evidence(
                    binding, draft, descriptors=descriptors
                )
                self._validate_draft(
                    binding.agent_id, draft, selected_tool=selected_tool
                )
                return draft
            except Exception as exc:
                last_error = exc
                if attempt:
                    break
        raise PlanValidationError(f"не удалось получить корректный план: {last_error}")

    async def _enrich_draft_evidence(
        self,
        binding: ChatBinding,
        draft: PlannerDraft,
        *,
        descriptors: Sequence[ToolDescriptor],
    ) -> PlannerDraft:
        """Classify evidence separately from decomposition.

        Some tool-calling models reliably decompose work but default every step to
        reasoning in a larger schema. A focused second structured pass makes the
        evidence contract explicit without agent- or tool-specific heuristics.
        """
        if not descriptors:
            return draft
        tools = "\n".join(f"- {item.name}: {item.description}" for item in descriptors)
        steps = "\n".join(
            f"{index}. title={step.title!r}; description={step.description!r}; "
            f"completion_criteria={step.completion_criteria!r}; "
            f"depends_on={[str(item) for item in step.depends_on]!r}"
            for index, step in enumerate(draft.steps, start=1)
        )
        prompt = (
            "Classify the execution evidence for every numbered plan step. Return "
            "exactly one entry for each step_number. A step that reads, searches, "
            "inspects, calculates, writes, or generates external data MUST use "
            "evidence_mode 'tool' or 'artifact' and list exact tool names below. "
            "Use 'artifact' only when a new file/artifact is an explicit completion "
            "result; provide glob patterns such as '*.html'. Use 'reasoning' only "
            "for synthesis from prior-step results and then leave both lists empty. "
            "Do not invent tools.\n\n"
            f"Available tools:\n{tools}\n\nPlan steps:\n{steps}"
        )
        expected_numbers = set(range(1, len(draft.steps) + 1))
        allowed = {item.name for item in descriptors}
        model = self._registry.create_model(binding.agent_id, temperature=0.0)
        structured = model.with_structured_output(_EvidencePlanOutput)
        output: _EvidencePlanOutput | None = None
        last_error: Exception | None = None
        for attempt in range(2):
            correction = (
                "\n\nYour previous classification was invalid. Correct it: "
                + str(last_error)
                if last_error is not None
                else ""
            )
            try:
                result = await structured.ainvoke(
                    [HumanMessage(content=prompt + correction)]
                )
                candidate = (
                    result
                    if isinstance(result, _EvidencePlanOutput)
                    else _EvidencePlanOutput.model_validate(result)
                )
                by_number = {
                    choice.step_number: choice for choice in candidate.steps
                }
                if (
                    len(by_number) != len(candidate.steps)
                    or set(by_number) != expected_numbers
                ):
                    raise ValueError("return every plan step exactly once")
                for choice in candidate.steps:
                    unknown = sorted(set(choice.required_tools) - allowed)
                    if unknown:
                        raise ValueError(
                            "selected unavailable tools: " + ", ".join(unknown)
                        )
                    if (
                        choice.evidence_mode == EvidenceMode.REASONING
                        and (choice.required_tools or choice.expected_artifacts)
                    ):
                        raise ValueError(
                            f"reasoning step {choice.step_number} must have empty evidence lists"
                        )
                output = candidate
                break
            except Exception as exc:
                last_error = exc
                if attempt:
                    raise PlanValidationError(
                        f"evidence classifier did not produce a valid result: {exc}"
                    ) from exc
        assert output is not None
        by_number = {choice.step_number: choice for choice in output.steps}
        enriched: list[PlannerStepDraft] = []
        for number, step in enumerate(draft.steps, start=1):
            choice = by_number[number]
            required_tools = choice.required_tools
            artifacts = choice.expected_artifacts
            if (
                choice.evidence_mode in {EvidenceMode.TOOL, EvidenceMode.ARTIFACT}
                and not required_tools
            ):
                focused = await self._select_step_tools(
                    binding,
                    step=step,
                    evidence_mode=choice.evidence_mode,
                    descriptors=descriptors,
                )
                required_tools = focused.required_tools
                artifacts = artifacts or focused.expected_artifacts
            unknown = sorted(set(required_tools) - allowed)
            if unknown:
                raise PlanValidationError(
                    "evidence classifier selected unavailable tools: "
                    + ", ".join(unknown)
                )
            if choice.evidence_mode == EvidenceMode.ARTIFACT and not artifacts:
                artifacts = ["*"]
            enriched.append(
                PlannerStepDraft(
                    id=step.id,
                    title=step.title,
                    description=step.description,
                    completion_criteria=step.completion_criteria,
                    evidence_mode=choice.evidence_mode,
                    required_tools=required_tools,
                    expected_artifacts=artifacts,
                    depends_on=step.depends_on,
                    metadata=step.metadata,
                )
            )
        return PlannerDraft(
            title=draft.title,
            objective=draft.objective,
            steps=enriched,
            metadata=draft.metadata,
        )

    async def _select_step_tools(
        self,
        binding: ChatBinding,
        *,
        step: PlannerStepDraft,
        evidence_mode: EvidenceMode,
        descriptors: Sequence[ToolDescriptor],
    ) -> _RequiredToolOutput:
        tools = "\n".join(f"- {item.name}: {item.description}" for item in descriptors)
        prompt = (
            f"This execution step requires {evidence_mode.value} evidence. Select one "
            "or more exact tool names required to perform it; never return an empty "
            "list and never invent a tool. Add artifact glob patterns only if the "
            "step must produce a new artifact.\n\n"
            f"Step title: {step.title}\nDescription: {step.description}\n"
            f"Completion criteria: {step.completion_criteria}\n\nAvailable tools:\n{tools}"
        )
        model = self._registry.create_model(binding.agent_id, temperature=0.0)
        result = await model.with_structured_output(_RequiredToolOutput).ainvoke(
            [HumanMessage(content=prompt)]
        )
        return (
            result
            if isinstance(result, _RequiredToolOutput)
            else _RequiredToolOutput.model_validate(result)
        )

    async def _execute_step(
        self,
        binding: ChatBinding,
        plan: PlanSnapshot,
        step: Any,
        *,
        cancel_event: asyncio.Event,
        deadline: float,
        selected_tool: str | None,
        temperature: float | None,
        on_state_update: StateUpdate | None,
    ) -> None:
        thread_id = f"{binding.memory_thread_id}:plan:{plan.id}:step:{step.id}"
        claimed = await self._store.claim_step(
            plan.id,
            step.id,
            execution_thread_id=thread_id,
            **self._owner(binding),
        )
        await self._notify(on_state_update, claimed)
        try:
            artifacts_before = await self._artifact_map(binding.chat_id)
        except Exception as exc:
            failed = await self._store.fail_step(
                plan.id,
                step.id,
                error=f"не удалось получить список файлов: {type(exc).__name__}: {exc}",
                **self._owner(binding),
            )
            await self._notify(on_state_update, failed)
            return
        successful_tools: set[str] = set()
        successful_tool_evidence: list[tuple[str, str]] = []
        tool_calls = 0

        async def observe(observation: ToolObservation) -> None:
            nonlocal tool_calls
            tool_calls += 1
            evidence = EvidenceRecord(
                kind="tool",
                content=observation.content or "(empty tool output)",
                metadata={
                    "call_id": observation.call_id,
                    "name": observation.name,
                    "status": observation.status,
                },
            )
            updated = await self._store.record_evidence(
                plan.id, step.id, evidence=evidence, **self._owner(binding)
            )
            await self._notify(on_state_update, updated)
            if self._tool_succeeded(observation.status):
                successful_tools.add(observation.name)
                successful_tool_evidence.append(
                    (observation.name, observation.content or "(empty tool output)")
                )
            if tool_calls > self._limits.max_tool_calls_per_step:
                raise ToolCallBudgetExceeded(
                    "шаг превысил допустимое число вызовов инструментов: "
                    f"{self._limits.max_tool_calls_per_step}"
                )

        prompt = self._step_prompt(plan, step)
        step_binding = ChatBinding(
            user_id=binding.user_id,
            chat_id=binding.chat_id,
            agent_id=binding.agent_id,
            memory_thread_id=thread_id,
        )
        response: str | None = None
        error: str | None = None
        try:
            response = await self._run_interruptibly(
                self._runtime.run(
                    step_binding,
                    prompt,
                    selected_tool=selected_tool,
                    temperature=temperature,
                    on_tool_result=observe,
                    record_history=False,
                ),
                cancel_event=cancel_event,
                remaining=deadline - monotonic(),
            )
        except PlanExecutionCancelled:
            raise
        except PlanExecutionTimeout:
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        # One bounded corrective pass turns the evidence contract into execution
        # control rather than trusting a prose-only claim. Reusing the same step
        # thread preserves context; restricting a single missing tool makes the
        # existing runtime expose only that capability to the agent.
        missing_tools = sorted(set(step.required_tools) - successful_tools)
        if error is None and missing_tools:
            retry_prompt = (
                "The application cannot complete this approved step because these "
                "required tools produced no successful observation: "
                f"{', '.join(missing_tools)}. Call every missing tool now with valid "
                "arguments. Do not merely describe prior results and do not perform "
                "later plan steps. Answer in the language of the plan step."
            )
            try:
                retry_response = await self._run_interruptibly(
                    self._runtime.run(
                        step_binding,
                        retry_prompt,
                        selected_tool=(
                            missing_tools[0]
                            if selected_tool is None and len(missing_tools) == 1
                            else selected_tool
                        ),
                        temperature=temperature,
                        on_tool_result=observe,
                        record_history=False,
                    ),
                    cancel_event=cancel_event,
                    remaining=deadline - monotonic(),
                )
                if retry_response:
                    response = retry_response
            except PlanExecutionCancelled:
                raise
            except PlanExecutionTimeout:
                raise
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

        try:
            artifacts_after = await self._artifact_map(binding.chat_id)
        except Exception as exc:
            artifacts_after = artifacts_before
            error = error or f"не удалось получить список файлов: {type(exc).__name__}: {exc}"
        new_artifacts = [
            artifact
            for name, artifact in artifacts_after.items()
            if name not in artifacts_before
            or self._artifact_fingerprint(artifacts_before[name])
            != self._artifact_fingerprint(artifact)
        ]
        for artifact in new_artifacts:
            updated = await self._store.record_evidence(
                plan.id,
                step.id,
                evidence=EvidenceRecord(
                    kind="artifact",
                    content=self._artifact_content(artifact),
                    metadata=self._artifact_metadata(artifact),
                ),
                **self._owner(binding),
            )
            await self._notify(on_state_update, updated)

        if error is None:
            try:
                error = await self._evidence_error(
                    binding,
                    step,
                    response or "",
                    successful_tools,
                    successful_tool_evidence,
                    new_artifacts,
                )
            except Exception as exc:
                error = f"не удалось проверить результат шага: {type(exc).__name__}: {exc}"
        if error is not None:
            updated = await self._store.fail_step(
                plan.id,
                step.id,
                error=error,
                response=response,
                **self._owner(binding),
            )
        else:
            updated = await self._store.complete_step(
                plan.id,
                step.id,
                response=response or "Шаг выполнен и подтверждён фактическими результатами.",
                **self._owner(binding),
            )
        await self._notify(on_state_update, updated)

    async def _run_interruptibly(
        self,
        operation: Awaitable[str],
        *,
        cancel_event: asyncio.Event,
        remaining: float,
    ) -> str:
        if remaining <= 0:
            if inspect.iscoroutine(operation):
                operation.close()
            raise PlanExecutionTimeout("превышено допустимое время выполнения плана")
        run_task = asyncio.create_task(operation)
        cancel_task = asyncio.create_task(cancel_event.wait())
        try:
            done, _ = await asyncio.wait(
                {run_task, cancel_task},
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if run_task in done:
                cancel_task.cancel()
                await asyncio.gather(cancel_task, return_exceptions=True)
                return await run_task
            run_task.cancel()
            cancel_task.cancel()
            await asyncio.gather(run_task, cancel_task, return_exceptions=True)
            if cancel_event.is_set():
                raise PlanExecutionCancelled("выполнение плана отменено")
            raise PlanExecutionTimeout("превышено допустимое время выполнения плана")
        except BaseException:
            run_task.cancel()
            cancel_task.cancel()
            await asyncio.gather(run_task, cancel_task, return_exceptions=True)
            raise

    async def _evidence_error(
        self,
        binding: ChatBinding,
        step: Any,
        response: str,
        successful_tools: set[str],
        successful_tool_evidence: Sequence[tuple[str, str]],
        new_artifacts: Sequence[Any],
    ) -> str | None:
        mode = step.evidence_mode
        required = set(step.required_tools)
        if mode is EvidenceMode.TOOL:
            if not successful_tools:
                return "нет подтверждения выполнения: инструмент не вернул успешный результат"
            missing = sorted(required - successful_tools)
            if missing:
                return "нет успешных результатов обязательных инструментов: " + ", ".join(missing)
        elif mode is EvidenceMode.ARTIFACT:
            names = [str(getattr(item, "name", "")) for item in new_artifacts]
            if not names:
                return "нет подтверждения выполнения: новый файл не создан"
            missing_patterns = [
                pattern
                for pattern in step.expected_artifacts
                if not any(fnmatch.fnmatch(name, pattern) for name in names)
            ]
            if missing_patterns:
                return "не созданы ожидаемые файлы: " + ", ".join(missing_patterns)
        if self._evaluate_reasoning:
            model = self._registry.create_model(binding.agent_id, temperature=0.0)
            evaluator = model.with_structured_output(ReasoningEvaluation)
            evidence_text = "\n\n".join(
                f"Tool {name}:\n{content[:10_000]}"
                for name, content in successful_tool_evidence
            )
            artifact_text = "\n".join(
                self._artifact_content(item) for item in new_artifacts
            )
            verdict = await evaluator.ainvoke(
                [
                    SystemMessage(
                        content=(
                            "Judge whether the completion criterion is supported by "
                            "the response and independently recorded execution evidence. "
                            "Never infer an unobserved tool call or artifact. Write the "
                            "explanation in the same language as the criterion."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"Criterion: {step.completion_criteria}\n"
                            f"Evidence mode: {mode.value}\n"
                            f"Successful tools: {', '.join(sorted(successful_tools)) or '(none)'}\n\n"
                            f"Actual tool evidence:\n{evidence_text or '(none)'}\n\n"
                            f"Actual artifact evidence:\n{artifact_text or '(none)'}\n\n"
                            f"Agent response:\n{response or '(empty)'}"
                        )
                    ),
                ]
            )
            verdict = verdict if isinstance(verdict, ReasoningEvaluation) else ReasoningEvaluation.model_validate(verdict)
            if not verdict.complete:
                return f"критерий завершения не выполнен: {verdict.explanation}"
        if not response.strip() and mode is EvidenceMode.REASONING:
            return "нет подтверждения выполнения: получен пустой ответ"
        return None

    async def _abort_running_plan(
        self,
        binding: ChatBinding,
        plan_id: UUID,
        reason: str,
        callback: StateUpdate | None,
    ) -> PlanSnapshot:
        plan = await self._store.get_plan(plan_id, **self._owner(binding))
        if plan.status is not PlanStatus.RUNNING:
            return plan
        for step in plan.steps:
            if step.status is StepStatus.RUNNING:
                plan = await self._store.fail_step(
                    plan.id, step.id, error=reason, **self._owner(binding)
                )
                await self._notify(callback, plan)
            elif step.status is StepStatus.PENDING:
                plan = await self._store.block_step(
                    plan.id, step.id, error=reason, **self._owner(binding)
                )
                await self._notify(callback, plan)
        plan = await self._store.finalize_plan(
            plan.id,
            final_response=self._honest_final_response(plan),
            **self._owner(binding),
        )
        await self._notify(callback, plan)
        return plan

    async def _persist_cancellation(
        self,
        binding: ChatBinding,
        plan: PlanSnapshot,
        *,
        reason: str,
        on_state_update: StateUpdate | None,
    ) -> PlanSnapshot:
        """Persist cancellation once when UI and executor observe it concurrently."""
        if plan.status not in {
            PlanStatus.DRAFT,
            PlanStatus.AWAITING_APPROVAL,
            PlanStatus.RUNNING,
        }:
            return plan
        try:
            plan = await self._store.cancel_plan(
                plan.id, reason=reason, **self._owner(binding)
            )
        except InvalidTransitionError:
            # The UI callback and the interrupted execution task may race to
            # persist the same cancellation. The first transition wins; the
            # second caller reloads the authoritative terminal snapshot.
            plan = await self._store.get_plan(plan.id, **self._owner(binding))
        await self._notify(on_state_update, plan)
        return plan

    def _validate_draft(
        self,
        agent_id: str,
        draft: PlannerDraft,
        *,
        selected_tool: str | None = None,
    ) -> None:
        if len(draft.steps) > self._limits.max_steps:
            raise PlanValidationError(
                f"в плане {len(draft.steps)} шагов; допустимый максимум — {self._limits.max_steps}"
            )
        allowed = {
            item.name for item in self._available_descriptors(agent_id, selected_tool)
        }
        if allowed and not any(
            step.evidence_mode in {EvidenceMode.TOOL, EvidenceMode.ARTIFACT}
            for step in draft.steps
        ):
            raise PlanValidationError(
                "план для агента с инструментами должен содержать хотя бы один "
                "шаг с проверяемым результатом инструмента или созданным файлом"
            )
        for step in draft.steps:
            unknown = set(step.required_tools) - allowed
            if unknown:
                raise PlanValidationError(
                    f"для шага {step.title!r} недоступны обязательные инструменты: "
                    + ", ".join(sorted(unknown))
                )

    @staticmethod
    def _validate_user_language(draft: PlannerDraft, request: str) -> None:
        """Keep user-facing plan text in Russian when the latest request is Russian."""
        if re.search(r"[А-Яа-яЁё]", request) is None:
            return
        plan_text = f"{draft.title} {draft.objective}"
        untranslated = [
            step.title
            for step in draft.steps
            if re.search(
                r"[А-Яа-яЁё]",
                f"{step.title} {step.description} {step.completion_criteria}",
            )
            is None
        ]
        if re.search(r"[А-Яа-яЁё]", plan_text) is None or untranslated:
            details = ", ".join(untranslated) if untranslated else "название и цель"
            raise ValueError(
                "пользовательский текст плана должен быть на русском языке; "
                f"нужно перевести: {details}"
            )

    def _validate_snapshot(
        self,
        agent_id: str,
        plan: PlanSnapshot,
        *,
        selected_tool: str | None = None,
    ) -> None:
        if len(plan.steps) > self._limits.max_steps:
            raise PlanValidationError("сохранённый план превышает допустимое число шагов")
        allowed = {
            item.name for item in self._available_descriptors(agent_id, selected_tool)
        }
        for step in plan.steps:
            unknown = set(step.required_tools) - allowed
            if unknown:
                raise PlanValidationError(
                    f"для шага {step.title!r} недоступны обязательные инструменты: "
                    + ", ".join(sorted(unknown))
                )

    def _require_capability(self, agent_id: str) -> None:
        if not self._registry.supports_plan_mode(agent_id):
            raise PlanCapabilityError(
                f"агент {agent_id!r} не поддерживает режим планирования"
            )

    def _available_descriptors(
        self, agent_id: str, selected_tool: str | None
    ) -> tuple[ToolDescriptor, ...]:
        descriptors = tuple(self._registry.tool_descriptors(agent_id))
        if selected_tool is None:
            return descriptors
        selected = tuple(item for item in descriptors if item.name == selected_tool)
        if not selected:
            raise PlanValidationError(f"выбранный инструмент недоступен: {selected_tool}")
        return selected

    @staticmethod
    def _to_domain_draft(
        output: _PlannerOutput,
        *,
        previous: PlanSnapshot | None = None,
    ) -> PlannerDraft:
        ids: dict[str, UUID] = {}
        generated: list[UUID] = []
        for index, item in enumerate(output.steps):
            try:
                value = UUID(item.id) if item.id else uuid4()
            except (TypeError, ValueError):
                value = uuid4()
            generated.append(value)
            if item.id:
                if item.id in ids:
                    raise ValueError(f"повторяющийся идентификатор шага: {item.id}")
                ids[item.id] = value
        # Ordinal aliases are a convenience only; never overwrite explicit ids.
        for index, value in enumerate(generated):
            ids.setdefault(str(index + 1), value)
            ids.setdefault(f"step-{index + 1}", value)

        # Models occasionally reference a dependency by its visible title instead
        # of the requested short id, especially while revising an existing plan.
        # Accept an unambiguous title alias without weakening graph validation.
        title_aliases: dict[str, UUID] = {}
        ambiguous_titles: set[str] = set()
        aliases: list[tuple[str, UUID]] = []
        for index, (item, value) in enumerate(zip(output.steps, generated, strict=True)):
            aliases.extend(
                ((item.title, value), (f"{index + 1}. {item.title}", value))
            )
        if previous is not None:
            generated_ids = set(generated)
            aliases.extend(
                (step.title, step.id)
                for step in previous.steps
                if step.id in generated_ids
            )
        for alias, value in aliases:
            normalized = PlanService._normalize_dependency_reference(alias)
            existing = title_aliases.get(normalized)
            if existing is not None and existing != value:
                ambiguous_titles.add(normalized)
            else:
                title_aliases[normalized] = value
        for normalized in ambiguous_titles:
            title_aliases.pop(normalized, None)

        def resolve(key: str) -> UUID | None:
            return ids.get(key) or title_aliases.get(
                PlanService._normalize_dependency_reference(key)
            )

        steps: list[PlannerStepDraft] = []
        for index, item in enumerate(output.steps):
            dependency_keys = [
                key for key in item.depends_on if resolve(key) != generated[index]
            ]
            unknown = [key for key in dependency_keys if resolve(key) is None]
            if unknown:
                raise ValueError(
                    "неизвестные зависимости шагов: " + ", ".join(unknown)
                )
            steps.append(
                PlannerStepDraft(
                    id=generated[index],
                    title=item.title,
                    description=item.description,
                    completion_criteria=item.completion_criteria,
                    evidence_mode=item.evidence_mode,
                    required_tools=item.required_tools,
                    expected_artifacts=item.expected_artifacts,
                    depends_on=[resolve(key) for key in dependency_keys],
                )
            )
        return PlannerDraft(
            title=output.title,
            objective=output.objective,
            steps=steps,
        )

    @staticmethod
    def _normalize_dependency_reference(value: str) -> str:
        value = value.strip().strip("`'\"")
        return re.sub(r"\s+", " ", value).casefold()

    @staticmethod
    def _owner(binding: ChatBinding) -> dict[str, str]:
        return {
            "user_id": binding.user_id,
            "chat_id": binding.chat_id,
            "agent_id": binding.agent_id,
        }

    @staticmethod
    async def _notify(callback: StateUpdate | None, plan: PlanSnapshot) -> None:
        if callback is None:
            return
        result = callback(plan)
        if inspect.isawaitable(result):
            await result

    async def _artifact_map(self, chat_id: str) -> dict[str, Any]:
        if self._artifacts is None:
            return {}
        return {
            str(getattr(item, "name", item)): item
            for item in await self._artifacts.list_artifacts(chat_id)
        }

    @staticmethod
    def _artifact_fingerprint(artifact: Any) -> tuple[str, int]:
        return (str(getattr(artifact, "path", "")), int(getattr(artifact, "size_bytes", -1)))

    @classmethod
    def _artifact_content(cls, artifact: Any) -> str:
        name = str(getattr(artifact, "name", "artifact"))
        path = str(getattr(artifact, "path", ""))
        size = int(getattr(artifact, "size_bytes", -1))
        return f"Observed artifact {name} ({size} bytes){f' at {path}' if path else ''}"

    @staticmethod
    def _artifact_metadata(artifact: Any) -> dict[str, Any]:
        return {
            "name": str(getattr(artifact, "name", "artifact")),
            "path": str(getattr(artifact, "path", "")),
            "size_bytes": int(getattr(artifact, "size_bytes", -1)),
        }

    @staticmethod
    def _tool_succeeded(status: str) -> bool:
        return status.strip().casefold() in {"success", "ok", "completed", "complete"}

    @staticmethod
    def _step_prompt(plan: PlanSnapshot, step: Any) -> str:
        prior = [
            {
                "title": item.title,
                "status": item.status.value,
                "response": item.response,
                "evidence": [record.model_dump(mode="json") for record in item.evidence],
            }
            for item in plan.steps
            if item.position < step.position and item.status is StepStatus.COMPLETED
        ]
        return (
                "Execute exactly this approved plan step. Do not claim tools or artifacts "
            "that were not actually produced. Call every tool listed under Required "
            "tools during THIS step, even if prior results appear sufficient; the "
            "application will reject prose-only completion. Do not call tools meant "
            "only for later plan steps and do not perform later steps early. "
            "Answer in the language used by the plan objective and step; if they are "
            "in Russian, answer in natural Russian.\n\n"
            f"Plan objective: {plan.objective}\n"
            f"Step: {step.title}\nDescription: {step.description}\n"
            f"Completion criteria: {step.completion_criteria}\n"
            f"Required tools: {', '.join(step.required_tools) or '(none)'}\n"
            f"Expected artifacts: {', '.join(step.expected_artifacts) or '(none)'}\n"
            f"Prior completed results: {json.dumps(prior, ensure_ascii=False)}"
        )

    @staticmethod
    def _honest_final_response(plan: PlanSnapshot) -> str:
        completed = [step for step in plan.steps if step.status is StepStatus.COMPLETED]
        failed = [
            step
            for step in plan.steps
            if step.status in {StepStatus.FAILED, StepStatus.BLOCKED}
        ]
        lines = [
            f"Выполнение плана {'завершено' if not failed else 'завершено с ошибками'}: "
            f"выполнено {len(completed)} из {len(plan.steps)} шагов."
        ]
        for step in completed:
            lines.append(
                f"- Выполнено — {step.title}: {step.response or 'результат подтверждён'}"
            )
        for step in failed:
            status = "Ошибка" if step.status is StepStatus.FAILED else "Заблокировано"
            lines.append(
                f"- {status} — {step.title}: {step.error or 'неизвестная ошибка'}"
            )
        return "\n".join(lines)


__all__ = [
    "PlanCapabilityError",
    "PlanExecutionCancelled",
    "PlanExecutionTimeout",
    "PlanService",
    "PlanServiceError",
    "PlanServiceLimits",
    "PlanValidationError",
    "ReasoningEvaluation",
    "ToolCallBudgetExceeded",
]
