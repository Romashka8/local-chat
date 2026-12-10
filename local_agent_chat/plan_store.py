from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import aiosqlite

from .plan_models import (
    EvidenceRecord,
    PlanSnapshot,
    PlanStatus,
    PlanStepSnapshot,
    PlannerDraft,
    StepStatus,
    utc_now,
)


SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS plans (
    plan_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN (
        'draft', 'awaiting_approval', 'running',
        'completed', 'failed', 'cancelled'
    )),
    revision INTEGER NOT NULL CHECK(revision >= 1),
    version INTEGER NOT NULL CHECK(version >= 1),
    snapshot_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_plans_owner
ON plans(user_id, chat_id, agent_id, updated_at DESC);

CREATE UNIQUE INDEX IF NOT EXISTS idx_plans_one_active
ON plans(user_id, chat_id, agent_id)
WHERE status IN ('draft', 'awaiting_approval', 'running');
"""


class PlanStoreError(RuntimeError):
    pass


class PlanNotFoundError(PlanStoreError):
    pass


class PlanConflictError(PlanStoreError):
    pass


class InvalidTransitionError(PlanStoreError):
    pass


SnapshotMutation = Callable[[PlanSnapshot], PlanSnapshot]


class SQLitePlanStore:
    """Durable plan state machine for one local application process.

    Every operation is owner-scoped and snapshots are replaced atomically.
    Optimistic ``expected_version`` checks are available to callers that may
    retain a snapshot while another task advances the plan.
    """

    def __init__(self, database: Path | str) -> None:
        self._database = Path(database)
        self._connection: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    @property
    def database(self) -> Path:
        return self._database

    async def create_draft(
        self,
        *,
        user_id: str,
        chat_id: str,
        agent_id: str,
        draft: PlannerDraft,
    ) -> PlanSnapshot:
        if not isinstance(draft, PlannerDraft):
            raise TypeError("draft must be a PlannerDraft")
        _validate_owner(user_id, chat_id, agent_id)
        now = utc_now()
        snapshot = PlanSnapshot(
            id=uuid4(),
            user_id=user_id,
            chat_id=chat_id,
            agent_id=agent_id,
            status=PlanStatus.DRAFT,
            revision=1,
            version=1,
            title=draft.title,
            objective=draft.objective,
            steps=[
                _new_step(step, position)
                for position, step in enumerate(draft.steps)
            ],
            metadata=draft.metadata,
            created_at=now,
            updated_at=now,
        )

        async with self._lock:
            connection = await self._connection_unlocked()
            try:
                await connection.execute(
                    """
                    INSERT INTO plans(
                        plan_id, user_id, chat_id, agent_id, status,
                        revision, version, snapshot_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    _snapshot_row(snapshot),
                )
                await connection.commit()
            except sqlite3.IntegrityError as exc:
                await connection.rollback()
                if "idx_plans_one_active" in str(exc) or "UNIQUE" in str(exc):
                    raise PlanConflictError(
                        "an active plan already exists for this owner and chat"
                    ) from exc
                raise
        return snapshot

    async def publish_plan(
        self,
        plan_id: UUID | str,
        *,
        user_id: str,
        chat_id: str,
        agent_id: str,
        expected_version: int | None = None,
    ) -> PlanSnapshot:
        return await self._transition(
            plan_id,
            user_id=user_id,
            chat_id=chat_id,
            agent_id=agent_id,
            expected_version=expected_version,
            allowed={PlanStatus.DRAFT},
            mutation=lambda plan: _advance(
                plan, status=PlanStatus.AWAITING_APPROVAL
            ),
        )

    async def approve_plan(
        self,
        plan_id: UUID | str,
        *,
        user_id: str,
        chat_id: str,
        agent_id: str,
        expected_version: int | None = None,
    ) -> PlanSnapshot:
        now = utc_now()
        return await self._transition(
            plan_id,
            user_id=user_id,
            chat_id=chat_id,
            agent_id=agent_id,
            expected_version=expected_version,
            allowed={PlanStatus.AWAITING_APPROVAL},
            mutation=lambda plan: _advance(
                plan,
                status=PlanStatus.RUNNING,
                approved_at=now,
                error=None,
            ),
        )

    async def claim_step(
        self,
        plan_id: UUID | str,
        step_id: UUID | str,
        *,
        execution_thread_id: str,
        user_id: str,
        chat_id: str,
        agent_id: str,
        expected_version: int | None = None,
    ) -> PlanSnapshot:
        if not execution_thread_id:
            raise ValueError("execution_thread_id must not be empty")
        target = _as_uuid(step_id, "step_id")

        def claim(plan: PlanSnapshot) -> PlanSnapshot:
            step = _find_step(plan, target)
            if step.status is not StepStatus.PENDING:
                raise InvalidTransitionError(
                    f"step {target} cannot start from {step.status.value}"
                )
            by_id = {item.id: item for item in plan.steps}
            incomplete = [
                dependency
                for dependency in step.depends_on
                if by_id[dependency].status
                not in {StepStatus.COMPLETED, StepStatus.SKIPPED}
            ]
            if incomplete:
                raise InvalidTransitionError(
                    f"step {target} has incomplete dependencies"
                )
            started = step.model_copy(
                update={
                    "status": StepStatus.RUNNING,
                    "execution_thread_id": execution_thread_id,
                    "started_at": utc_now(),
                    "error": None,
                }
            )
            return _replace_step(plan, started)

        return await self._transition(
            plan_id,
            user_id=user_id,
            chat_id=chat_id,
            agent_id=agent_id,
            expected_version=expected_version,
            allowed={PlanStatus.RUNNING},
            mutation=claim,
        )

    async def record_evidence(
        self,
        plan_id: UUID | str,
        step_id: UUID | str,
        *,
        evidence: EvidenceRecord | None = None,
        kind: str | None = None,
        content: str | None = None,
        metadata: dict[str, Any] | None = None,
        user_id: str,
        chat_id: str,
        agent_id: str,
        expected_version: int | None = None,
    ) -> PlanSnapshot:
        target = _as_uuid(step_id, "step_id")
        if evidence is None:
            if kind is None or content is None:
                raise ValueError("provide evidence or both kind and content")
            evidence = EvidenceRecord(
                kind=kind, content=content, metadata=metadata or {}
            )
        elif any(value is not None for value in (kind, content, metadata)):
            raise ValueError("evidence cannot be combined with record fields")
        if not isinstance(evidence, EvidenceRecord):
            raise TypeError("evidence must be an EvidenceRecord")

        def record(plan: PlanSnapshot) -> PlanSnapshot:
            step = _find_step(plan, target)
            _require_step_running(step)
            changed = step.model_copy(update={"evidence": [*step.evidence, evidence]})
            return _replace_step(plan, changed)

        return await self._transition(
            plan_id,
            user_id=user_id,
            chat_id=chat_id,
            agent_id=agent_id,
            expected_version=expected_version,
            allowed={PlanStatus.RUNNING},
            mutation=record,
        )

    async def record_response(
        self,
        plan_id: UUID | str,
        step_id: UUID | str,
        *,
        response: str,
        user_id: str,
        chat_id: str,
        agent_id: str,
        expected_version: int | None = None,
    ) -> PlanSnapshot:
        target = _as_uuid(step_id, "step_id")
        if not response:
            raise ValueError("response must not be empty")

        def record(plan: PlanSnapshot) -> PlanSnapshot:
            step = _find_step(plan, target)
            _require_step_running(step)
            return _replace_step(plan, step.model_copy(update={"response": response}))

        return await self._transition(
            plan_id,
            user_id=user_id,
            chat_id=chat_id,
            agent_id=agent_id,
            expected_version=expected_version,
            allowed={PlanStatus.RUNNING},
            mutation=record,
        )

    async def complete_step(
        self,
        plan_id: UUID | str,
        step_id: UUID | str,
        *,
        user_id: str,
        chat_id: str,
        agent_id: str,
        response: str | None = None,
        expected_version: int | None = None,
    ) -> PlanSnapshot:
        return await self._finish_step(
            plan_id,
            step_id,
            status=StepStatus.COMPLETED,
            user_id=user_id,
            chat_id=chat_id,
            agent_id=agent_id,
            response=response,
            expected_version=expected_version,
        )

    async def fail_step(
        self,
        plan_id: UUID | str,
        step_id: UUID | str,
        *,
        error: str,
        user_id: str,
        chat_id: str,
        agent_id: str,
        response: str | None = None,
        expected_version: int | None = None,
    ) -> PlanSnapshot:
        if not error:
            raise ValueError("error must not be empty")
        return await self._finish_step(
            plan_id,
            step_id,
            status=StepStatus.FAILED,
            user_id=user_id,
            chat_id=chat_id,
            agent_id=agent_id,
            response=response,
            error=error,
            expected_version=expected_version,
        )

    async def block_step(
        self,
        plan_id: UUID | str,
        step_id: UUID | str,
        *,
        error: str,
        user_id: str,
        chat_id: str,
        agent_id: str,
        expected_version: int | None = None,
    ) -> PlanSnapshot:
        if not error:
            raise ValueError("error must not be empty")
        target = _as_uuid(step_id, "step_id")

        def block(plan: PlanSnapshot) -> PlanSnapshot:
            step = _find_step(plan, target)
            if step.status not in {StepStatus.PENDING, StepStatus.RUNNING}:
                raise InvalidTransitionError(
                    f"step {target} cannot be blocked from {step.status.value}"
                )
            changed = step.model_copy(
                update={
                    "status": StepStatus.BLOCKED,
                    "error": error,
                    "completed_at": utc_now(),
                }
            )
            return _replace_step(plan, changed)

        return await self._transition(
            plan_id,
            user_id=user_id,
            chat_id=chat_id,
            agent_id=agent_id,
            expected_version=expected_version,
            allowed={PlanStatus.RUNNING},
            mutation=block,
        )

    async def skip_step(
        self,
        plan_id: UUID | str,
        step_id: UUID | str,
        *,
        user_id: str,
        chat_id: str,
        agent_id: str,
        reason: str | None = None,
        expected_version: int | None = None,
    ) -> PlanSnapshot:
        target = _as_uuid(step_id, "step_id")

        def skip(plan: PlanSnapshot) -> PlanSnapshot:
            step = _find_step(plan, target)
            if step.status is not StepStatus.PENDING:
                raise InvalidTransitionError(
                    f"step {target} cannot be skipped from {step.status.value}"
                )
            return _replace_step(
                plan,
                step.model_copy(
                    update={
                        "status": StepStatus.SKIPPED,
                        "error": reason,
                        "completed_at": utc_now(),
                    }
                ),
            )

        return await self._transition(
            plan_id,
            user_id=user_id,
            chat_id=chat_id,
            agent_id=agent_id,
            expected_version=expected_version,
            allowed={PlanStatus.RUNNING},
            mutation=skip,
        )

    async def finalize_plan(
        self,
        plan_id: UUID | str,
        *,
        user_id: str,
        chat_id: str,
        agent_id: str,
        final_response: str | None = None,
        expected_version: int | None = None,
    ) -> PlanSnapshot:
        def finalize(plan: PlanSnapshot) -> PlanSnapshot:
            nonterminal = [
                step
                for step in plan.steps
                if step.status in {StepStatus.PENDING, StepStatus.RUNNING}
            ]
            if nonterminal:
                raise InvalidTransitionError(
                    "cannot finalize while steps are pending or running"
                )
            failed = [
                step
                for step in plan.steps
                if step.status in {StepStatus.FAILED, StepStatus.BLOCKED}
            ]
            status = PlanStatus.FAILED if failed else PlanStatus.COMPLETED
            error = (
                "; ".join(
                    f"{step.title}: {step.error or step.status.value}"
                    for step in failed
                )
                if failed
                else None
            )
            return _advance(
                plan,
                status=status,
                final_response=final_response,
                error=error,
                completed_at=utc_now(),
            )

        return await self._transition(
            plan_id,
            user_id=user_id,
            chat_id=chat_id,
            agent_id=agent_id,
            expected_version=expected_version,
            allowed={PlanStatus.RUNNING},
            mutation=finalize,
        )

    async def cancel_plan(
        self,
        plan_id: UUID | str,
        *,
        user_id: str,
        chat_id: str,
        agent_id: str,
        reason: str | None = None,
        expected_version: int | None = None,
    ) -> PlanSnapshot:
        def cancel(plan: PlanSnapshot) -> PlanSnapshot:
            now = utc_now()
            steps = []
            for step in plan.steps:
                if step.status is StepStatus.PENDING:
                    step = step.model_copy(
                        update={
                            "status": StepStatus.SKIPPED,
                            "error": reason or "план отменён",
                            "completed_at": now,
                        }
                    )
                elif step.status is StepStatus.RUNNING:
                    step = step.model_copy(
                        update={
                            "status": StepStatus.FAILED,
                            "error": reason or "план отменён во время выполнения",
                            "completed_at": now,
                        }
                    )
                steps.append(step)
            return _advance(
                plan,
                status=PlanStatus.CANCELLED,
                steps=steps,
                error=reason,
                completed_at=now,
            )

        return await self._transition(
            plan_id,
            user_id=user_id,
            chat_id=chat_id,
            agent_id=agent_id,
            expected_version=expected_version,
            allowed={
                PlanStatus.DRAFT,
                PlanStatus.AWAITING_APPROVAL,
                PlanStatus.RUNNING,
            },
            mutation=cancel,
        )

    async def revise_plan(
        self,
        plan_id: UUID | str,
        *,
        draft: PlannerDraft,
        user_id: str,
        chat_id: str,
        agent_id: str,
        expected_version: int | None = None,
    ) -> PlanSnapshot:
        if not isinstance(draft, PlannerDraft):
            raise TypeError("draft must be a PlannerDraft")

        def revise(plan: PlanSnapshot) -> PlanSnapshot:
            old_by_id = {step.id: step for step in plan.steps}
            revised: list[PlanStepSnapshot] = []
            included: set[UUID] = set()

            for draft_step in draft.steps:
                previous = old_by_id.get(draft_step.id)
                if previous is not None and previous.status is StepStatus.COMPLETED:
                    step = previous
                else:
                    step = _new_step(draft_step, len(revised))
                revised.append(step)
                included.add(step.id)

            # A revision can never erase work that has already completed.
            for previous in plan.steps:
                if (
                    previous.status is StepStatus.COMPLETED
                    and previous.id not in included
                ):
                    revised.append(previous)
                    included.add(previous.id)

            revised = [
                step.model_copy(
                    update={
                        "position": position,
                        "depends_on": [
                            item for item in step.depends_on if item in included
                        ],
                    }
                )
                for position, step in enumerate(revised)
            ]
            return _advance(
                plan,
                status=PlanStatus.DRAFT,
                revision=plan.revision + 1,
                title=draft.title,
                objective=draft.objective,
                steps=revised,
                metadata=draft.metadata,
                approved_at=None,
                completed_at=None,
                final_response=None,
                error=None,
            )

        return await self._transition(
            plan_id,
            user_id=user_id,
            chat_id=chat_id,
            agent_id=agent_id,
            expected_version=expected_version,
            allowed={
                PlanStatus.DRAFT,
                PlanStatus.AWAITING_APPROVAL,
                PlanStatus.RUNNING,
                PlanStatus.FAILED,
            },
            mutation=revise,
        )

    async def get_plan(
        self,
        plan_id: UUID | str,
        *,
        user_id: str,
        chat_id: str,
        agent_id: str,
    ) -> PlanSnapshot:
        async with self._lock:
            connection = await self._connection_unlocked()
            return await self._load_owned_unlocked(
                connection, plan_id, user_id, chat_id, agent_id
            )

    async def get_active_plan(
        self,
        *,
        user_id: str,
        chat_id: str,
        agent_id: str,
    ) -> PlanSnapshot | None:
        _validate_owner(user_id, chat_id, agent_id)
        async with self._lock:
            connection = await self._connection_unlocked()
            cursor = await connection.execute(
                """
                SELECT snapshot_json FROM plans
                WHERE user_id = ? AND chat_id = ? AND agent_id = ?
                  AND status IN ('draft', 'awaiting_approval', 'running')
                ORDER BY updated_at DESC LIMIT 1
                """,
                (user_id, chat_id, agent_id),
            )
            row = await cursor.fetchone()
            return (
                PlanSnapshot.model_validate_json(row["snapshot_json"])
                if row is not None
                else None
            )

    async def get_latest_plan(
        self,
        *,
        user_id: str,
        chat_id: str,
        agent_id: str,
    ) -> PlanSnapshot | None:
        """Return the newest plan for resume, including terminal plans."""
        _validate_owner(user_id, chat_id, agent_id)
        async with self._lock:
            connection = await self._connection_unlocked()
            cursor = await connection.execute(
                """
                SELECT snapshot_json FROM plans
                WHERE user_id = ? AND chat_id = ? AND agent_id = ?
                ORDER BY updated_at DESC LIMIT 1
                """,
                (user_id, chat_id, agent_id),
            )
            row = await cursor.fetchone()
            return (
                PlanSnapshot.model_validate_json(row["snapshot_json"])
                if row is not None
                else None
            )

    async def list_execution_thread_ids(
        self,
        *,
        user_id: str,
        chat_id: str,
        agent_id: str,
    ) -> list[str]:
        _validate_owner(user_id, chat_id, agent_id)
        async with self._lock:
            connection = await self._connection_unlocked()
            cursor = await connection.execute(
                """
                SELECT snapshot_json FROM plans
                WHERE user_id = ? AND chat_id = ? AND agent_id = ?
                ORDER BY created_at, plan_id
                """,
                (user_id, chat_id, agent_id),
            )
            rows = await cursor.fetchall()
        seen: set[str] = set()
        result: list[str] = []
        for row in rows:
            plan = PlanSnapshot.model_validate_json(row["snapshot_json"])
            for step in plan.steps:
                thread_id = step.execution_thread_id
                if thread_id is not None and thread_id not in seen:
                    seen.add(thread_id)
                    result.append(thread_id)
        return result

    async def list_chat_execution_thread_ids(self, chat_id: str) -> list[str]:
        """List internal step threads before application-level chat cleanup."""
        if not isinstance(chat_id, str):
            raise TypeError("chat_id must be a string")
        if not chat_id:
            raise ValueError("chat_id must not be empty")
        async with self._lock:
            connection = await self._connection_unlocked()
            cursor = await connection.execute(
                "SELECT snapshot_json FROM plans WHERE chat_id = ?",
                (chat_id,),
            )
            rows = await cursor.fetchall()
        seen: set[str] = set()
        result: list[str] = []
        for row in rows:
            plan = PlanSnapshot.model_validate_json(row["snapshot_json"])
            for step in plan.steps:
                thread_id = step.execution_thread_id
                if thread_id is not None and thread_id not in seen:
                    seen.add(thread_id)
                    result.append(thread_id)
        return result

    async def delete_chat(
        self,
        chat_id: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> int:
        if not isinstance(chat_id, str):
            raise TypeError("chat_id must be a string")
        if not chat_id:
            raise ValueError("chat_id must not be empty")
        if user_id is not None and not isinstance(user_id, str):
            raise TypeError("user_id must be a string")
        if agent_id is not None and not isinstance(agent_id, str):
            raise TypeError("agent_id must be a string")
        if agent_id is not None and user_id is None:
            raise ValueError("agent_id requires user_id")
        async with self._lock:
            connection = await self._connection_unlocked()
            if user_id is None:
                cursor = await connection.execute(
                    "DELETE FROM plans WHERE chat_id = ?", (chat_id,)
                )
            elif agent_id is None:
                if not user_id:
                    raise ValueError("user_id must not be empty")
                cursor = await connection.execute(
                    "DELETE FROM plans WHERE user_id = ? AND chat_id = ?",
                    (user_id, chat_id),
                )
            else:
                if not agent_id:
                    raise ValueError("agent_id must not be empty")
                cursor = await connection.execute(
                    """
                    DELETE FROM plans
                    WHERE user_id = ? AND chat_id = ? AND agent_id = ?
                    """,
                    (user_id, chat_id, agent_id),
                )
            await connection.commit()
            return max(0, cursor.rowcount)

    async def close(self) -> None:
        async with self._lock:
            connection = self._connection
            self._connection = None
            if connection is not None:
                await connection.close()

    # Concise aliases for callers that already carry domain terminology.
    publish = publish_plan
    publish_draft = publish_plan
    approve = approve_plan
    start_step = claim_step
    record_step_evidence = record_evidence
    record_step_response = record_response
    finalize = finalize_plan
    cancel = cancel_plan
    revise = revise_plan

    async def _finish_step(
        self,
        plan_id: UUID | str,
        step_id: UUID | str,
        *,
        status: StepStatus,
        user_id: str,
        chat_id: str,
        agent_id: str,
        response: str | None = None,
        error: str | None = None,
        expected_version: int | None = None,
    ) -> PlanSnapshot:
        target = _as_uuid(step_id, "step_id")

        def finish(plan: PlanSnapshot) -> PlanSnapshot:
            step = _find_step(plan, target)
            _require_step_running(step)
            update: dict[str, Any] = {
                "status": status,
                "completed_at": utc_now(),
                "error": error,
            }
            if response is not None:
                update["response"] = response
            return _replace_step(plan, step.model_copy(update=update))

        return await self._transition(
            plan_id,
            user_id=user_id,
            chat_id=chat_id,
            agent_id=agent_id,
            expected_version=expected_version,
            allowed={PlanStatus.RUNNING},
            mutation=finish,
        )

    async def _transition(
        self,
        plan_id: UUID | str,
        *,
        user_id: str,
        chat_id: str,
        agent_id: str,
        expected_version: int | None,
        allowed: set[PlanStatus],
        mutation: SnapshotMutation,
    ) -> PlanSnapshot:
        _validate_owner(user_id, chat_id, agent_id)
        async with self._lock:
            connection = await self._connection_unlocked()
            plan = await self._load_owned_unlocked(
                connection, plan_id, user_id, chat_id, agent_id
            )
            if expected_version is not None and plan.version != expected_version:
                raise PlanConflictError(
                    f"expected plan version {expected_version}, found {plan.version}"
                )
            if plan.status not in allowed:
                names = ", ".join(sorted(status.value for status in allowed))
                raise InvalidTransitionError(
                    f"plan cannot transition from {plan.status.value}; expected {names}"
                )

            changed = mutation(plan)
            # Mutation helpers intentionally do not handle bookkeeping.
            changed = changed.model_copy(
                update={"version": plan.version + 1, "updated_at": utc_now()}
            )
            # model_copy does not revalidate in Pydantic v2; serialization and
            # re-validation catches accidental invalid internal mutations.
            changed = PlanSnapshot.model_validate_json(changed.model_dump_json())
            try:
                cursor = await connection.execute(
                    """
                    UPDATE plans
                    SET status = ?, revision = ?, version = ?,
                        snapshot_json = ?, updated_at = ?
                    WHERE plan_id = ? AND version = ?
                    """,
                    (
                        changed.status.value,
                        changed.revision,
                        changed.version,
                        changed.model_dump_json(),
                        changed.updated_at.isoformat(),
                        str(changed.id),
                        plan.version,
                    ),
                )
                if cursor.rowcount != 1:
                    await connection.rollback()
                    raise PlanConflictError(
                        "plan changed while this transition was in progress"
                    )
                await connection.commit()
            except sqlite3.IntegrityError as exc:
                await connection.rollback()
                raise PlanConflictError(
                    "the transition conflicts with another active plan"
                ) from exc
            return changed

    async def _connection_unlocked(self) -> aiosqlite.Connection:
        if self._connection is not None:
            return self._connection

        self._database.parent.mkdir(parents=True, exist_ok=True)
        connection = await aiosqlite.connect(str(self._database))
        connection.row_factory = aiosqlite.Row
        try:
            await connection.execute("PRAGMA journal_mode=WAL")
            await connection.execute("PRAGMA foreign_keys=ON")
            await connection.execute("PRAGMA busy_timeout=5000")
            await connection.executescript(SCHEMA)
            await self._recover_interrupted_unlocked(connection)
            await connection.commit()
        except BaseException:
            await connection.close()
            raise
        self._connection = connection
        return connection

    async def _recover_interrupted_unlocked(
        self, connection: aiosqlite.Connection
    ) -> None:
        cursor = await connection.execute(
            "SELECT snapshot_json FROM plans WHERE status = 'running'"
        )
        rows = await cursor.fetchall()
        for row in rows:
            plan = PlanSnapshot.model_validate_json(row["snapshot_json"])
            now = utc_now()
            steps: list[PlanStepSnapshot] = []
            for step in plan.steps:
                if step.status is StepStatus.RUNNING:
                    step = step.model_copy(
                        update={
                            "status": StepStatus.FAILED,
                            "error": "выполнение прервано перезапуском приложения",
                            "completed_at": now,
                        }
                    )
                elif step.status is StepStatus.PENDING:
                    step = step.model_copy(
                        update={
                            "status": StepStatus.BLOCKED,
                            "error": "шаг не запущен повторно после перезапуска приложения",
                            "completed_at": now,
                        }
                    )
                steps.append(step)
            recovered = plan.model_copy(
                update={
                    "status": PlanStatus.FAILED,
                    "steps": steps,
                    "version": plan.version + 1,
                    "error": "выполнение плана прервано перезапуском приложения",
                    "updated_at": now,
                    "completed_at": now,
                }
            )
            recovered = PlanSnapshot.model_validate_json(
                recovered.model_dump_json()
            )
            await connection.execute(
                """
                UPDATE plans
                SET status = ?, version = ?, snapshot_json = ?, updated_at = ?
                WHERE plan_id = ? AND version = ?
                """,
                (
                    recovered.status.value,
                    recovered.version,
                    recovered.model_dump_json(),
                    recovered.updated_at.isoformat(),
                    str(recovered.id),
                    plan.version,
                ),
            )

    async def _load_owned_unlocked(
        self,
        connection: aiosqlite.Connection,
        plan_id: UUID | str,
        user_id: str,
        chat_id: str,
        agent_id: str,
    ) -> PlanSnapshot:
        _validate_owner(user_id, chat_id, agent_id)
        identifier = _as_uuid(plan_id, "plan_id")
        cursor = await connection.execute(
            """
            SELECT snapshot_json FROM plans
            WHERE plan_id = ? AND user_id = ? AND chat_id = ? AND agent_id = ?
            """,
            (str(identifier), user_id, chat_id, agent_id),
        )
        row = await cursor.fetchone()
        if row is None:
            # Deliberately do not reveal whether another owner has this UUID.
            raise PlanNotFoundError(f"plan {identifier} was not found")
        return PlanSnapshot.model_validate_json(row["snapshot_json"])


PlanStore = SQLitePlanStore


def _snapshot_row(plan: PlanSnapshot) -> tuple[Any, ...]:
    return (
        str(plan.id),
        plan.user_id,
        plan.chat_id,
        plan.agent_id,
        plan.status.value,
        plan.revision,
        plan.version,
        plan.model_dump_json(),
        plan.created_at.isoformat(),
        plan.updated_at.isoformat(),
    )


def _new_step(draft_step: Any, position: int) -> PlanStepSnapshot:
    return PlanStepSnapshot(
        id=draft_step.id,
        position=position,
        title=draft_step.title,
        description=draft_step.description,
        completion_criteria=draft_step.completion_criteria,
        evidence_mode=draft_step.evidence_mode,
        required_tools=list(draft_step.required_tools),
        expected_artifacts=list(draft_step.expected_artifacts),
        depends_on=list(draft_step.depends_on),
        metadata=dict(draft_step.metadata),
        status=StepStatus.PENDING,
    )


def _advance(plan: PlanSnapshot, **updates: Any) -> PlanSnapshot:
    return plan.model_copy(update=updates)


def _replace_step(plan: PlanSnapshot, changed: PlanStepSnapshot) -> PlanSnapshot:
    return plan.model_copy(
        update={
            "steps": [
                changed if step.id == changed.id else step for step in plan.steps
            ]
        }
    )


def _find_step(plan: PlanSnapshot, step_id: UUID) -> PlanStepSnapshot:
    for step in plan.steps:
        if step.id == step_id:
            return step
    raise PlanNotFoundError(f"step {step_id} was not found in plan {plan.id}")


def _require_step_running(step: PlanStepSnapshot) -> None:
    if step.status is not StepStatus.RUNNING:
        raise InvalidTransitionError(
            f"step {step.id} must be running, found {step.status.value}"
        )


def _as_uuid(value: UUID | str, field: str) -> UUID:
    if isinstance(value, UUID):
        return value
    try:
        return UUID(value)
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"{field} must be a UUID") from exc


def _validate_owner(user_id: str, chat_id: str, agent_id: str) -> None:
    if not all(isinstance(value, str) for value in (user_id, chat_id, agent_id)):
        raise TypeError("user_id, chat_id, and agent_id must be strings")
    if not user_id or not chat_id or not agent_id:
        raise ValueError("user_id, chat_id, and agent_id must not be empty")


__all__ = [
    "InvalidTransitionError",
    "PlanConflictError",
    "PlanNotFoundError",
    "PlanStore",
    "PlanStoreError",
    "SQLitePlanStore",
]
