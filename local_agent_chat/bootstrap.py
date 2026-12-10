from __future__ import annotations

from dataclasses import dataclass

from .agent_registry import AgentCapabilities, AgentDefinition, AgentRegistry
from .agents import (
    ANALYST_AGENT_PROFILE,
    ANALYST_AGENT_PROMPT,
    GENERAL_AGENT_PROFILE,
    GENERAL_AGENT_PROMPT,
    build_langchain_agent,
)
from .analytics import DataAnalysisService
from .artifacts import ArtifactStore
from .knowledge import SQLiteKnowledgeBase
from .memory import SQLiteAgentMemory
from .models import create_model
from .plan_service import PlanService, PlanServiceLimits
from .plan_store import SQLitePlanStore
from .runtime import AgentRuntime
from .runtime_history import SQLiteRuntimeHistory
from .sandbox_files import SandboxFiles
from .settings import Settings, load_settings
from .tools.analytics import create_analytics_tools
from .tools.chat_files import create_chat_file_tools
from .tools.cross_chat_memory import create_cross_chat_memory_tools
from .tools.knowledge import create_knowledge_tools


@dataclass(frozen=True, slots=True)
class Application:
    settings: Settings
    memory: SQLiteAgentMemory
    history: SQLiteRuntimeHistory
    files: SandboxFiles
    artifacts: ArtifactStore
    knowledge: SQLiteKnowledgeBase
    analytics: DataAnalysisService
    registry: AgentRegistry
    runtime: AgentRuntime
    plan_store: SQLitePlanStore
    plans: PlanService

    async def delete_chat(self, chat_id: str) -> None:
        """Delete application state owned by one Chat."""
        for thread_id in await self.plan_store.list_chat_execution_thread_ids(chat_id):
            await self.memory.delete_thread(thread_id)
        await self.plan_store.delete_chat(chat_id)
        await self.history.delete_chat(chat_id)
        await self.memory.delete_thread(chat_id)
        # Remove source files/artifacts before the RAG index so a concurrent or
        # subsequent retrieval cannot lazily re-index a chat being deleted.
        await self.files.delete_chat(chat_id)
        await self.knowledge.delete_chat(chat_id)

    async def close(self) -> None:
        self.registry.clear()
        await self.plan_store.close()
        await self.history.close()
        await self.memory.close()


def create_application() -> Application:
    settings = load_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    memory = SQLiteAgentMemory(settings.checkpoints_db)
    history = SQLiteRuntimeHistory(settings.runtime_history_db)
    files = SandboxFiles(
        settings.sandboxes_dir,
        max_file_bytes=settings.max_upload_file_bytes,
        max_chat_bytes=settings.max_chat_files_bytes,
    )
    artifacts = ArtifactStore(settings.sandboxes_dir)
    knowledge = SQLiteKnowledgeBase(settings.knowledge_db, files)
    analytics = DataAnalysisService(
        files,
        artifacts,
        max_rows=settings.analyst_max_dataset_rows,
        max_columns=settings.analyst_max_columns,
    )

    registry = AgentRegistry(checkpointer_provider=memory.checkpointer)

    def shared_tools():
        return (
            *create_cross_chat_memory_tools(history),
            *create_chat_file_tools(files),
        )

    def analyst_tools():
        return (
            *shared_tools(),
            *create_knowledge_tools(knowledge),
            *create_analytics_tools(analytics),
        )

    registry.register(
        AgentDefinition(
            profile=GENERAL_AGENT_PROFILE,
            build=build_langchain_agent,
            model_factory=create_model,
            system_prompt=GENERAL_AGENT_PROMPT,
            tools_factory=shared_tools,
        )
    )

    registry.register(
        AgentDefinition(
            profile=ANALYST_AGENT_PROFILE,
            build=build_langchain_agent,
            model_factory=create_model,
            system_prompt=ANALYST_AGENT_PROMPT,
            tools_factory=analyst_tools,
            capabilities=AgentCapabilities(plan_mode=True),
        )
    )

    runtime = AgentRuntime(registry, history)
    plan_store = SQLitePlanStore(settings.plans_db)
    plans = PlanService(
        registry,
        runtime,
        plan_store,
        artifacts=artifacts,
        limits=PlanServiceLimits(
            max_steps=settings.plan_max_steps,
            max_tool_calls_per_step=settings.plan_max_tool_calls,
            wall_timeout_seconds=settings.plan_timeout_seconds,
        ),
        evaluate_reasoning=True,
    )

    return Application(
        settings=settings,
        memory=memory,
        history=history,
        files=files,
        artifacts=artifacts,
        knowledge=knowledge,
        analytics=analytics,
        registry=registry,
        runtime=runtime,
        plan_store=plan_store,
        plans=plans,
    )
