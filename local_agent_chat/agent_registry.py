from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver

AgentBuilder = Callable[..., Any]
ModelFactory = Callable[[], BaseChatModel]
ToolFactory = Callable[[], Sequence[BaseTool]]
CheckpointerProvider = Callable[[], Awaitable[BaseCheckpointSaver]]


@dataclass(frozen=True, slots=True)
class AgentProfile:
    """Presentation-safe metadata for one registred agent."""

    id: str
    label: str
    description: str
    default: bool = False


@dataclass(frozen=True, slots=True)
class AgentCapabilities:
    """Optional application services supported by an agent definition."""

    plan_mode: bool = False


@dataclass(frozen=True, slots=True)
class ToolDescriptor:
    """Presentation-safe tool metadata supplied to the universal planner."""

    name: str
    description: str


@dataclass(frozen=True, slots=True)
class AgentDefinition:
    """Declarative definition used to build one reusable agent graph."""

    profile: AgentProfile
    build: AgentBuilder
    model_factory: ModelFactory
    system_prompt: str
    tools_factory: ToolFactory | None = None
    capabilities: AgentCapabilities = field(default_factory=AgentCapabilities)

    @property
    def id(self) -> str:
        return self.profile.id


class AgentRegistry:
    """Registry and lifecycle owner for colmpiled agent graphs."""

    def __init__(self, *, checkpointer_provider: CheckpointerProvider) -> None:
        self._checkpointer_provider = checkpointer_provider
        self._definitions: dict[str, AgentDefinition] = {}
        self._graphs: dict[tuple[str, str | None, float | None], Any] = {}
        self._default_id: str | None = None
        self._build_lock = asyncio.Lock()

    def register(self, definition: AgentDefinition) -> None:
        agent_id = definition.id.strip()
        if not agent_id:
            raise ValueError("Agent id must not be empty")
        if agent_id != definition.id:
            raise ValueError("Agent id must not contain leading/trailing whitespace")
        if agent_id in self._definitions:
            raise ValueError(f"Agent already registered: {agent_id}")
        if not definition.profile.label.strip():
            raise ValueError(f"Agent label must not be empty: {agent_id}")
        if not definition.system_prompt.strip():
            raise ValueError(f"Agent system prompt must not be empty: {agent_id}")
        if definition.profile.default:
            if self._default_id is not None:
                raise ValueError(
                    "Only one default agent is allowed: "
                    f"{self._default_id!r} is already default"
                )
            self._default_id = agent_id

        self._definitions[agent_id] = definition

    @property
    def default_id(self) -> str:
        if self._default_id is not None:
            return self._default_id
        if self._definitions:
            return next(iter(self._definitions))
        raise RuntimeError("No agents are registered!")

    def profiles(self) -> tuple[AgentProfile, ...]:
        return tuple(definition.profile for definition in self._definitions.values())

    def has(self, agent_id: str) -> bool:
        return agent_id in self._definitions

    def profile(self, agent_id: str) -> AgentProfile:
        definition = self._definitions.get(agent_id)
        if definition is None:
            raise KeyError(f"Unknown agent: {agent_id}")
        return definition.profile

    def available_tools(self, agent_id: str) -> tuple[str, ...]:
        """Return the actual registered tool names (server-side allowlist)."""
        definition = self._definitions.get(agent_id)
        if definition is None:
            raise KeyError(f"Unknown agent: {agent_id}")
        if definition.tools_factory is None:
            return ()
        return tuple(tool.name for tool in definition.tools_factory())

    def supports_plan_mode(self, agent_id: str) -> bool:
        definition = self._definitions.get(agent_id)
        if definition is None:
            raise KeyError(f"Unknown agent: {agent_id}")
        return definition.capabilities.plan_mode

    def tool_descriptors(self, agent_id: str) -> tuple[ToolDescriptor, ...]:
        definition = self._definitions.get(agent_id)
        if definition is None:
            raise KeyError(f"Unknown agent: {agent_id}")
        tools = definition.tools_factory() if definition.tools_factory else ()
        return tuple(
            ToolDescriptor(name=tool.name, description=(tool.description or "").strip())
            for tool in tools
        )

    def system_prompt(self, agent_id: str) -> str:
        definition = self._definitions.get(agent_id)
        if definition is None:
            raise KeyError(f"Unknown agent: {agent_id}")
        return definition.system_prompt

    def create_model(
        self, agent_id: str, *, temperature: float | None = None
    ) -> BaseChatModel:
        definition = self._definitions.get(agent_id)
        if definition is None:
            raise KeyError(f"Unknown agent: {agent_id}")
        model = definition.model_factory()
        if temperature is not None:
            if not 0 <= temperature <= 1:
                raise ValueError("Temperature must be in [0, 1]")
            model = model.model_copy(update={"temperature": round(float(temperature), 1)})
        return model

    async def get(self, agent_id: str, *, selected_tool: str | None = None, temperature: float | None = None) -> Any:
        """Reuse a graph per (agent, tool mode), sharing the same checkpointer."""
        if temperature is not None:
            if agent_id != "analyst" or not 0 <= temperature <= 1:
                raise ValueError("Analyst temperature must be in [0, 1]")
            temperature = round(float(temperature), 1)
        cache_key = (agent_id, selected_tool, temperature)
        graph = self._graphs.get(cache_key)
        if graph is not None:
            return graph

        async with self._build_lock:
            graph = self._graphs.get(cache_key)
            if graph is not None:
                return graph

            definition = self._definitions.get(agent_id)
            if definition is None:
                raise KeyError(f"Unknown agent: {agent_id}")
            if selected_tool is not None and agent_id != "analyst":
                raise ValueError("Manual tool selection is available only for Analyst")

            tools = (
                tuple(definition.tools_factory())
                if definition.tools_factory is not None
                else ()
            )
            prompt = definition.system_prompt
            if selected_tool is not None:
                filtered = tuple(t for t in tools if t.name == selected_tool)
                if len(filtered) != 1:
                    raise ValueError(f"Unknown or ambiguous tool: {selected_tool}")
                tools = filtered
                prompt = (
                    f"{prompt}\n\n"
                    "The user selected an explicit tool through the UI for this turn: "
                    f"{selected_tool}. Only that tool is available. "
                    "If the user supplied the required arguments, use it before answering. "
                    "If an argument is missing, ask for it; never fabricate tool results. "
                    "You must not claim that other unavailable tools were used."
                )

            checkpointer = await self._checkpointer_provider()
            # A per-graph model copy avoids cross-chat race conditions.
            model = self.create_model(agent_id, temperature=temperature)
            graph = definition.build(
                agent_id=definition.id,
                model=model,
                checkpointer=checkpointer,
                system_prompt=prompt,
                tools=tools,
            )
            self._graphs[cache_key] = graph
            return graph

    def clear(self) -> None:
        """Drop compiled graphs before their shared checkpointer is closed."""
        self._graphs.clear()
