from __future__ import annotations

from contextlib import asynccontextmanager
import hashlib
import hmac
import secrets
from urllib.parse import quote

from chainlit.input_widget import Select, Slider, Switch

import chainlit as cl
from chainlit.server import app, router
from chainlit.types import ThreadDict
from fastapi import HTTPException
from fastapi.responses import FileResponse

from local_agent_chat.bootstrap import create_application
from local_agent_chat.chainlit_data import create_chainlit_data_layer
from local_agent_chat.chainlit_uploads import persist_message_uploads
from local_agent_chat.local_storage import LocalStorageClient
from local_agent_chat.plan_models import PlanSnapshot
from local_agent_chat.plan_service import PlanServiceError
from local_agent_chat.plan_store import PlanConflictError, PlanNotFoundError
from local_agent_chat.runtime import ChatBinding, ToolObservation


application = create_application()
storage = LocalStorageClient(application.settings.blobs_dir)
chainlit_layer = create_chainlit_data_layer(
    application.settings.chainlit_db,
    storage,
)


# Signed, process-lifetime links for in-chat HTML previews. Never expose a
# directory or raw filesystem path supplied by the browser.
_PREVIEW_KEY = secrets.token_bytes(32)


def _preview_signature(chat_id: str, name: str) -> str:
    message = f"{chat_id}\0{name}".encode("utf-8")
    return hmac.new(_PREVIEW_KEY, message, hashlib.sha256).hexdigest()


def _preview_url(chat_id: str, name: str) -> str:
    signature = _preview_signature(chat_id, name)
    return (
        f"/report-preview/{quote(chat_id, safe='')}/"
        f"{quote(name, safe='')}?signature={signature}"
    )


@cl.data_layer
def data_layer():
    return chainlit_layer


@cl.header_auth_callback
async def local_user(_headers):
    """Single-user local-development authentication.

    This deliberately trusts every request that reaches the Chainlit process.
    Keep the development server bound to localhost. Replace this callback with
    real proxy/OAuth/password authentication before exposing the app remotely.
    """
    return cl.User(
        identifier="local-user",
        metadata={
            "role": "local",
            "provider": "local-header",
        },
    )


@cl.set_chat_profiles
async def chat_profiles(_user):
    """Expose registered application agents as immutable per-chat profiles."""
    return [
        cl.ChatProfile(
            name=profile.id,
            display_name=profile.label,
            markdown_description=profile.description,
            default=profile.default,
        )
        for profile in application.registry.profiles()
    ]


def _current_user_id() -> str:
    user = cl.user_session.get("user")
    identifier = getattr(user, "identifier", None)
    if not identifier:
        raise RuntimeError("Authenticated Chainlit user is not available")
    return str(identifier)


def _require_agent(agent_id: str) -> str:
    if not application.registry.has(agent_id):
        raise RuntimeError(f"Chat references an unavailable agent: {agent_id!r}")
    return agent_id


def _new_chat_agent_id() -> str:
    selected = cl.user_session.get("chat_profile")
    if selected is None:
        return application.registry.default_id
    return _require_agent(str(selected))


def _binding(
    *,
    chat_id: str,
    agent_id: str,
    memory_thread_id: str | None = None,
) -> ChatBinding:
    return ChatBinding(
        user_id=_current_user_id(),
        chat_id=chat_id,
        agent_id=_require_agent(agent_id),
        memory_thread_id=memory_thread_id or chat_id,
    )


def _store_binding(binding: ChatBinding) -> None:
    # Keep only JSON-serializable application values in Chainlit's user session.
    # The selected Chainlit chat_profile is UI state; agent_id is our persisted
    # application binding and remains authoritative after a chat is created.
    cl.user_session.set("agent_id", binding.agent_id)
    cl.user_session.set("memory_thread_id", binding.memory_thread_id)


# Analyzer tool selector: UI actions are per-chat and never affect General.
TOOL_LABELS = {
    "inspect_dataset": "Структура датасета",
    "build_eda_report": "HTML EDA-отчёт",
    "list_knowledge_documents": "Документы базы знаний",
    "search_knowledge": "Поиск по документам",
    "list_chat_files": "Список файлов чата",
    "read_chat_file": "Чтение файла",
    "search_past_chats": "Поиск по прошлым чатам",
    "read_past_chat": "Чтение прошлого диалога",
}


def _selected_tool_for_binding(binding: ChatBinding) -> str | None:
    """Read the validated mode for this request. None = normal automatic tools."""
    if binding.agent_id != "analyst":
        return None
    settings = _get_analyst_settings()
    if settings["auto"]:
        return None
    selected = settings["tool"]
    if selected not in application.registry.available_tools("analyst"):
        return None
    return str(selected)


def _analyst_tool_action() -> list[cl.Action]:
    return [
        cl.Action(
            name="analyst_open_tools",
            label="🛠 Инструменты",
            tooltip="Выбрать доступный инструмент аналитика",
            payload={},
        )
    ]


def _analyst_tool_menu() -> list[cl.Action]:
    tool_names = application.registry.available_tools("analyst")
    options = [("auto", "Автоматически (все инструменты)")]
    options.extend((name, TOOL_LABELS.get(name, name)) for name in tool_names)
    return [
        cl.Action(
            name="analyst_select_tool",
            label=label,
            tooltip=f"Режим: {name}",
            payload={"tool": name},
        )
        for name, label in options
    ]


def _analyst_tool_label(name: str | None) -> str:
    if name is None or name == "auto":
        return "Автоматически (все инструменты)"
    return TOOL_LABELS.get(name, name)


def _analyst_selected_from_metadata(metadata: dict) -> str:
    name = metadata.get("analyst_selected_tool", "auto")
    if isinstance(name, str) and (name == "auto" or name in application.registry.available_tools("analyst")):
        return name
    return "auto"


def _require_analyst_chat() -> ChatBinding | None:
    binding = _current_binding()
    return binding if binding.agent_id == "analyst" else None


# Analyst-specific settings live in the UI session and are persisted as thread
# metadata. They never modify General or mutate a shared graph's settings.
DEFAULT_ANALYST_SETTINGS = {
    "tool": "inspect_dataset",
    "auto": True,
    "steps": True,
    "temperature": 0.2,
}


def _clean_analyst_settings(data: dict | None) -> dict:
    data = data if isinstance(data, dict) else {}
    available = set(application.registry.available_tools("analyst"))
    tool = data.get("tool", DEFAULT_ANALYST_SETTINGS["tool"])
    if tool not in available:
        tool = next(iter(application.registry.available_tools("analyst")), "")
    raw_temp = data.get("temperature", 0.2)
    try:
        temperature = round(float(raw_temp), 1)
    except (TypeError, ValueError, OverflowError):
        temperature = 0.2
    if not 0 <= temperature <= 1:
        temperature = 0.2
    return {
        "tool": tool,
        "auto": data.get("auto", True) if isinstance(data.get("auto", True), bool) else True,
        "steps": data.get("steps", True) if isinstance(data.get("steps", True), bool) else True,
        "temperature": temperature,
    }


def _get_analyst_settings() -> dict:
    return _clean_analyst_settings(cl.user_session.get("analyst_settings"))


def _plan_mode_enabled(binding: ChatBinding) -> bool:
    return (
        application.registry.supports_plan_mode(binding.agent_id)
        and cl.user_session.get("plan_mode") is True
    )


def _thread_metadata(binding: ChatBinding) -> dict:
    analyst = binding.agent_id == "analyst"
    settings = _get_analyst_settings() if analyst else {}
    return {
        "agent_id": binding.agent_id,
        "memory_thread_id": binding.memory_thread_id,
        "plan_mode": _plan_mode_enabled(binding),
        "analyst_selected_tool": (
            "auto" if not analyst or settings["auto"] else settings["tool"]
        ),
        "analyst_settings": settings,
    }


async def _persist_chat_settings(binding: ChatBinding) -> None:
    await chainlit_layer.update_thread(
        binding.chat_id,
        metadata=_thread_metadata(binding),
    )


async def _send_chat_settings(binding: ChatBinding) -> None:
    inputs = []
    if application.registry.supports_plan_mode(binding.agent_id):
        inputs.append(
            Switch(
                id="plan_mode",
                label="Режим планирования — согласовать план перед выполнением",
                initial=_plan_mode_enabled(binding),
            )
        )
    if binding.agent_id == "analyst":
        data = _get_analyst_settings()
        names = application.registry.available_tools("analyst")
        inputs.extend([
            Select(
                id="analyst_tool",
                label="Аналитик — инструмент",
                values=list(names),
                initial_value=data["tool"],
            ),
            Switch(id="analyst_auto", label="Автоматический выбор инструментов", initial=data["auto"]),
            Switch(id="analyst_steps", label="Показывать вызовы инструментов", initial=data["steps"]),
            Slider(
                id="analyst_temperature", label="Вариативность ответа",
                min=0, max=1, step=0.1, initial=data["temperature"],
            ),
        ])
    if inputs:
        await cl.ChatSettings(inputs).send()


def _new_analyst_panel() -> cl.CustomElement:
    # JSX is loaded by Chainlit from public/elements/AnalystPanel.jsx.
    # The server owns the canonical settings; the browser sends only candidate values.
    return cl.CustomElement(
        name="AnalystPanel",
        display="inline",
        props={
            "settings": _get_analyst_settings(),
            "tools": [
                {"value": name, "label": TOOL_LABELS.get(name, name)}
                for name in application.registry.available_tools("analyst")
            ],
        },
    )


async def _send_analyst_panel() -> None:
    panel = _new_analyst_panel()
    await cl.Message(
        content="**Панель аналитика** — выбери инструмент и параметры, затем нажми «Применить».",
        elements=[panel],
        actions=_analyst_tool_action(),
    ).send()
    cl.user_session.set("analyst_panel", panel)


def _plan_props(plan: PlanSnapshot) -> dict:
    return {
        "id": str(plan.id),
        "version": plan.version,
        "revision": plan.revision,
        "title": plan.title,
        "objective": plan.objective,
        "status": plan.status.value,
        "error": plan.error,
        "steps": [
            {
                "id": str(step.id),
                "title": step.title,
                "description": step.description,
                "completion_criteria": step.completion_criteria,
                "status": step.status.value,
                "result": step.result,
                "error": step.error,
            }
            for step in plan.steps
        ],
    }


def _new_plan_panel(plan: PlanSnapshot, **identifiers: str) -> cl.CustomElement:
    return cl.CustomElement(
        name="PlanPanel",
        display="inline",
        props={"plan": _plan_props(plan)},
        **identifiers,
    )


async def _send_plan_panel(plan: PlanSnapshot) -> None:
    panel = _new_plan_panel(plan)
    await cl.Message(content="", elements=[panel]).send()
    cl.user_session.set("plan_panel", panel)


async def _update_plan_panel(plan: PlanSnapshot) -> None:
    panel = cl.user_session.get("plan_panel")
    if panel is None:
        await _send_plan_panel(plan)
        return
    panel.props["plan"] = _plan_props(plan)
    await panel.update()


async def _restore_plan_panel(thread: ThreadDict, binding: ChatBinding) -> None:
    if not application.registry.supports_plan_mode(binding.agent_id):
        return
    plan = await application.plan_store.get_latest_plan(
        user_id=binding.user_id,
        chat_id=binding.chat_id,
        agent_id=binding.agent_id,
    )
    if plan is None:
        return
    for item in reversed(thread.get("elements") or []):
        if not isinstance(item, dict):
            continue
        if item.get("type") != "custom" or item.get("name") != "PlanPanel":
            continue
        if not item.get("id") or not item.get("forId"):
            continue
        panel = _new_plan_panel(
            plan,
            id=str(item["id"]),
            for_id=str(item["forId"]),
        )
        cl.user_session.set("plan_panel", panel)
        await panel.update()
        return
    await _send_plan_panel(plan)


def _action_identity(action: cl.Action) -> tuple[str, int] | None:
    payload = action.payload if isinstance(action.payload, dict) else {}
    plan_id = payload.get("plan_id")
    version = payload.get("version")
    if not isinstance(plan_id, str) or not isinstance(version, int):
        return None
    return plan_id, version


async def _owned_action_plan(action: cl.Action, binding: ChatBinding) -> PlanSnapshot | None:
    identity = _action_identity(action)
    if identity is None:
        return None
    plan_id, version = identity
    try:
        plan = await application.plan_store.get_plan(
            plan_id,
            user_id=binding.user_id,
            chat_id=binding.chat_id,
            agent_id=binding.agent_id,
        )
    except (PlanNotFoundError, ValueError):
        return None
    return plan if plan.version == version else None


def _artifact_elements(binding: ChatBinding, artifacts) -> list:
    elements = []
    for item in artifacts:
        elements.append(cl.File(name=item.name, path=str(item.path)))
        if binding.agent_id == "analyst" and item.path.suffix.lower() == ".html":
            elements.append(
                cl.CustomElement(
                    name="HtmlReport",
                    display="inline",
                    props={"mode": "launcher", "filename": item.name},
                )
            )
    return elements


async def _refresh_analyst_panel() -> None:
    panel = cl.user_session.get("analyst_panel")
    if panel is not None:
        panel.props["settings"] = _get_analyst_settings()
        await panel.update()


@cl.action_callback("analyst_save_panel")
async def analyst_save_panel(action: cl.Action) -> None:
    binding = _require_analyst_chat()
    if binding is None:
        return
    if not isinstance(action.payload, dict):
        return
    requested = action.payload
    # Do not accept arbitrary model/tool IDs or settings from the browser.
    if requested.get("tool") not in application.registry.available_tools("analyst"):
        await cl.Message(content="Неизвестный инструмент аналитика.").send()
        return
    if not isinstance(requested.get("auto"), bool) or not isinstance(requested.get("steps"), bool):
        await cl.Message(content="Некорректные параметры аналитика.").send()
        return
    data = _clean_analyst_settings(requested)
    cl.user_session.set("analyst_settings", data)
    await _persist_chat_settings(binding)
    await _refresh_analyst_panel()
    await _send_chat_settings(binding)
    await cl.Message(
        content=(
            "Настройки аналитика применены: "
            f"режим **{'автоматический' if data['auto'] else _analyst_tool_label(data['tool'])}**, "
            f"шаги **{'включены' if data['steps'] else 'скрыты'}**, "
            f"вариативность ответа **{data['temperature']:.1f}**."
        ),
    ).send()


async def _persist_analyst_settings(binding: ChatBinding) -> None:
    await _persist_chat_settings(binding)


@cl.on_settings_update
async def on_settings_update(values: dict) -> None:
    binding = _current_binding()
    if application.registry.supports_plan_mode(binding.agent_id):
        cl.user_session.set("plan_mode", values.get("plan_mode") is True)
    if binding.agent_id == "analyst":
        data = _clean_analyst_settings({
            "tool": values.get("analyst_tool"),
            "auto": values.get("analyst_auto"),
            "steps": values.get("analyst_steps"),
            "temperature": values.get("analyst_temperature"),
        })
        cl.user_session.set("analyst_settings", data)
        await _refresh_analyst_panel()
    await _persist_chat_settings(binding)


def _message_with_uploaded_files(text: str, filenames: tuple[str, ...]) -> str:
    if not filenames:
        return text

    attachment_note = "\n".join(
        [
            "Файлы уже прикреплены к ЭТОМУ сообщению и сохранены в текущем чате.",
            "Не проси пользователя загружать их повторно. Если запрос зависит от их",
            "содержимого, перед ответом используй list_chat_files/read_chat_file:",
            *(f"- {name}" for name in filenames),
        ]
    )
    stripped = text.strip()
    if stripped:
        return f"{stripped}\n\n{attachment_note}"
    return attachment_note


def _current_binding() -> ChatBinding:
    chat_id = cl.context.session.thread_id
    agent_id = cl.user_session.get("agent_id")
    memory_thread_id = cl.user_session.get("memory_thread_id") or chat_id

    if agent_id is None:
        raise RuntimeError("Chat agent binding is not initialized")

    return _binding(
        chat_id=chat_id,
        agent_id=str(agent_id),
        memory_thread_id=str(memory_thread_id),
    )


@cl.on_chat_start
async def on_chat_start() -> None:
    binding = _binding(
        chat_id=cl.context.session.thread_id,
        agent_id=_new_chat_agent_id(),
    )
    _store_binding(binding)
    cl.user_session.set("plan_mode", False)
    cl.user_session.set("analyst_selected_tool", "auto")
    if binding.agent_id == "analyst":
        cl.user_session.set("analyst_settings", dict(DEFAULT_ANALYST_SETTINGS))
    await _send_chat_settings(binding)

    profile = application.registry.profile(binding.agent_id)
    await cl.Message(content=f"Чат запущен. Агент: **{profile.label}**.").send()
    if binding.agent_id == "analyst":
        await _send_analyst_panel()


@cl.on_chat_resume
async def on_chat_resume(thread: ThreadDict) -> None:
    """Reconnect a persisted Chainlit thread to its immutable agent binding."""
    metadata = thread.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}

    chat_id = str(thread["id"])
    persisted_agent = metadata.get("agent_id")

    # Legacy chats created before AgentDefinition v2 have no agent metadata and
    # are attached to the default agent. Unknown persisted ids fail explicitly
    # instead of silently changing the behaviour of an existing conversation.
    agent_id = (
        application.registry.default_id
        if persisted_agent is None
        else _require_agent(str(persisted_agent))
    )

    binding = _binding(
        chat_id=chat_id,
        agent_id=agent_id,
        memory_thread_id=str(metadata.get("memory_thread_id") or chat_id),
    )
    _store_binding(binding)
    persisted_plan_mode = metadata.get("plan_mode") is True
    cl.user_session.set(
        "plan_mode",
        persisted_plan_mode
        if application.registry.supports_plan_mode(binding.agent_id)
        else False,
    )
    if binding.agent_id == "analyst":
        legacy = _analyst_selected_from_metadata(metadata)
        defaults = dict(DEFAULT_ANALYST_SETTINGS)
        if legacy != "auto":
            defaults.update(tool=legacy, auto=False)
        defaults.update(metadata.get("analyst_settings") or {})
        cl.user_session.set("analyst_settings", _clean_analyst_settings(defaults))
        await _send_chat_settings(binding)
        # Reuse a persisted panel if Chainlit supplied its metadata on resume.
        # Avoid adding a duplicate card each time the thread is reopened.
        restored = False
        for item in reversed(thread.get("elements") or []):
            if not isinstance(item, dict):
                continue
            if item.get("type") != "custom" or item.get("name") != "AnalystPanel":
                continue
            if not item.get("id") or not item.get("forId"):
                continue
            panel = cl.CustomElement(
                name="AnalystPanel", display="inline", id=str(item["id"]),
                for_id=str(item["forId"]),
                props=_new_analyst_panel().props,
            )
            cl.user_session.set("analyst_panel", panel)
            await panel.update()
            restored = True
            break
        if not restored:
            await _send_analyst_panel()
    else:
        cl.user_session.set("analyst_selected_tool", "auto")
        await _send_chat_settings(binding)
    await _restore_plan_panel(thread, binding)


@cl.action_callback("analyst_open_tools")
async def analyst_open_tools(_action: cl.Action) -> None:
    # Check the authoritative agent binding, never trust button payloads.
    binding = _require_analyst_chat()
    if binding is None:
        return
    selected = _selected_tool_for_binding(binding)
    await cl.Message(
        content=(
            "**Инструменты аналитика**\n\n"
            f"Текущий режим: **{_analyst_tool_label(selected)}**. "
            "Выбери инструмент для следующих сообщений. "
            "В ручном режиме модель получит только выбранный инструмент."
        ),
        actions=_analyst_tool_menu(),
    ).send()


@cl.action_callback("analyst_select_tool")
async def analyst_select_tool(action: cl.Action) -> None:
    binding = _require_analyst_chat()
    if binding is None:
        return
    selection = action.payload.get("tool")
    allowed = {"auto", *application.registry.available_tools("analyst")}
    if not isinstance(selection, str) or selection not in allowed:
        await cl.Message(content="Недоступный инструмент аналитика.").send()
        return

    data = _get_analyst_settings()
    if selection == "auto":
        data["auto"] = True
    else:
        data.update(tool=selection, auto=False)
    cl.user_session.set("analyst_settings", data)
    await _persist_analyst_settings(binding)
    await _send_chat_settings(binding)
    await _refresh_analyst_panel()
    await cl.Message(
        content=(
            f"Режим аналитика: **{_analyst_tool_label(selection)}**. "
            "Напиши следующий запрос; для возврата к автоматическому "
            "режиму нажми «Инструменты»."
        ),
        actions=_analyst_tool_action(),
    ).send()


@cl.action_callback("analyst_preview_html_report")
async def analyst_preview_html_report(action: cl.Action) -> None:
    """Open only an existing HTML artifact from the current Analyst chat."""
    binding = _require_analyst_chat()
    if binding is None:
        return
    payload = action.payload if isinstance(action.payload, dict) else {}
    name = payload.get("filename")
    if not isinstance(name, str) or not name.lower().endswith(".html"):
        await cl.Message(content="Некорректное имя HTML-отчёта.").send()
        return

    artifacts = await application.artifacts.list_artifacts(binding.chat_id)
    artifact = next(
        (item for item in artifacts if item.name == name and item.path.suffix.lower() == ".html"),
        None,
    )
    if artifact is None:
        await cl.Message(content="Этот HTML-отчёт больше не доступен в текущем чате.").send()
        return

    viewer = cl.CustomElement(
        name="HtmlReport",
        display="inline",
        props={
            "mode": "viewer",
            "filename": artifact.name,
            "url": _preview_url(binding.chat_id, artifact.name),
        },
    )
    await cl.ElementSidebar.set_elements([viewer])
    await cl.ElementSidebar.set_title(artifact.name)


@cl.action_callback("plan_approve")
async def plan_approve(action: cl.Action) -> None:
    binding = _current_binding()
    plan = await _owned_action_plan(action, binding)
    if plan is None or not _plan_mode_enabled(binding):
        await cl.Message(content="План изменился или недоступен. Обнови чат.").send()
        return

    artifacts_before = {
        item.name: item
        for item in await application.artifacts.list_artifacts(binding.chat_id)
    }
    analyst = binding.agent_id == "analyst"
    settings = _get_analyst_settings() if analyst else {}
    try:
        result = await application.plans.approve_and_execute(
            binding,
            plan.id,
            selected_tool=_selected_tool_for_binding(binding),
            temperature=settings.get("temperature") if analyst else None,
            on_state_update=_update_plan_panel,
        )
    except (PlanServiceError, PlanConflictError, ValueError) as error:
        await cl.Message(content=f"Не удалось запустить план: {error}").send()
        return

    artifacts_after = await application.artifacts.list_artifacts(binding.chat_id)
    changed = [
        item
        for item in artifacts_after
        if item.name not in artifacts_before
        or item.size_bytes != artifacts_before[item.name].size_bytes
    ]
    final_response = result.final_response or "Выполнение плана остановлено."
    await application.history.append_turn(
        user_id=binding.user_id,
        chat_id=binding.chat_id,
        agent_id=binding.agent_id,
        user_text=result.objective,
        assistant_text=final_response,
    )
    await cl.Message(
        content=final_response,
        elements=_artifact_elements(binding, changed),
    ).send()


@cl.action_callback("plan_revise")
async def plan_revise(action: cl.Action) -> None:
    binding = _current_binding()
    plan = await _owned_action_plan(action, binding)
    payload = action.payload if isinstance(action.payload, dict) else {}
    request = payload.get("request")
    if plan is None or not _plan_mode_enabled(binding):
        await cl.Message(content="План изменился или недоступен. Обнови чат.").send()
        return
    if not isinstance(request, str) or not request.strip():
        await cl.Message(content="Опиши, что нужно изменить в плане.").send()
        return
    try:
        await application.plans.revise_plan(
            binding,
            plan.id,
            request,
            selected_tool=_selected_tool_for_binding(binding),
            on_state_update=_update_plan_panel,
        )
    except (PlanServiceError, PlanConflictError, ValueError) as error:
        await cl.Message(content=f"Не удалось изменить план: {error}").send()


@cl.action_callback("plan_cancel")
async def plan_cancel(action: cl.Action) -> None:
    binding = _current_binding()
    plan = await _owned_action_plan(action, binding)
    if plan is None:
        await cl.Message(content="План изменился или недоступен. Обнови чат.").send()
        return
    await application.plans.cancel_plan(
        binding,
        plan.id,
        on_state_update=_update_plan_panel,
    )


@cl.on_message
async def on_message(message: cl.Message) -> None:
    binding = _current_binding()

    # The first persisted user message creates the UI thread. Store the agent
    # binding alongside it so resume never depends on the currently selected
    # profile in the browser.
    await chainlit_layer.update_thread(
        binding.chat_id,
        metadata=_thread_metadata(binding),
    )

    uploaded_files = await persist_message_uploads(
        chat_id=binding.chat_id,
        elements=message.elements,
        sandbox=application.files,
        storage=storage,
        session_files=getattr(cl.context.session, "files", None),
    )

    request_text = _message_with_uploaded_files(
        message.content,
        tuple(item.name for item in uploaded_files),
    )

    if _plan_mode_enabled(binding):
        try:
            plan = await application.plans.create_plan(
                binding,
                request_text,
                selected_tool=_selected_tool_for_binding(binding),
            )
        except PlanConflictError:
            await cl.Message(
                content="В этом чате уже есть активный план. Подтверди, измени или отмени его."
            ).send()
            return
        except Exception as error:
            await cl.Message(content=f"Не удалось подготовить план: {error}").send()
            return
        await _send_plan_panel(plan)
        return

    artifacts_before = {
        item.name
        for item in await application.artifacts.list_artifacts(binding.chat_id)
    }

    async def show_tool_step(observation: ToolObservation) -> None:
        step = cl.Step(name=f"Инструмент: {observation.name}", type="tool")
        output = observation.content
        step.output = output[:2000] + ("…" if len(output) > 2000 else "")
        await step.send()

    analyst = binding.agent_id == "analyst"
    settings = _get_analyst_settings() if analyst else {}
    response = await application.runtime.run(
        binding=binding,
        text=request_text,
        selected_tool=_selected_tool_for_binding(binding),
        temperature=settings.get("temperature") if analyst else None,
        on_tool_result=show_tool_step if analyst and settings["steps"] else None,
    )

    artifacts_after = await application.artifacts.list_artifacts(binding.chat_id)
    new_artifacts = [
        item for item in artifacts_after if item.name not in artifacts_before
    ]
    # Preserve the original downloadable artifact. HTML reports produced by
    # Analyst also get a persistent preview control inside the chat message.
    await cl.Message(
        content=response,
        elements=_artifact_elements(binding, new_artifacts),
    ).send()


async def cleanup_chat(chat_id: str) -> None:
    await application.delete_chat(chat_id)


chainlit_layer.chat_cleanup = cleanup_chat


@router.get("/files/{object_key:path}", include_in_schema=False)
async def local_file(object_key: str):
    try:
        path = storage.path_for(object_key)
    except ValueError as error:
        raise HTTPException(status_code=404) from error

    if not path.is_file():
        raise HTTPException(status_code=404)

    return FileResponse(
        path,
        media_type=storage.media_type(object_key),
        filename=path.name,
    )


# Chainlit registers its SPA fallback before loading the user module. Keep this
# route ahead of that catch-all so persisted element URLs return file bytes.
_local_file_route = router.routes.pop()
router.routes.insert(0, _local_file_route)


@router.get("/report-preview/{chat_id}/{report_name}", include_in_schema=False)
async def report_preview(chat_id: str, report_name: str, signature: str = ""):
    """Render an existing chat HTML artifact, never an arbitrary local file.

    The short-lived-in-process HMAC URL is not a substitute for production
    authorization: this v1 app intentionally serves one local user only.
    """
    if (
        not isinstance(signature, str)
        or len(signature) != 64
        or not hmac.compare_digest(signature, _preview_signature(chat_id, report_name))
        or not report_name.lower().endswith(".html")
    ):
        raise HTTPException(status_code=404)

    try:
        artifacts = await application.artifacts.list_artifacts(chat_id)
    except ValueError as error:
        raise HTTPException(status_code=404) from error

    artifact = next(
        (item for item in artifacts if item.name == report_name and item.path.suffix.lower() == ".html"),
        None,
    )
    if artifact is None:
        raise HTTPException(status_code=404)

    return FileResponse(
        artifact.path,
        media_type="text/html; charset=utf-8",
        content_disposition_type="inline",
        headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            # Generated reports need inline styles and base64 graph images, but
            # must not execute any scripts or fetch external resources.
            "Content-Security-Policy": (
                "sandbox; default-src 'none'; style-src 'unsafe-inline'; "
                "img-src data:; frame-ancestors 'self'"
            ),
        },
    )


# As with /files above, register ahead of Chainlit's SPA catch-all route.
_report_preview_route = router.routes.pop()
router.routes.insert(0, _report_preview_route)


async def close_resources() -> None:
    await application.close()
    await storage.close()


# Chainlit owns the ASGI lifespan. Wrap it instead of replacing it so our
# application resources are closed after Chainlit finishes its own shutdown.
if getattr(app.state, "_agent_chat_base_lifespan", None) is None:
    app.state._agent_chat_base_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def agent_chat_lifespan(chainlit_app):
        try:
            async with chainlit_app.state._agent_chat_base_lifespan(
                chainlit_app
            ) as state:
                yield state
        finally:
            cleanup = getattr(chainlit_app.state, "_agent_chat_close_resources", None)

            if cleanup is not None:
                await cleanup()

    app.router.lifespan_context = agent_chat_lifespan


app.state._agent_chat_close_resources = close_resources
