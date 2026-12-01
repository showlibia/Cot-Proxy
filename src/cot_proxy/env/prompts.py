"""ReAct prompts for AppWorld with a LOOP-style one-shot example."""

from .action_parser import format_clean_code_block

APPWORLD_SYSTEM_PROMPT = """You are solving a task in AppWorld using Python and the available app APIs.
Respond on each turn with exactly one fenced Python code block. Omit any surrounding prose.
The environment executes your code, preserves Python variables across turns, and returns the output.
Use print(...) to inspect results. Start with apis.api_docs.show_app_descriptions() to discover apps.
Use apis.api_docs.show_api_descriptions(app_name=...) and apis.api_docs.show_api_doc(app_name=..., api_name=...) to learn the APIs you need.
Many list/search APIs are paginated (e.g. page_index, page_limit); always iterate through all pages until empty so you do not miss items.
Use apis.supervisor.show_profile() and apis.supervisor.show_account_passwords() when user identity or credentials are needed.
Use each observation to choose the next action.
When you have finished the task, call apis.supervisor.complete_task(status="success") — if the task asks for a specific answer (e.g. a title, name, or number), pass ONLY the exact concise value (bare number or exact string, not a full sentence) via apis.supervisor.complete_task(answer=..., status="success"). If the task is impossible, call apis.supervisor.complete_task(status="fail")."""

APPWORLD_FEWSHOT_MESSAGES = (
    {
        "role": "user",
        "content": "Inspect the available apps and then mark the task complete.",
    },
    {
        "role": "assistant",
        "content": format_clean_code_block(
            "print(apis.api_docs.show_app_descriptions())"
        ),
    },
    {
        "role": "user",
        "content": 'Environment output (abridged)\n{"api_docs": "Discover the available APIs", "supervisor": "Manage the current task"}',
    },
    {
        "role": "assistant",
        "content": format_clean_code_block("apis.supervisor.complete_task()"),
    },
)


def build_initial_messages(
    task_instruction: str, include_fewshot: bool = True
) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": APPWORLD_SYSTEM_PROMPT}]
    if include_fewshot:
        messages.extend(message.copy() for message in APPWORLD_FEWSHOT_MESSAGES)
    messages.append({"role": "user", "content": task_instruction})
    return messages
