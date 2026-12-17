"""ReAct prompts and verbatim LOOP 1-shot template for AppWorld."""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from .action_parser import format_clean_code_block

APPWORLD_SYSTEM_PROMPT = """You are solving a task in AppWorld using Python and the available app APIs.
Respond on each turn with exactly one fenced Python code block. Omit any surrounding prose.
The environment executes your code, preserves Python variables across turns, and returns the output.
Execution output per turn is capped (~3,000 tokens in evaluation); long outputs are truncated. Use print(...) concisely: never raw-print full lists/JSON or batch multiple large API docs in one turn. Print len(results) with compact fields/slices (e.g. [(x.get("id"), x.get("title") or x.get("name")) for x in results[:10]]) and filter in Python first.
Start with apis.api_docs.show_app_descriptions(), then show_api_descriptions(app_name=...) and show_api_doc(app_name=..., api_name=...) as needed.
Paginated APIs (e.g. page_index, page_limit): loop over all pages until empty.
Use apis.supervisor.show_profile() and apis.supervisor.show_account_passwords() when user identity or credentials are needed.
Use each observation to choose the next action.
When you have finished the task, call apis.supervisor.complete_task(status="success") — if the task asks for a specific answer (e.g. a title, name, or number), pass ONLY the exact concise value (bare number or exact string, not a full sentence) via apis.supervisor.complete_task(answer=..., status="success")."""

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

LOOP_SYSTEM_PROMPT = (
    "When you receive a tool call response, use the output to format an answer "
    "to the original user question.\n\n"
    "You are a helpful assistant with tool calling capabilities."
)

PromptStyle = Literal["default", "overflow_guard"]
TruncationFeedback = Literal["default", "actionable"]

OBSERVATION_TRUNCATION_MESSAGE = (
    "\n...\nExecution output is too long and is not fully shown."
)

OBSERVATION_TRUNCATION_ACTIONABLE_MESSAGE = (
    "\n...\n[OUTPUT TRUNCATED at 3000 tokens]\n"
    "The visible records are incomplete. Inspect the saved Python variable using "
    "counts, selected fields, filtering, or small slices (e.g. len(x), x[:5]). "
    "Do not repeat the same full print or replay state-changing operations."
)

LOOP_OVERFLOW_GUARD_APPENDIX = """

(9) Execution output is limited to 3,000 tokens per turn; longer outputs are truncated and hide remaining records. Always save API results in Python variables before inspecting them (variables persist across turns). Never print entire collections, large nested objects, or multiple large API docs in one turn. Filter and aggregate in Python first, and print only counts, keys, relevant fields, or small slices—for example:
```python
print(len(playlists), list(playlists[0].keys()) if playlists else [])
matches = [p for p in playlists if p.get("is_public")]
print(len(matches), [(p["playlist_id"], p["title"]) for p in matches[:5]])
```
If an output is ever truncated, do not repeat the same print; re-inspect the already-saved variable with tighter filtering or small slices."""


def resolve_truncation_marker(truncation_feedback: TruncationFeedback = "default") -> str:
    """Return the truncation marker string for the selected feedback mode."""
    if truncation_feedback == "default":
        return OBSERVATION_TRUNCATION_MESSAGE
    if truncation_feedback == "actionable":
        return OBSERVATION_TRUNCATION_ACTIONABLE_MESSAGE
    raise ValueError(
        f"Unsupported truncation_feedback {truncation_feedback!r}; "
        "expected 'default' or 'actionable'."
    )

DEFAULT_SUPERVISOR: dict[str, str] = {
    "first_name": "Alex",
    "last_name": "Morgan",
    "email": "alex.morgan@example.com",
    "phone_number": "555-0100",
}

DEFAULT_TASK_DATE = "2023-05-18T12:00:00"

LOOP_APP_DESCRIPTIONS = """[
 {
  "name": "api_docs",
  "description": "An app to search and explore API documentation."
 },
 {
  "name": "supervisor",
  "description": "An app to access supervisor's personal information, account credentials, addresses, payment cards, and manage the assigned task."
 },
 {
  "name": "amazon",
  "description": "An online shopping app to buy products and manage orders, returns, etc."
 },
 {
  "name": "phone",
  "description": "An app to find and manage contact information for friends, family members, etc., send and receive messages, and manage alarms."
 },
 {
  "name": "file_system",
  "description": "A file system app to create and manage files and folders."
 },
 {
  "name": "spotify",
  "description": "A music streaming app to stream songs and manage song, album and playlist libraries."
 },
 {
  "name": "venmo",
  "description": "A social payment app to send, receive and request money to and from others."
 },
 {
  "name": "gmail",
  "description": "An email app to draft, send, receive, and manage emails."
 },
 {
  "name": "splitwise",
  "description": "A bill splitting app to track and split expenses with people."
 },
 {
  "name": "simple_note",
  "description": "A note-taking app to create and manage notes"
 },
 {
  "name": "todoist",
  "description": "A task management app to manage todo lists and collaborate on them with others."
 }
]"""

# Verbatim 1-shot ReAct prompt template from apple/ml-loop (react_template.py).
LOOP_PROMPT_TEMPLATE = r"""
SYSTEM:
When you receive a tool call response, use the output to format an answer to the original user question.

You are a helpful assistant with tool calling capabilities.

USER:
I am your supervisor and you are a super intelligent AI Assistant whose job is to achieve my day-to-day tasks completely autonomously.

To do this, you will need to interact with app/s (e.g., spotify, venmo etc) using their associated APIs on my behalf. For this you will undertake a *multi-step conversation* using a python REPL environment. That is, you will write the python code and the environment will execute it and show you the result, based on which, you will write python code for the next step and so on, until you've achieved the goal. This environment will let you interact with app/s using their associated APIs on my behalf.

Here are three key APIs that you need to know to get more information

# To get a list of apps that are available to you.

```python
print(apis.api_docs.show_app_descriptions())
```

# To get the list of apis under any app listed above, e.g. spotify

```python
print(apis.api_docs.show_api_descriptions(app_name='spotify'))
```

# To get the specification of a particular api, e.g. spotify app's login api

```python
print(apis.api_docs.show_api_doc(app_name='spotify', api_name='login'))
```

Each code execution will produce an output that you can use in subsequent calls. Using these APIs, you can now generate code, that I will execute, to solve the task. Let's start with the task

My name is: {{ main_user.first_name }} {{ main_user.last_name }}. My personal email is {{ main_user.email }} and phone number is {{ main_user.phone_number }}.
Task: How many playlists do I have in Spotify?

ASSISTANT:
Okay. Lets first find which APIs are available to use in Spotify.
Code:
```python
print(apis.api_docs.show_api_descriptions(app_name='spotify'))
```

USER:
Output:
```
[
 ...
 "login : Login to your account.",
 "logout : Logout from your account.",
 ...
]
```


ASSISTANT:
Okay. Looks like I can use the `login` api. Lets find its specifications.

Code:
```python
print(apis.api_docs.show_api_doc(app_name='spotify', api_name='login'))
```


USER:
Output:
```
{
 "app_name": "spotify",
 "api_name": "login",
 "path": "/auth/token",
 "method": "POST",
 "description": "Login to your account.",
 "parameters": [
  {
   "name": "username",
   "type": "string",
   "required": true,
   "description": "Your account email.",
   "default": null,
   "constraints": []
  },
  {
   "name": "password",
   "type": "string",
   "required": true,
   "description": "Your account password.",
   "default": null,
   "constraints": []
  }
 ],
 "response_schemas": {
  "success": {
   "token_type": "string",
   "access_token": "string"
  },
  "failure": {
   "message": "string"
  }
 }
}
```


ASSISTANT:
I need the supervisor's username and password. Lets see if any app can help me get that.

Code:
```python
print(apis.api_docs.show_app_descriptions())
```


USER:
Output:
```
{{ app_descriptions }}
```


ASSISTANT:
Looks like the supervisor app could help me with that.

Code:
```python
print(apis.api_docs.show_api_descriptions(app_name='supervisor'))
```


USER:
Output:
```
[
  ...
  "show_account_passwords : Show your supervisor's account passwords."
  ...
]
```


ASSISTANT:
I can use `show_account_passwords` to get the passwords. So I will call that and save it in a variable for future reference.
Code:
```python
passwords=apis.supervisor.show_account_passwords()
print(passwords)
```


USER:
Output:
```
[
  {
    "account_name": "spotify",
    "password": "dummy_spotify_pass"
  },
  {
    "account_name": "file_system",
    "password": "dummy_fs_pass"
  }
]
```


ASSISTANT:
So the Spotify password is an entry in the `passwords` list with the account_name=spotify. I can use it to login now with the provided email address: {{ main_user.email }}.

Code:
 ```python
spotify_password = [account_password["account_name"] == "spotify" for account_password in passwords][0]["password"]
login_result = apis.spotify.login(username='{{ main_user.email }}', password=spotify_password)
print(login_result)
```


USER:
Output:
```
{
 "token_type": "Bearer",
 "access_token": "fake_access_token"
}
```


ASSISTANT:
First, let's check the available APIs for the Spotify app.
Code:
```python
print(apis.api_docs.show_api_descriptions(app_name='spotify'))
```


USER:
Output:
```
[
...
{
  "name": "show_playlist_library",
  "description": "Get a list of playlists in the user's playlist library."
},
{
  "name": "show_playlist",
  "description": "Get detailed information about a specific playlist. You can view your own playlists or others' playlists if they are public."
 },
...
]
```


ASSISTANT:
The `show_playlist_library` API seems to be the one we need. Let's check its specifications.
Code:
```python
print(apis.api_docs.show_api_doc(app_name='spotify', api_name='show_playlist_library'))
```


USER:
Output:
```
{
 "app_name": "spotify",
 "api_name": "show_playlist_library",
 "path": "/private_playlists",
 "method": "GET",
 "description": "Get a list of playlists in the user's playlist library.",
 "parameters": [
  {
   "name": "access_token",
   "type": "string",
   "required": true,
   "description": "Access token obtained from spotify app login.",
   "default": null,
   "constraints": []
  },
  {
   "name": "page_index",
   "type": "integer",
   "required": false,
   "description": "The index of the page to retrieve.",
   "default": 0,
   "constraints": [
    "value >= 0.0"
   ]
  },
  {
   "name": "page_limit",
   "type": "integer",
   "required": false,
   "description": "The maximum number of results to return per page.",
   "default": 5,
   "constraints": [
    "value >= 1.0, <= 20.0"
   ]
  },
  {
   "name": "is_public",
   "type": "boolean",
   "required": false,
   "description": "Whether to show public playlists or private playlists.",
   "default": null,
   "constraints": []
  }
 ],
 "response_schema": [
  {
   "title": "string",
   "created_at": "2019-01-01T00:00:00",
   "is_public": true,
   "rating": 0.0,
   "like_count": 1,
   "owner_email": "user@example.com",
   "playlist_id": 1,
   "song_ids": [
    1
   ]
  }
 ]
}
```


ASSISTANT:
I need to page through all the playlists to get the list of playlists and save it in `playlists`.
Code:
```python
page_index = 0
playlists = []
while page_index < 10:
  playlist_page = apis.spotify.show_playlist_library(access_token=spotify_access_token, page_index=page_index, page_limit=20)
  if playlist_page:
    playlists.extend(playlist_page)
    page_index += 1
  else:
    break
num_playlists = len(playlists)
print(num_playlists)

```

USER:
Output:
```
23
```


ASSISTANT:
Now that the task is completed, I can call apis.supervisor.complete_task(). Since this task has an answer to be returned, I will pass that as an argument.

Code:
```python
apis.supervisor.complete_task(answer=num_playlists)
```


USER:
Output:
Marked the active task complete.


----------------------------------------------

USER:
**Key instructions**:
(1) Make sure to end code blocks with ``` followed by a newline(
).

(2) Remember you can use the variables in your code in subsequent code blocks.

(3) Remember that the email addresses, access tokens and variables (e.g. spotify_password) in the example above are not valid anymore.

(4) You can use the "supervisor" app to get information about my accounts and use the "phone" app to get information about friends and family.

(5) Always look at API specifications (using apis.api_docs.show_api_doc) before calling an API.

(6) Write small chunks of code and only one chunk of code in every step. Make sure everything is working correctly before making any irreversible change.

(7) Many APIs return items in "pages". Make sure to run through all the pages by looping over `page_index`. For requests that support `page_limit` prefer the upper limit as it reduces the execution time.

(8) Once you have completed the task, make sure to call apis.supervisor.complete_task(). If the task asked for some information, return it as the answer argument, i.e. call apis.supervisor.complete_task(answer=<answer>). Many tasks do not require an answer, so in those cases, just call apis.supervisor.complete_task() i.e. do not pass any argument.

USER:
Using these APIs, now generate code to solve the actual task:

Today's date is: {{ date }}
My name is: {{ main_user.first_name }} {{ main_user.last_name }}. My personal email is {{ main_user.email }} and phone number is {{ main_user.phone_number }}.
Task: {{ input_str }}
"""

_ROLE_HEADER_RE = re.compile(r"^(USER|ASSISTANT|SYSTEM):\n", re.MULTILINE)


def _parse_template_messages(template: str) -> tuple[tuple[str, str], ...]:
    source = template.lstrip()
    matches = list(_ROLE_HEADER_RE.finditer(source))
    if not matches or matches[0].start() != 0:
        raise ValueError("LOOP prompt template must start with a role header")
    parsed: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        role = match.group(1).lower()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(source)
        parsed.append((role, source[start:end].rstrip("\n")))
    return tuple(parsed)


_LOOP_TEMPLATE_MESSAGES = _parse_template_messages(LOOP_PROMPT_TEMPLATE)


def _resolve_supervisor(supervisor: Mapping[str, Any] | None) -> dict[str, str]:
    resolved = dict(DEFAULT_SUPERVISOR)
    if supervisor:
        for key in resolved:
            value = supervisor.get(key)
            if value is not None and str(value).strip():
                resolved[key] = str(value)
    return resolved


def _resolve_date(date: Any) -> str:
    if date is None:
        return DEFAULT_TASK_DATE
    if hasattr(date, "isoformat"):
        try:
            return str(date.isoformat(timespec="seconds"))
        except TypeError:
            return str(date.isoformat())
    text = str(date).strip()
    return text or DEFAULT_TASK_DATE


def _resolve_app_descriptions(
    app_descriptions: str | Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> str:
    if app_descriptions is None:
        return LOOP_APP_DESCRIPTIONS
    if isinstance(app_descriptions, str):
        return app_descriptions if app_descriptions.strip() else LOOP_APP_DESCRIPTIONS
    if isinstance(app_descriptions, Mapping):
        if not app_descriptions:
            return LOOP_APP_DESCRIPTIONS
        return json.dumps(
            [{"name": str(k), "description": str(v)} for k, v in app_descriptions.items()],
            indent=1,
        )
    items = list(app_descriptions)
    return json.dumps(items, indent=1) if items else LOOP_APP_DESCRIPTIONS


def format_appworld_observation(
    observation: str, *, use_loop_format: bool = True
) -> str:
    """Wrap raw AppWorld execution output to match the LOOP 1-shot demo turns."""
    if not use_loop_format:
        return observation
    return f"Output:\n```\n{observation}\n```"


def unwrap_loop_observation(observation: str) -> tuple[str, bool]:
    """Strip a single LOOP ``Output:`` fenced wrapper when present."""
    match = re.fullmatch(
        r"Output:\r?\n```\r?\n(.*?)\r?\n```\s*", observation, flags=re.DOTALL
    )
    if match:
        return match.group(1), True
    return observation, False


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


def _decode_tokens(tokenizer: Any, token_ids: Sequence[int]) -> str:
    decode = getattr(tokenizer, "decode", None)
    if decode is None:
        raise TypeError("Tokenizer must implement decode() to truncate observations")
    try:
        return decode(list(token_ids), skip_special_tokens=False)
    except TypeError:
        return decode(list(token_ids))


def _trim_boundary(text: str, *, min_ratio: float = 0.5) -> str:
    """Trim to the last newline or space when it retains at least min_ratio of text."""
    if not text:
        return text
    min_keep = int(len(text) * min_ratio)
    cut = text.rfind("\n", min_keep)
    if cut <= 0:
        cut = text.rfind(" ", min_keep)
    return text[:cut] if cut > 0 else text


def truncate_observation_text(
    observation: str,
    max_chars: int,
    *,
    marker: str = OBSERVATION_TRUNCATION_MESSAGE,
) -> tuple[str, bool]:
    """Truncate raw execution output to at most max_chars characters."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    if len(observation) <= max_chars:
        return observation, False
    chosen_marker: str | None = None
    for candidate in (marker, "\n[output truncated]", "…"):
        if candidate and len(candidate) <= max_chars:
            chosen_marker = candidate
            break
    assert chosen_marker is not None
    keep = max_chars - len(chosen_marker)
    if keep <= 0:
        return chosen_marker, True
    kept_text = _trim_boundary(observation[:keep])
    return kept_text + chosen_marker, True


def truncate_observation_by_tokens(
    observation: str,
    tokenizer: Any,
    max_tokens: int,
    *,
    use_loop_format: bool = False,
    marker: str = OBSERVATION_TRUNCATION_MESSAGE,
) -> tuple[str, bool]:
    """Truncate raw observation so its rendered form fits within max_tokens tokens."""
    if (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or max_tokens < 1
    ):
        raise ValueError("max_tokens must be a positive integer")
    rendered = format_appworld_observation(observation, use_loop_format=use_loop_format)
    if len(_encode_no_special(tokenizer, rendered)) <= max_tokens:
        return observation, False

    chosen_marker: str | None = None
    for candidate in (marker, "\n[output truncated]", "…"):
        if not candidate:
            continue
        if (
            len(
                _encode_no_special(
                    tokenizer,
                    format_appworld_observation(
                        candidate, use_loop_format=use_loop_format
                    ),
                )
            )
            <= max_tokens
        ):
            chosen_marker = candidate
            break
        stripped = candidate.lstrip("\n")
        if (
            stripped != candidate
            and len(
                _encode_no_special(
                    tokenizer,
                    format_appworld_observation(
                        stripped, use_loop_format=use_loop_format
                    ),
                )
            )
            <= max_tokens
        ):
            chosen_marker = stripped
            break
    if chosen_marker is None:
        raise ValueError("max_tokens must fit a truncation marker")

    raw_ids = _encode_no_special(tokenizer, observation)
    marker_rendered_len = len(
        _encode_no_special(
            tokenizer,
            format_appworld_observation(chosen_marker, use_loop_format=use_loop_format),
        )
    )
    budget = max(0, max_tokens - marker_rendered_len)
    if budget > 0:
        approx_prefix = _decode_tokens(tokenizer, raw_ids[: min(budget, len(raw_ids))])
        kept_text = _trim_boundary(approx_prefix)
        candidate_raw = kept_text + chosen_marker
        candidate_rendered = format_appworld_observation(
            candidate_raw, use_loop_format=use_loop_format
        )
        if len(_encode_no_special(tokenizer, candidate_rendered)) <= max_tokens:
            return candidate_raw, True

        lo, hi = 0, min(budget, len(raw_ids))
        best_prefix = ""
        while lo <= hi:
            mid = (lo + hi) // 2
            trial_prefix = _decode_tokens(tokenizer, raw_ids[:mid])
            trial_rendered = format_appworld_observation(
                trial_prefix + chosen_marker, use_loop_format=use_loop_format
            )
            if len(_encode_no_special(tokenizer, trial_rendered)) <= max_tokens:
                best_prefix = trial_prefix
                lo = mid + 1
            else:
                hi = mid - 1
        return best_prefix + chosen_marker, True
    return chosen_marker, True


def build_initial_messages(
    task_instruction: str,
    include_fewshot: bool = True,
    *,
    supervisor: Mapping[str, Any] | None = None,
    date: str | None = None,
    app_descriptions: str | Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    prompt_style: PromptStyle = "default",
) -> list[dict[str, str]]:
    """Build the initial AppWorld ReAct conversation (LOOP 1-shot by default)."""
    if prompt_style not in ("default", "overflow_guard"):
        raise ValueError(
            f"Unsupported prompt_style {prompt_style!r}; "
            "expected 'default' or 'overflow_guard'."
        )
    if not include_fewshot:
        return [
            {"role": "system", "content": APPWORLD_SYSTEM_PROMPT},
            {"role": "user", "content": task_instruction},
        ]

    main_user = _resolve_supervisor(supervisor)
    replacements = {
        "{{ main_user.first_name }}": main_user["first_name"],
        "{{ main_user.last_name }}": main_user["last_name"],
        "{{ main_user.email }}": main_user["email"],
        "{{ main_user.phone_number }}": main_user["phone_number"],
        "{{ app_descriptions }}": _resolve_app_descriptions(app_descriptions),
        "{{ date }}": _resolve_date(date),
        "{{ input_str }}": task_instruction,
    }
    messages: list[dict[str, str]] = []
    for role, content in _LOOP_TEMPLATE_MESSAGES:
        rendered = content
        for placeholder, value in replacements.items():
            if placeholder in rendered:
                rendered = rendered.replace(placeholder, value)
        if (
            prompt_style == "overflow_guard"
            and role == "user"
            and rendered.startswith("**Key instructions**:")
        ):
            rendered = rendered + LOOP_OVERFLOW_GUARD_APPENDIX
        messages.append({"role": role, "content": rendered})
    return messages
