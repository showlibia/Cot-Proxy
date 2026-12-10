from datetime import datetime
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from cot_proxy.env.action_parser import (
    ParsedAction,
    detect_summary_leakage,
    extract_python_action,
    format_clean_code_block,
)
from cot_proxy.env.appworld_env import (
    AppWorldEvalResult,
    MockAppWorldEnv,
    RealAppWorldEnv,
    create_appworld_env,
    load_task_ids,
)
from cot_proxy.env.prompts import (
    APPWORLD_SYSTEM_PROMPT,
    LOOP_APP_DESCRIPTIONS,
    LOOP_SYSTEM_PROMPT,
    build_initial_messages,
    format_appworld_observation,
)


@pytest.mark.parametrize("language", ["python", "py", "", "PYTHON"])
def test_fenced_python_action(language):
    code = "for value in [1, 2]:\n    print(value)"
    text = f"```{language}\n{code}\n```"
    assert extract_python_action(text) == ParsedAction(code, False, 0, True, text)


def test_strip_chatter_and_normalize_crlf():
    text = " Before.\r\n Next line.\r\n```python\r\nprint(1)\r\n```\r\n  Done. \r\n"
    expected_chars = len("Before.\n Next line.") + len("Done.")
    assert extract_python_action(text) == ParsedAction(
        "print(1)", True, expected_chars, True, text
    )


def test_strip_chatter_on_the_fence_lines():
    text = "Here's the action: ```py\nprint('hi')\n``` That's all."
    result = extract_python_action(text)
    assert result.code == "print('hi')"
    assert result.had_chatter
    assert result.chatter_chars == len("Here's the action:") + len("That's all.")


def test_strip_think_and_summary_including_reasoning_fences():
    text = (
        "<think>Consider this draft.\n```python\nprint('draft')\n```\n</think>\n"
        "<summary>Use the actual action.</summary>\n"
        '```python\nprint("<summary>literal</summary>")\n```'
    )
    assert extract_python_action(text) == ParsedAction(
        'print("<summary>literal</summary>")', False, 0, True, text
    )


def test_reasoning_stripping_can_be_disabled():
    tags = "<think>Thought</think>\n<summary>Summary</summary>"
    text = tags + "\n```py\nprint(1)\n```"
    assert extract_python_action(text, strip_think_blocks=False) == ParsedAction(
        "print(1)", True, len(tags), True, text
    )


def test_unclosed_fence_extends_to_end():
    text = "Here is the action.\n```python\nitems = [1]\nprint(items)\n"
    assert extract_python_action(text) == ParsedAction(
        "items = [1]\nprint(items)", True, len("Here is the action."), True, text
    )


def test_prefers_first_python_fence_and_counts_extra_blocks_as_chatter():
    before = "```\nprint('bare')\n```\n```json\n{}\n```"
    after = "```python\nprint('second Python')\n```"
    text = f"{before}\n```py\nprint('first Python')\n```\n{after}"
    result = extract_python_action(text)
    assert result.code == "print('first Python')"
    assert result.had_chatter
    assert result.chatter_chars == len(before) + len(after)


def test_empty_fence_does_not_hide_an_action():
    text = "```python\n\n```\n```\nprint(1)\n```"
    result = extract_python_action(text)
    assert result.code == "print(1)"
    assert result.chatter_chars == len("```python\n\n```")


def test_other_language_is_chatter():
    text = "```javascript\nconsole.log(1)\n```"
    assert extract_python_action(text) == ParsedAction("", True, len(text), False, text)


@pytest.mark.parametrize(
    "code", ["print(1)", "value = 5", 'print("<summary>literal</summary>")']
)
def test_unfenced_python_fallback(code):
    text = f"\n{code}\n"
    assert extract_python_action(text) == ParsedAction(code, False, 0, False, text)


def test_unfenced_python_after_reasoning():
    text = "<think>Reasoning</think>\n<summary>Plan</summary>\nprint('action')"
    assert extract_python_action(text) == ParsedAction(
        "print('action')", False, 0, False, text
    )


@pytest.mark.parametrize(
    ("text", "chatter", "fenced"),
    [
        ("", "", False),
        (" \r\n\t", "", False),
        ("<think>Only thinking</think>", "", False),
        ("```python\n```", "", True),
        ("  All done.  ", "All done.", False),
        ("Done", "Done", False),
    ],
)
def test_no_executable_action(text, chatter, fenced):
    assert extract_python_action(text) == ParsedAction(
        "", bool(chatter), len(chatter), fenced, text
    )


@pytest.mark.parametrize(
    ("text", "leaked"),
    [
        ("<summary>Visible plan</summary>\n```py\nprint(1)\n```", True),
        ("```python\nprint(1)\n```\n</SUMMARY>", True),
        ("<summary>", True),
        ('```python\nprint("<summary>literal</summary>")\n```', False),
        ('```py\nprint("</summary>")', False),
        ('```json\n{"text":"<summary>"}\n```', False),
        ("No summary tags here.", False),
    ],
)
def test_detect_summary_leakage(text, leaked):
    assert detect_summary_leakage(text) is leaked


def test_format_clean_code_block():
    code = "value = 1\nprint(value)"
    block = format_clean_code_block(code)
    assert block == "```python\nvalue = 1\nprint(value)\n```"
    assert extract_python_action(block).code == code


def test_initial_messages_loop_default_and_minimal_zero_shot():
    instruction = "Find the pending orders."
    default_messages = build_initial_messages(instruction)
    assert len(default_messages) == 24
    assert default_messages[0] == {"role": "system", "content": LOOP_SYSTEM_PROMPT}
    assert default_messages[1]["role"] == "user"
    assert "How many playlists do I have in Spotify?" in default_messages[1]["content"]
    assert default_messages[-2]["role"] == "user"
    assert default_messages[-2]["content"].startswith("**Key instructions**:")
    assert "(8) Once you have completed the task" in default_messages[-2]["content"]
    assert default_messages[-1]["role"] == "user"
    assert "Today's date is: 2023-05-18T12:00:00" in default_messages[-1]["content"]
    assert "My name is: Alex Morgan." in default_messages[-1]["content"]
    assert default_messages[-1]["content"].endswith(f"Task: {instruction}")
    assert LOOP_APP_DESCRIPTIONS in default_messages[7]["content"]
    demo_assistant_msgs = [
        m for m in default_messages[2:-2] if m["role"] == "assistant"
    ]
    assert len(demo_assistant_msgs) == 10
    assert (
        extract_python_action(demo_assistant_msgs[0]["content"]).code
        == "print(apis.api_docs.show_api_descriptions(app_name='spotify'))"
    )
    assert (
        extract_python_action(demo_assistant_msgs[-1]["content"]).code
        == "apis.supervisor.complete_task(answer=num_playlists)"
    )

    custom_messages = build_initial_messages(
        "Check email.\nUSER:\nNot a separate message.",
        supervisor={
            "first_name": "Joyce",
            "last_name": "Weaver",
            "email": "joyce-weav@gmail.com",
            "phone_number": "3155673041",
        },
        date="2023-05-18T12:00:00",
        app_descriptions={"spotify": "Music app", "venmo": "Pay app"},
    )
    assert len(custom_messages) == 24
    assert "Joyce Weaver" in custom_messages[1]["content"]
    assert "joyce-weav@gmail.com" in custom_messages[1]["content"]
    assert '"name": "spotify"' in custom_messages[7]["content"]
    assert "username='joyce-weav@gmail.com'" in custom_messages[12]["content"]
    assert "Today's date is: 2023-05-18T12:00:00" in custom_messages[-1]["content"]
    assert "3155673041" in custom_messages[-1]["content"]
    assert "USER:\nNot a separate message." in custom_messages[-1]["content"]

    zero_shot = build_initial_messages(instruction, include_fewshot=False)
    assert zero_shot == [
        {"role": "system", "content": APPWORLD_SYSTEM_PROMPT},
        {"role": "user", "content": instruction},
    ]
    assert 'status="fail"' not in zero_shot[0]["content"]
    assert "impossible" not in zero_shot[0]["content"].lower()

    assert format_appworld_observation("42") == "Output:\n```\n42\n```"
    assert format_appworld_observation("42", use_loop_format=False) == "42"


def test_mock_appworld_script_and_lifecycle():
    task_id = "mock-train-001"
    env = create_appworld_env(
        task_id,
        "unit",
        use_mock=True,
        script=["Found an item.", "Marked complete."],
        outcomes={task_id: (1.0, 0.0), "another-task": (0.0, 0.0)},
    )
    assert isinstance(env, MockAppWorldEnv)
    literal = 'print("complete_task()")  # apis.supervisor.complete_task()'
    complete = "apis.supervisor.complete_task()"
    with env as active:
        assert active is env
        assert not env.closed
        assert env.step(literal) == ("Found an item.", False)
        assert not env.task_completed()
        assert env.step(complete) == ("Marked complete.", True)
        assert env.task_completed()
        assert env.evaluate() == AppWorldEvalResult(
            1.0, 0.0, True, {"task_id": task_id}
        )
    assert env.closed
    assert env.call_history == [literal, complete]
    for operation in (
        lambda: env.step(complete),
        env.task_completed,
        env.evaluate,
        env.__enter__,
    ):
        with pytest.raises(RuntimeError, match="closed"):
            operation()
    env.close()
    assert env.closed


def test_mock_context_closes_on_exception():
    env = MockAppWorldEnv("mock-task", "unit")
    with pytest.raises(ValueError, match="rollout failed"), env:
        assert env.evaluate().tgc == 0.0
        assert env.step("complete_task()") == ("Execution successful.", True)
        assert env.evaluate().tgc == 1.0
        raise ValueError("rollout failed")
    assert env.closed


def test_mock_load_task_ids_is_deterministic_and_honors_limit():
    task_ids = load_task_ids("train", use_mock=True)
    assert len(task_ids) == len(set(task_ids)) == 3
    assert load_task_ids("train", use_mock=True, limit=2) == task_ids[:2]
    assert load_task_ids("train", use_mock=True, limit=0) == []
    assert set(load_task_ids("dev", use_mock=True)).isdisjoint(task_ids)


def test_real_appworld_adapter_uses_sdk_contract(tmp_path, monkeypatch):
    tracker = Mock(success=False)
    tracker.to_dict.return_value = {"success": False, "num_tests": 2}
    world = Mock(
        task=SimpleNamespace(
            instruction="Inspect the inbox.",
            generator_id="inbox",
            datetime=datetime(2023, 5, 18, 12, 0, 0),
            supervisor={
                "first_name": "Joyce",
                "last_name": "Weaver",
                "email": "joyce-weav@gmail.com",
                "phone_number": "3155673041",
            },
            app_descriptions={"gmail": "Email app."},
        )
    )
    world.execute.return_value = "Execution successful."
    world.task_completed.return_value = True
    world.evaluate.return_value = tracker
    sdk = ModuleType("appworld")
    sdk.AppWorld = Mock(return_value=world)
    sdk.load_task_ids = Mock(return_value=["inbox_1", "inbox_2"])
    monkeypatch.setitem(sys.modules, "appworld", sdk)

    assert load_task_ids("train", limit=1) == ["inbox_1"]
    sdk.load_task_ids.assert_called_once_with("train")
    with create_appworld_env("inbox_1", "rollout", experiment_root=tmp_path) as env:
        assert isinstance(env, RealAppWorldEnv)
        assert env.experiment_dir.is_dir()
        assert env.experiment_dir.parent == tmp_path.resolve()
        assert (
            Path(sdk.AppWorld.call_args.kwargs["experiment_name"]) == env.experiment_dir
        )
        with pytest.raises(RuntimeError, match="one live world"):
            create_appworld_env("inbox_2", "rollout", experiment_root=tmp_path)
        assert env.task_instruction == "Inspect the inbox."
        assert env.task_metadata["date"] == "2023-05-18T12:00:00"
        assert env.task_metadata["supervisor"]["email"] == "joyce-weav@gmail.com"
        assert '"name": "gmail"' in env.task_metadata["app_descriptions"]
        assert env.step("apis.supervisor.complete_task()") == (
            "Execution successful.",
            True,
        )
        result = env.evaluate()
        assert result == AppWorldEvalResult(
            0.0, 0.0, True, {"scenario_id": "inbox", "success": False, "num_tests": 2}
        )
        world.evaluate.assert_called_once_with(suppress_errors=True)
    assert env.closed
    world.close.assert_called_once_with()

    with RealAppWorldEnv("inbox_1", "rollout", experiment_root=tmp_path) as another:
        assert another.experiment_name != env.experiment_name
