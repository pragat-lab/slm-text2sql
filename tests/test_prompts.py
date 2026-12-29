from slm_text2sql.prompts import SYSTEM_PROMPT, build_messages

EX = {"sql_context": "CREATE TABLE t (a INT);", "sql_prompt": "Count rows", "sql": "SELECT COUNT(*) FROM t;"}


def test_zero_shot_has_no_answer():
    msgs = build_messages(EX)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT


def test_training_includes_answer():
    msgs = build_messages(EX, include_answer=True)
    assert msgs[-1] == {"role": "assistant", "content": EX["sql"]}


def test_few_shot_adds_turns():
    msgs = build_messages(EX, shots=[EX, EX, EX])
    assert [m["role"] for m in msgs] == ["system"] + ["user", "assistant"] * 3 + ["user"]
