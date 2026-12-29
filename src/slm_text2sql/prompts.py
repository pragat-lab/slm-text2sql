from collections.abc import Sequence

SYSTEM_PROMPT = "You translate questions into SQLite queries. Output only the SQL."


def user_message(schema: str, question: str) -> str:
    return f"Schema:\n{schema}\n\nQuestion: {question}"


def build_messages(
    example: dict,
    shots: Sequence[dict] = (),
    include_answer: bool = False,
) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for shot in shots:
        messages.append({"role": "user", "content": user_message(shot["sql_context"], shot["sql_prompt"])})
        messages.append({"role": "assistant", "content": shot["sql"]})

    messages.append({"role": "user", "content": user_message(example["sql_context"], example["sql_prompt"])})

    if include_answer:
        messages.append({"role": "assistant", "content": example["sql"]})

    return messages
