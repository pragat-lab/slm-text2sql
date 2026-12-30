from slm_text2sql.prompts import build_messages

IGNORE_INDEX = -100  # PyTorch's "don't grade this token"


def encode_example(example: dict, tokenizer, max_length: int) -> dict[str, list[int]]:
    """Turn one row into tokens + labels, grading only the answer."""
    prompt = tokenizer.apply_chat_template(
        build_messages(example), tokenize=False, add_generation_prompt=True
    )
    full = tokenizer.apply_chat_template(
        build_messages(example, include_answer=True), tokenize=False
    )
    assert full.startswith(prompt), "chat template must put the answer after the prompt"
    answer = full[len(prompt):]  # the SQL + the end-of-turn marker

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]

    input_ids = (prompt_ids + answer_ids)[:max_length]
    labels = ([IGNORE_INDEX] * len(prompt_ids) + answer_ids)[:max_length]
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}
