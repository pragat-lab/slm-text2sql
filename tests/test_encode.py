from transformers import AutoTokenizer

from slm_text2sql.training.encode import IGNORE_INDEX, encode_example

TOK = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
EX = {"sql_context": "CREATE TABLE t (a INT);", "sql_prompt": "Count rows", "sql": "SELECT COUNT(*) FROM t;"}


def test_only_the_answer_is_graded():
    enc = encode_example(EX, TOK, max_length=1024)
    graded = [tok for tok in enc["labels"] if tok != IGNORE_INDEX]
    assert TOK.decode(graded) == "SELECT COUNT(*) FROM t;<|im_end|>\n"


def test_prompt_is_masked_and_lengths_match():
    enc = encode_example(EX, TOK, max_length=1024)
    assert enc["labels"][0] == IGNORE_INDEX
    assert len(enc["input_ids"]) == len(enc["labels"]) == len(enc["attention_mask"])
