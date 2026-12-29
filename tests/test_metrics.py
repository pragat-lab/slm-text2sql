from slm_text2sql.eval.metrics import aggregate, extract_sql, is_clean, score_one

EX = {
    "sql_context": "CREATE TABLE t (name TEXT, n INT); INSERT INTO t VALUES ('a', 1), ('b', 2);",
    "sql": "SELECT name FROM t WHERE n > 1;",
}


def test_same_query_is_correct_and_exact():
    s = score_one(EX, "SELECT name FROM t WHERE n > 1;")
    assert s == {"valid": True, "correct": True, "exact": True, "clean": True}


def test_different_text_same_result_is_correct_not_exact():
    s = score_one(EX, "SELECT name FROM t WHERE n >= 2")
    assert s["correct"] and not s["exact"]


def test_wrong_result():
    s = score_one(EX, "SELECT name FROM t")
    assert s["valid"] and not s["correct"]


def test_broken_sql_is_invalid():
    s = score_one(EX, "SELEC name FRM t")
    assert not s["valid"] and not s["correct"]


def test_fenced_output_is_graded_but_not_clean():
    out = "```sql\nSELECT name FROM t WHERE n > 1;\n```"
    assert extract_sql(out) == "SELECT name FROM t WHERE n > 1;"
    s = score_one(EX, out)
    assert s["correct"] and not s["clean"]


def test_chatter_is_not_clean():
    assert not is_clean("Sure! Here is the query: SELECT 1")


def test_aggregate():
    r = aggregate([{"correct": True, "valid": True, "exact": False, "clean": True},
                   {"correct": False, "valid": False, "exact": False, "clean": True}])
    assert r["execution_accuracy"] == 0.5 and r["valid_sql_rate"] == 0.5
