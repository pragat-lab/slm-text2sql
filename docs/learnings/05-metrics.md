# 05 · Metrics: how answers are graded

**Code:** `src/slm_text2sql/eval/metrics.py`
**Tests:** `tests/test_metrics.py`

## The idea

The AI writes an answer. We need an **automatic grader**, like a teacher marking an exam.

## The 4 metrics

| Metric | Question it answers | Example |
|---|---|---|
| **Execution accuracy** ⭐ main | Does the answer give the **right result**? | Gold returns `Measles`, AI returns `Measles` ✅ |
| **Valid SQL** | Does it **run** without an error? | `SELEC name FRM t` ❌ |
| **Exact match** | Is it the **same text** as the gold answer? | Strict: different wording counts as wrong |
| **Clean output** | Did it output **only SQL**, without chatter or ``` fences? | "Sure! Here's your query..." ❌ |

### Why execution accuracy is the main one

The same correct query can be written many ways:

```sql
SELECT Name FROM Diseases WHERE Year = 2019 AND Cases > 100
SELECT Name FROM Diseases WHERE Cases > 100 AND Year = 2019
```

Different text, same result. Exact match calls the second one wrong, which is unfair.
Execution accuracy compares **results**, so both are correct.

## How one answer is graded

```
AI output  →  remove ``` fences if any (and note it wasn't clean)
           →  build a mini database from sql_context
           →  run the AI's SQL   → result A (or error = invalid)
           →  run the gold SQL   → result B
           →  A == B ?  → correct
```

## The functions

| Function | Job | Like... |
|---|---|---|
| `extract_sql` | Remove ``` fences | Ignoring doodles around the answer |
| `is_clean` | Only SQL, nothing else? | Did they follow "write only the answer"? |
| `run_sql` | Build a mini DB, run the query, return rows or `None` | Actually checking the working |
| `normalize` | Lowercase, tidy spaces, drop `;` | Ignoring handwriting style |
| `score_one` | Grade **one** answer on all 4 metrics | Marking one question |
| `aggregate` | Turn all grades into percentages | The final score |

## Three details (good interview points)

1. **Order doesn't matter.** Rows are compared with `Counter`, so `[Measles, Flu]`
   equals `[Flu, Measles]`. It also treats `150` and `150.0` as equal.
2. **Timeout.** A bad query could run forever. SQLite checks every 10,000 steps and
   stops after 5 seconds, so the grader never gets stuck.
3. **Never crashes.** Whatever the AI writes, even nonsense, the grader marks it
   invalid and moves on (`except Exception`).

## Tests

Seven small made-up exam questions where we already know the right grade: identical
query, different text with the same result, wrong result, broken SQL, fenced output,
chatty output, and the percentage calculation.

## Interview answer

> "My main metric is execution accuracy: I run the predicted and gold SQL on the same
> in-memory database and compare results, ignoring order, so correct queries count even
> when written differently. I also track valid-SQL rate, exact match and output
> cleanliness. The grader has a timeout and catches every error, so a bad generation
> can't hang or crash the evaluation."
