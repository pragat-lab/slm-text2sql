# 02 · Cleaning the data

**Code:** `src/slm_text2sql/data/load.py`
**Run:** `uv run python -m slm_text2sql.data`

## The result

| Stage | Rows | Removed |
|---|---|---|
| Raw | 100,000 | – |
| After removing duplicates | 99,945 | 55 |
| After SQLite check | **58,184** | 41,761 (42%) |

## Step 1: Remove duplicate questions

If the same question ended up in both the study set and the final exam, the model
would just **remember** the answer. The score would look good but mean nothing.
This is called **data leakage**.

How: go through the questions one by one, ignoring case and extra spaces. Keep the
first copy and skip any repeat.

**Remove duplicates before splitting.** If you split first, copies can land in
different piles.

## Step 2: Test every answer in SQLite

For each problem:

1. Make a tiny temporary database in memory
2. Build the table (`CREATE TABLE` + `INSERT`)
3. Run the correct-answer SQL
4. Keep the problem only if **it runs** and **returns at least one row**

### Why rows were removed

| Reason | Rows | Simple explanation |
|---|---|---|
| Answer SQL fails | ~20,800 | Written in MySQL/Postgres syntax that SQLite doesn't understand |
| Answer returns nothing | ~18,100 | Can't grade it: a wrong answer that also returns nothing would count as correct. Includes ~8K UPDATE/DELETE queries, which never return rows. |
| Table can't be built | ~2,900 | The `CREATE TABLE` itself uses non-SQLite syntax |
| **Kept** | **~58,200** | Runs and returns data |

(Counted on the raw 100K, before removing duplicates.)

### Why "returns nothing" is a problem

If the correct answer is "no rows", then a wrong query like
`SELECT * FROM Diseases WHERE Year = 1800` also gives "no rows". It would match and be
marked **correct**. Such problems can't tell good answers from bad ones.

## Why SQLite and not Postgres?

- **Postgres wouldn't fix it.** The dataset mixes dialects, so Postgres would fix
  some rows and break others. The "returns nothing" rows fail in any database.
- **SQLite is built into Python.** No server, no Docker, no passwords.
- **It's fast.** A fresh in-memory database per question takes ~1 ms. I checked 100K
  rows in about 4 seconds.
- **It works everywhere:** my Mac, Colab, tests.
- **Plenty of data was left:** I need 6,000 rows and have 58,184.

For a real company using Postgres, I'd train on Postgres-style SQL instead.
Matching the dialect matters.

## Interview answer

> "42% of the dataset couldn't be used for execution-based evaluation. About half was
> SQL that doesn't run in SQLite, and most of the rest returned empty results, which
> would let wrong queries count as correct. I removed duplicates first to prevent
> train/test leakage, then validated every gold query in SQLite. Without this, about a
> fifth of my test set would have been ungradable."
