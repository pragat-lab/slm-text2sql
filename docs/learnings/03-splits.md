# 03 · Splitting: train / validation / test

**Code:** `src/slm_text2sql/data/split.py`
**Settings:** `configs/data.yaml`

## The three piles

Like a student preparing for a big exam:

| Pile | Size | Like... | Used for |
|---|---|---|---|
| 🟦 **Train** | 5,000 | The textbook | The model **learns** from these (sees question + answer) |
| 🟨 **Validation** | 500 | Practice tests | **My decisions** while building: is it improving? which settings are better? Use as often as I want. |
| 🟥 **Test** | 500 | The final exam | **Used once at the end** for the real score |

### Why not use the final exam for everything?

If I keep trying settings and checking the exam each time, I end up choosing the
settings that happen to suit **those exact 500 questions**. It's like studying with the
exam paper. The score looks good but isn't honest on new questions.

So: **validation for decisions, test only once.**

## How the piles were made

**Step 1: Shuffle with seed 42**

The original rows are in some order (maybe grouped by topic). Shuffling mixes
them so each pile is a fair sample of everything.

A **seed** is a **saved shuffle**: same seed means the same order every time, on every
computer. So my Mac, Colab and anyone cloning the repo get **exactly the same piles**,
and results are comparable. (42 is just a number someone picked.)

**Step 2: Cut the deck into slices**

```
Shuffled 58,184 rows:
[0 ...... 4999][5000 .. 5499][5500 .. 5999][6000 ......... 58183]
    TRAIN           VAL           TEST         unused (52,184)
```

The slices don't overlap, so **no problem can be in two piles.**

**Step 3: Save** as `.jsonl` files (one problem per line) in `data/`.
`data/` is not committed to git. Anyone can rebuild it by running the script.

## Why only 5,000 / 500 / 500 when 58K were available?

1. **Time:** 5K trains in ~30–60 min on free Colab. 58K would take hours, and Colab
   would likely disconnect.
2. **Enough to learn:** the model already knows SQL. I'm only teaching it the format
   (read the table, output clean SQL). More data helps a little, not 10×.
3. **500 is a fair exam:** the score is accurate to about ±4%, and evaluating
   3 models stays fast.
4. **Leftover data is useful:** later I can test "does 20K beat 5K?" by changing one
   number in the config.

## Interview answer

> "I shuffled with a fixed seed so the split is random but repeatable, then cut
> non-overlapping slices: 5K train, 500 validation, 500 test. I tune only on validation
> and touch the test set once at the end, so the reported score is honest. 5K fits a
> free Colab session and is enough to learn the task. The remaining 52K is spare data
> for scaling experiments."
