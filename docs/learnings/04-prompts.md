# 04 · Prompts and chat templates

**Code:** `src/slm_text2sql/prompts.py`
**Tests:** `tests/test_prompts.py`

## The problem

The AI can't read a JSON row. It understands **chat conversations**:

```
🔧 System:     the rules ("You write SQLite. Output only the SQL.")
👤 User:       the table + the question
🤖 Assistant:  the SQL answer
```

## What is a "shot"?

A **shot** is a **solved example** shown to the AI before the real question.

- **Zero-shot** = no examples, just ask
- **Few-shot** = show 3 solved problems first, then ask

## One function, every use

`build_messages(example, shots=(), include_answer=False)`

1. Start with the **rules** (system message)
2. For each solved example: add its question (user) + its answer (assistant)
   - No examples → this step adds nothing (zero-shot)
3. Add the **real question** (user)
4. If training: add the **correct answer** (assistant), so the AI learns from it

| Use | Call | Examples? | Answer attached? |
|---|---|---|---|
| Zero-shot test | `build_messages(p)` | No | No |
| Few-shot test | `build_messages(p, shots=three)` | 3 | No |
| Training | `build_messages(p, include_answer=True)` | No | Yes |
| Fine-tuned test + API | `build_messages(p)` | No | No |

- The 3 examples always come from the **train** pile, never from test, and are the
  **same 3** for every question so the comparison is fair.
- Training and the API use 0 examples. The fine-tuned model should answer without help,
  and short prompts are faster.

**Why one function?** If the training chat and the test/API chat looked even slightly
different, the model would do worse in real use. One function means they always match.

## What the AI actually receives (chat template)

`tokenizer.apply_chat_template()` turns the Python list into Qwen's format:

```
<|im_start|>system
You translate questions into SQLite queries. Output only the SQL.<|im_end|>
<|im_start|>user
Schema:
CREATE TABLE Diseases (...); INSERT INTO ...

Question: Which infectious diseases were recorded in 2019 and had more than 100 cases?<|im_end|>
<|im_start|>assistant
```

- `<|im_start|>role` / `<|im_end|>` are **Qwen's speaker labels**, like names in a
  play script. Qwen was trained with exactly these.
- Other models (Llama, etc.) use different labels, so we **never type them by hand**.
  The tokenizer adds the right ones.
- The text **ends with an open `assistant` turn** (`add_generation_prompt=True`).
  That means "your turn". The AI writes the SQL and then outputs `<|im_end|>` to stop.

```
build_messages()  →  apply_chat_template()  →  text with markers  →  model
 (plain Python)        (adds Qwen's labels)
```

## Coming later: train on the answer only

During training the model sees the whole chat, but **we only grade it on the SQL part**.
We want it to learn to *write SQL*, not to write schemas or questions. This is called
**loss masking** (Lesson 07).

## Tests

`assert` means "this must be true, or the test fails."

- Zero-shot gives system + user only, with no answer
- Training puts the correct answer last
- 3 examples give system, 3 user/assistant pairs, then the real question

## Interview answer

> "I used the model's own chat template so the input matches what Qwen was
> instruction-tuned on. Every prompt, whether zero-shot, few-shot, training or the API,
> comes from one function, so training and serving can't drift apart. Few-shot examples
> are given as earlier conversation turns, taken from the training split only. During
> training, the loss is computed only on the assistant's SQL."
