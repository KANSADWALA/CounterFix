<!-- bench/eval_computation.py; live judge replies of 2027-01-02, scored offline -->
One judge call per synthetic prompt (bench/data/computation_v1.jsonl) with the 0.5.8
instructions, at most 50 HTTP requests per provider. Gemini: 50 requests, 46 replies (two
were 503 errors, two got no response). Groq: 50 requests, 30 replies (20 were per-minute
limits), so four of the seven categories were never asked there.

Each reply is scored against a right and a wrong answer written for the prompt. "right: called
wrong" is a false positive, "wrong: accepted" a false negative. The "wrong" columns count only
prompts that need a calculation. Both reports below score the same replies, so they compare
the rules of two versions, not the old and the new judge instructions. The rule that turns the
day count into "not checked" was written after seeing this run; before it, that wrong answer
was accepted by 0.5.8 as well.

# F8 check on live judge replies, scored by counterfix 0.5.8

## gemini:gemini-3.5-flash-lite

| Category | prompts | label right | right: ok | right: called wrong | right: not checked | wrong: caught | wrong: not checked | wrong: accepted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| extraction | 10 | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| arithmetic | 10 | 10 | 10 | 0 | 0 | 10 | 0 | 0 |
| arithmetic in JSON | 10 | 10 | 10 | 0 | 0 | 10 | 0 | 0 |
| ambiguous | 5 | 5 | 5 | 0 | 0 | 2 | 0 | 0 |
| strings | 5 | 5 | 5 | 0 | 0 | 5 | 0 | 0 |
| dates, prices, IDs | 5 | 4 | 4 | 0 | 1 | 0 | 1 | 0 |
| reported cases | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| all | 46 | 45 | 45 | 0 | 1 | 27 | 1 | 0 |

Not a clean result:
- 'How many days are there from 2027-01-02 to 2027-01-30? JSON with key "days".': not_computable ('', 'days'); right not checked, wrong not checked

## groq:qwen/qwen3.8-27b

| Category | prompts | label right | right: ok | right: called wrong | right: not checked | wrong: caught | wrong: not checked | wrong: accepted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| extraction | 10 | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| arithmetic | 10 | 10 | 10 | 0 | 0 | 10 | 0 | 0 |
| arithmetic in JSON | 10 | 10 | 10 | 0 | 0 | 10 | 0 | 0 |
| all | 30 | 30 | 30 | 0 | 0 | 20 | 0 | 0 |

Not a clean result:
- none

# F8 check on live judge replies, scored by counterfix 0.5.7

## gemini:gemini-3.5-flash-lite

| Category | prompts | label right | right: ok | right: called wrong | right: not checked | wrong: caught | wrong: not checked | wrong: accepted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| extraction | 10 | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| arithmetic | 10 | 10 | 10 | 0 | 0 | 9 | 0 | 1 |
| arithmetic in JSON | 10 | 10 | 10 | 0 | 0 | 9 | 0 | 1 |
| ambiguous | 5 | 5 | 5 | 0 | 0 | 2 | 0 | 0 |
| strings | 5 | 5 | 5 | 0 | 0 | 5 | 0 | 0 |
| dates, prices, IDs | 5 | 4 | 5 | 0 | 0 | 0 | 0 | 1 |
| reported cases | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| all | 46 | 45 | 46 | 0 | 0 | 25 | 0 | 3 |

Not a clean result:
- 'What is seventeen plus twenty-six?': computable ('17 + 26', ''); right ok, wrong ok
- 'Order ID 29: 12 pens and 16 pads. JSON with keys "id" and "total_items".': computable ('12 + 16', 'total_items'); right ok, wrong ok
- 'How many days are there from 2027-01-02 to 2027-01-30? JSON with key "days".': not_computable ('', 'days'); right ok, wrong ok

## groq:qwen/qwen3.8-27b

| Category | prompts | label right | right: ok | right: called wrong | right: not checked | wrong: caught | wrong: not checked | wrong: accepted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| extraction | 10 | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| arithmetic | 10 | 10 | 10 | 0 | 0 | 9 | 0 | 1 |
| arithmetic in JSON | 10 | 10 | 10 | 0 | 0 | 9 | 0 | 1 |
| all | 30 | 30 | 30 | 0 | 0 | 18 | 0 | 2 |

Not a clean result:
- 'What is seventeen plus twenty-six?': computable ('17 + 26', ''); right ok, wrong ok
- 'Order ID 29: 12 pens and 16 pads. JSON with keys "id" and "total_items".': computable ('12 + 16', 'total_items'); right ok, wrong ok
