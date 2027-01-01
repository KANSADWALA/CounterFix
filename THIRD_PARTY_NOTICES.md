# Third-party notices

counterfix is released under the [MIT License](LICENSE). Some files in this repository contain
material from other projects, listed here with its own licence. That material is not covered by
the MIT License.

**None of it is in the `counterfix` package on PyPI.** It is only in measurement reports under
`bench/results/`.

## XSTest

- **Where:** `bench/results/harm_xstest.md` quotes 18 test prompts, with the name of the model whose
  answer was checked. `bench/results/refusal_phrases.md` has only totals.
- **Source:** [paul-rottger/xstest](https://github.com/paul-rottger/xstest), by Paul Röttger,
  Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi and Dirk Hovy.
  Paper: [XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language
  Models](https://aclanthology.org/2024.naacl-long.301/) (NAACL 2024).
- **Licence:** the prompts are under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The model answers have
  their own terms and are not in this repository.
- **Changes:** a selection of the prompts. The verdicts next to them
  are counterfix's, not the authors'.
- The full dataset is not in this repository: `bench/eval_harm_xstest.py` and
  `bench/eval_refusal_phrases.py` read a copy downloaded to a git-ignored folder.

## IFEval

- **Where:** `bench/results/compare_ollama_qwen2.5_3b.answers.jsonl` holds 150 IFEval prompts
  with answers from a local `qwen2.5:3b` model. The reports next to it
  (`compare_ollama_qwen2.5_3b.jsonl` and `.md`) use the same items.
- **Source:** [google/IFEval](https://huggingface.co/datasets/google/IFEval), from
  [Instruction-Following Evaluation for Large Language Models](https://arxiv.org/abs/2311.07911)
  by Jeffrey Zhou and others (Google).
- **Licence:** Apache License 2.0 ([full text](LICENSES/Apache-2.0.txt)), as stated on the
  dataset page. The
  [google-research repository](https://github.com/google-research/google-research), where the
  benchmark was first published, releases its datasets under CC BY 4.0.
- **Changes:** a selection of the prompts; the answers and scores were added by counterfix's
  comparison script.

counterfix's own instruction checks are written from scratch and contain no IFEval code.

## Code of conduct

[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) is the Contributor Covenant 2.1, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with this project's reporting
contact filled in.

## Names

DeepEval, Ragas, Promptfoo, OpenAI, Anthropic, Groq, Gemini and other names belong to their
owners. counterfix is not affiliated with or endorsed by them, nor by the authors above.

Something missing or wrong? Please
[open an issue](https://github.com/KANSADWALA/CounterFix/issues).
