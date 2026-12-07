#!/usr/bin/env python3
"""Build the two long prompts behind the README fidelity table (--vs-bf16 --prompt-file).

    python3 Tools/make_vsbf16_prompts.py <out-dir>
    AperturaResearch <bf16 QAT source dir> --vs-bf16 <bundle.apml> --prompt-file <out-dir>/prompt2k.txt

Each prompt is a fixed slice of the repo's War and Peace text followed by one analysis
instruction: 9,000 characters (~2.06K prompt tokens) and 42,000 characters (~9.9K).
"""
import pathlib, sys

START = 281356  # "CHAPTER II ... 'He's coming!' shouted the signaler" (Book Two)
INSTRUCTION = ("\n\nAnalyze the passage above: who are the main characters, what happens, and "
               "what themes does the author develop? Answer in detail.")

root = pathlib.Path(__file__).resolve().parent.parent
text = (root / "leo tolstoy - war and peace.txt").read_text(encoding="utf-8", errors="ignore")
out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
for name, chars in (("prompt2k", 9000), ("prompt10k", 42000)):
    (out / f"{name}.txt").write_text(text[START:START + chars] + INSTRUCTION, encoding="utf-8")
    print(out / f"{name}.txt")
