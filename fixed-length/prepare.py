"""Build one reproducible, raw-text vLLM custom prompt."""
import argparse
import hashlib
import json
import random
import re
import shlex
from pathlib import Path

import tokenizers
import transformers
from transformers import AutoTokenizer


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def choose_files(directory, length):
    bins = []
    for path in directory.glob("throughput_*k.jsonl"):
        match = re.fullmatch(r"throughput_(\d+)k", path.stem)
        if match:
            bins.append((int(match[1]) * 1024, path))
    # Prefer a bucket large enough; nominal lengths use a different tokenizer.
    return [p for _, p in sorted(bins, key=lambda b: (b[0] < length, abs(b[0] - length)))]


def fit(tok, messages, target):
    # Retain the opening instructions and the trailing question/context.
    if len(messages) != 1 or messages[0]["role"] != "user":
        return None
    body = messages[0]["content"]
    ids = tok.encode(body, add_special_tokens=False)
    def render(text):
        prompt = tok.apply_chat_template([{"role": "user", "content": text}],
                                         tokenize=False, add_generation_prompt=True)
        return len(tok.encode(prompt, add_special_tokens=True))
    size = render(body)
    if size == target:
        return body
    if size < target:
        return None
    keep = len(ids) - (size - target)
    seen = set()
    for _ in range(40):
        if not 2 <= keep < len(ids):
            break
        seen.add(keep)
        head = (keep + 1) // 2
        tail = keep - head
        text = tok.decode(ids[:head], clean_up_tokenization_spaces=False) + "\n" + tok.decode(
            ids[-tail:], clean_up_tokenization_spaces=False)
        size = render(text)
        if size == target and "\ufffd" not in text:
            return text
        guess = keep + target - size
        if guess in seen:
            guess = next((keep + d for j in range(1, 42) for d in (-j, j)
                          if 2 <= keep + d < len(ids) and keep + d not in seen), -1)
        keep = guess
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["speed-bench", "gsm8k"], default="speed-bench")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--gsm8k-file", type=Path,
                        default=Path(__file__).resolve().parent.parent / "datasets/gsm8k/test.jsonl")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--served-model", default="glm")
    parser.add_argument("--output-len", type=int, default=1024)
    parser.add_argument("--tokenizer-mode", default="auto")
    parser.add_argument("--num-prompts", type=int, default=512)
    parser.add_argument("--category", choices=["low_entropy", "mixed", "high_entropy"])
    args = parser.parse_args()
    args.tokenizer = args.tokenizer.resolve()
    if args.input_len <= 0:
        parser.error("--input-len must be positive")
    if args.output_len <= 0:
        parser.error("--output-len must be positive")
    if args.source == "speed-bench" and args.data_dir is None:
        parser.error("--data-dir is required for speed-bench")
    if args.source == "gsm8k" and args.category is not None:
        parser.error("--category only applies to speed-bench")
    if args.tokenizer_mode == "auto":
        tok = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    else:
        from vllm.tokenizers import get_tokenizer
        tok = get_tokenizer(str(args.tokenizer), tokenizer_mode=args.tokenizer_mode)
    rng = random.Random(args.seed)
    extra_meta = {}
    if args.source == "gsm8k":
        path = args.gsm8k_file.resolve()
        samples = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item.get("question"), str) or not item["question"].strip():
                parser.error(f"Invalid GSM8K question at line {line_number}")
            samples.append((line_number, item["question"]))
        if not samples:
            parser.error("GSM8K file has no questions")
        line_number, question = rng.choice(samples)
        repeats = 1
        while True:
            body = "\n\n".join([question] * repeats)
            rendered = tok.apply_chat_template([{"role": "user", "content": body}],
                                              tokenize=False, add_generation_prompt=True)
            if len(tok.encode(rendered, add_special_tokens=True)) >= args.input_len:
                break
            repeats *= 2
        prompt = fit(tok, [{"role": "user", "content": body}], args.input_len)
        if prompt is None:
            parser.error("Selected GSM8K question could not fit exactly; selected question was not changed")
        sample = {"question_id": f"{path.name}:line-{line_number}", "category": None}
        extra_meta = dict(source_format="gsm8k", source_line=line_number,
                          selected_question=question, answer_included=False,
                          assembly="repeat one question separated by two newlines; trim middle to exact templated length",
                          repetitions_before_trim=repeats)
    for path in ([] if args.source == "gsm8k" else choose_files(args.data_dir, args.input_len)):
        with path.open("rb") as stream:
            offsets = []
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not args.category or json.loads(line)["category"] == args.category:
                    offsets.append(offset)
            rng.shuffle(offsets)
            for offset in offsets:
                stream.seek(offset)
                sample = json.loads(stream.readline())
                prompt = fit(tok, sample["messages"], args.input_len)
                if prompt is not None:
                    break
            else:
                continue
        break
    else:
        if args.source != "gsm8k":
            parser.error("No matching sample could be rendered at the requested length")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    dataset = out / "custom.jsonl"
    dataset.write_bytes((json.dumps({"prompt": prompt}, ensure_ascii=False) + "\n").encode())
    saved = json.loads(dataset.read_bytes())["prompt"]
    rendered = tok.apply_chat_template([{"role": "user", "content": saved}], tokenize=False, add_generation_prompt=True)
    actual = len(tok.encode(rendered, add_special_tokens=True))
    if actual != args.input_len:
        raise ValueError(f"Reloaded prompt has {actual} tokens")
    command = shlex.join(["vllm", "bench", "serve", "--backend", "openai", "--endpoint",
                          "/v1/completions", "--model", args.served_model, "--tokenizer",
                          str(args.tokenizer), "--dataset-name", "custom", "--dataset-path",
                          str(dataset), "--num-prompts", str(args.num_prompts),
                          "--tokenizer-mode", args.tokenizer_mode,
                          "--max-concurrency", "128", "--custom-output-len", str(args.output_len)])
    files = [p for p in args.tokenizer.iterdir() if p.is_file() and
             (p.name.startswith(("tokenizer", "vocab", "merges", "special_tokens", "added_tokens"))
              or p.name in ("config.json", "spiece.model", "sentencepiece.bpe.model"))]
    meta = dict(seed=args.seed, input_len=actual, output_len=args.output_len, source=path.name, source_sha256=sha(path),
                question_id=sample["question_id"], category=sample["category"],
                category_filter=args.category, tokenizer=str(args.tokenizer),
                tokenizer_class=type(tok).__name__, tokenizer_files={p.name: sha(p) for p in files},
                template_sha256=(hashlib.sha256(tok.get_chat_template().encode()).hexdigest()
                                 if args.tokenizer_mode == "auto" else None),
                tokenizer_mode=args.tokenizer_mode,
                transformers=transformers.__version__, tokenizers=tokenizers.__version__,
                output_sha256=sha(dataset), bench_command=command)
    meta.update(extra_meta)
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(command)


if __name__ == "__main__":
    main()
