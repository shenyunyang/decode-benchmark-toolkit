"""CPU-only synthetic smoke check; does not produce benchmark data."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, AutoTokenizer

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    backend = Tokenizer(models.WordLevel({'[UNK]': 0, 'hello': 1, 'world': 2}, unk_token='[UNK]'))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]')
    tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
    tokenizer.save_pretrained(root / 'tokenizer')
    (root / 'throughput_1k.jsonl').write_text(json.dumps({
        'messages': [{'role': 'user', 'content': 'hello world ' * 100}],
        'category': 'low_entropy', 'question_id': 'synthetic-smoke'
    }) + '\n', encoding='utf-8')
    subprocess.run([sys.executable, str(Path(__file__).with_name('prepare.py')),
                    '--data-dir', str(root), '--tokenizer', str(root / 'tokenizer'),
                    '--input-len', '64', '--seed', '42', '--output-dir', str(root / 'out')], check=True)
    prompt = json.loads((root / 'out/custom.jsonl').read_text(encoding='utf-8'))['prompt']
    loaded = AutoTokenizer.from_pretrained(root / 'tokenizer', local_files_only=True)
    rendered = loaded.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)
    assert len(loaded.encode(rendered, add_special_tokens=True)) == 64
    manifest = json.loads((root / 'out/manifest.json').read_text(encoding='utf-8'))
    assert manifest['output_len'] == 1024
    assert '--custom-output-len 1024' in manifest['bench_command']
    print('SMOKE_OK: exact 64-token input, 1024 output cap, JSONL round-trip')
