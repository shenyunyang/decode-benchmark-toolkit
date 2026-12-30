import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=json.loads((root/'MANIFEST.json').read_text())
for name,meta in manifest.items():
    p=root/name
    assert p.stat().st_size==meta['bytes'],name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['sha256'],name
print('PASS',len(manifest),'files')
