"""Replay a private evaluation manifest against a running local API."""
import os, json, hashlib, urllib.request
from pathlib import Path

root = Path(os.environ['SPRING_FIXTURES'])/'reports/Complete_ML_Documentation'
rows = json.loads((root/'Raw_Evaluation_Data/uploads.json').read_text(encoding='utf-8-sig'))
api = os.getenv('TEST_API', 'http://127.0.0.1:8100/api/v1')
failed = 0
for i, row in enumerate(rows, 1):
    data = (root/row['file']).read_bytes()
    if hashlib.sha256(data).hexdigest() != row['sha']:
        raise ValueError(row['id'])
    req = urllib.request.Request(api+'/translations/sign-to-text', data, {'Content-Type':'video/mp4'})
    with urllib.request.urlopen(req, timeout=120) as response:
        result = json.load(response)
    ok = result['is_mock'] is False and all(result[k] == row[k] for k in ('status','text'))
    failed += int(not ok)
    print(i, row['id'], ok, result['status'], result['text'], row['text'])
print(len(rows), 'cases,', failed, 'mismatches')
raise SystemExit(bool(failed or not rows))
