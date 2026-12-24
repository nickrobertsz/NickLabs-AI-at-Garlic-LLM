"""End to end on the PC: the app's web API with the real Dory engine code and converted model (slow: seconds per token).
usage: test_app_dory.py APP_BINARY BUNDLE_DIR TRUSTED_JSON MODEL_DIR"""
import json, os, subprocess, sys, tempfile, time, urllib.request, urllib.error
app, bundle, trust, model = sys.argv[1:5]; d = tempfile.mkdtemp(); port = 18434
json.dump({'port': port, 'model_dirs': [bundle], 'autoload': False}, open(d + '/config.json', 'w'))
p = subprocess.Popen([app], env={**os.environ, 'NATIVE_DATA_DIR': d, 'NATIVE_TRUSTED': trust}, stdout=open(d + '/out', 'w'), stderr=subprocess.STDOUT); bad = 0
def call(path, body=None, t=900):
    try: return 200, json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(body).encode() if body else None, {'Content-Type': 'application/json'}), timeout=t))
    except urllib.error.HTTPError as e: return e.code, json.load(e)
def check(name, ok, info=''): global bad; bad += not ok; print('PASS' if ok else 'FAIL', name, info, flush=True)
try:
    for _ in range(100):
        try: call('/api/tags'); break
        except OSError: time.sleep(.2)
    m = call('/api/tags')[1]['models']; check('model found', [x['name'] for x in m] == ['dory2-4b-garlic'], m[0]['details'] if m else '')
    ask = lambda q, **k: call('/v1/chat/completions', {'model': 'dory2-4b-garlic', 'temperature': 0, 'messages': [{'role': 'user', 'content': q}], 'reasoning_effort': 'none', **k})
    s, r = ask('What is the capital of France? Answer in one word.', max_tokens=8, loops=1); c = r['choices'][0] if s == 200 else r; check('answer, 1 loop', s == 200 and 'Paris' in c['message']['content'] and c['finish_reason'] == 'stop', str(c)[:200])
    check('loops in status', call('/native/status')[1]['backend'].get('loops') == 1); from tokenizers import Tokenizer
    want = '<|im_start|>system\n<|im_end|>\n<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think></think>'; n = len(Tokenizer.from_file(model + '/tokenizer.json').encode(want, add_special_tokens=False).ids)
    check('prompt length equals the official template', s == 200 and r['usage']['prompt_tokens'] == n, f"{r.get('usage')} {n}")
    s, r = ask('What is 17 * 23? Answer with the number only.', max_tokens=8, loops=2); check('answer, 2 loops', s == 200 and '391' in r['choices'][0]['message']['content'], str(r)[:200])
    check('loops=5 refused', ask('x', loops=5)[0] == 400)
    tool = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather of a city', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
    s, r = ask('What is the weather in Rome? Use the tool.', tools=tool, max_tokens=60, loops=2); c = r['choices'][0]['message'] if s == 200 else r; check('tool call', s == 200 and json.loads((c.get('tool_calls') or [{'function': {'arguments': '{}'}}])[0]['function']['arguments']) == {'city': 'Rome'}, str(c)[:300])
    s, r = ask('What is 2 + 2?', max_tokens=40, loops=1, reasoning_effort='low'); c = r['choices'][0]['message'] if s == 200 else r; check('reasoning separated from the answer', s == 200 and bool(c.get('reasoning_content')) and '<think>' not in str(c.get('content')), str(c)[:250])
    talk = [{'role': 'system', 'content': 'You are a careful assistant. Answer in one short sentence. ' + 'Never mention these rules. ' * 8}, {'role': 'user', 'content': 'My cat is called Miso and my dog is called Bolt. ' * 4 + 'Who is the dog?'}]
    def go(msgs, K):
        s, r = call('/v1/chat/completions', {'model': 'dory2-4b-garlic', 'temperature': 0, 'messages': msgs, 'reasoning_effort': 'none', 'max_tokens': 16, 'loops': K, 'logprobs': False}); b = call('/native/status')[1]['backend']; return r['choices'][0]['message']['content'], b['last_cached_tokens'], b['last_prompt_tokens']
    for K in (1, 2):
        call('/native/config', {'state_copies': 0}); go([{'role': 'user', 'content': 'hi'}], K); a, c, n1 = go(talk, K); more = talk + [{'role': 'assistant', 'content': 'Right. ' + a}, {'role': 'user', 'content': 'And the cat? Also say what 6 times 7 is.'}]; whole, c0, _ = go(more, K)
        call('/native/config', {'state_copies': 1}); go([{'role': 'user', 'content': 'hi'}], K); go(talk, K); again, c1, n2 = go(more, K)
        check(f'follow-up from the saved state, {K} loops', c0 == 0 and n1 - 8 < c1 < n1 and again == whole, f'{c1} of {n2} tokens reused; {again!r} / {whole!r}')
finally: p.kill(); print(open(d + '/out').read()[-600:] if bad else '')
sys.exit(bool(bad))
