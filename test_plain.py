import urllib.request
import json

BASE = 'http://127.0.0.1:5001'


def call(method, path, body=None, cookie=''):
    data = json.dumps(body).encode() if body else None
    headers = {'Content-Type': 'application/json'}
    if cookie:
        headers['Cookie'] = cookie
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    r = urllib.request.urlopen(req, timeout=300)
    return r.status, json.load(r), dict(r.headers)


s, _, hdrs = call('POST', '/auth/login', {'email': 'newuser@test.com', 'password': 'Test1234!'})
cookie = hdrs['Set-Cookie'].split(';')[0]
s, body, _ = call('POST', '/chat', {'question': 'Predict my academic performance'}, cookie)
out = [
    'PLAIN PREDICT score: %s' % body.get('predicted_score'),
    'answer: ' + (body.get('answer') or '')[:200],
]
tools = [i.get('tool') for e in (body.get('logs') or []) for i in (e.get('tool_output') or [])]
out.append('tools used: %s' % tools)
with open('test_plain_result.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(out))
