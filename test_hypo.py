import urllib.request
import json

BASE = 'http://127.0.0.1:5001'
EMAIL = 'newuser@test.com'
PASSWORD = 'Test1234!'


def call(method, path, body=None, cookie=''):
    data = json.dumps(body).encode() if body else None
    headers = {'Content-Type': 'application/json'}
    if cookie:
        headers['Cookie'] = cookie
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    r = urllib.request.urlopen(req, timeout=300)
    return r.status, json.load(r), dict(r.headers)


out = []
s, _, hdrs = call('POST', '/auth/login', {'email': EMAIL, 'password': PASSWORD})
cookie = hdrs['Set-Cookie'].split(';')[0]

# 1) same study-hours question
s, body, _ = call('POST', '/chat', {'question': 'if i study 120 hour per week can you tell me Predict my academic performance will be ?'}, cookie)
out.append('STUDY HOURS -> score: %s' % body.get('predicted_score'))
out.append('answer: ' + (body.get('answer') or '')[:250])

# 2) valid what-if (known factor)
s, body, _ = call('POST', '/chat', {'question': 'What would my predicted score be if I increase my platform activity to 50 and miss no assignments?'}, cookie)
out.append('VALID WHAT-IF -> score: %s' % body.get('predicted_score'))
out.append('answer: ' + (body.get('answer') or '')[:350])
# check compare tool was used
tools_used = []
for entry in (body.get('logs') or []):
    for item in (entry.get('tool_output') or []):
        tools_used.append(item.get('tool'))
out.append('tools used: %s' % tools_used)

# 3) plain predict (must NOT become a comparison)
s, body, _ = call('POST', '/chat', {'question': 'Predict my academic performance'}, cookie)
out.append('PLAIN PREDICT -> score: %s' % body.get('predicted_score'))
out.append('answer: ' + (body.get('answer') or '')[:200])
tools_used = []
for entry in (body.get('logs') or []):
    for item in (entry.get('tool_output') or []):
        tools_used.append(item.get('tool'))
out.append('tools used: %s' % tools_used)

with open('test_hypo_result.txt', 'w', encoding='utf-8') as f:
    f.write('\n\n'.join(out))
