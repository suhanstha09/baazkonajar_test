import urllib.request, json, base64

# Try with Basic auth header
url = 'http://127.0.0.1:9997/v3/paths/list'
auth_str = base64.b64encode(b'vms:vms-api-7f3c9a1e2b6d4f80').decode()
req = urllib.request.Request(url)
req.add_header('Authorization', f'Basic {auth_str}')
try:
    r = urllib.request.urlopen(req, timeout=5)
    result = json.loads(r.read().decode())
    print('Paths with Basic auth:', result)
except Exception as e:
    print('Error with Basic auth:', e)
