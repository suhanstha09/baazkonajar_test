import urllib.request, json, base64, time

time.sleep(12)

url = 'http://127.0.0.1:9997/v3/paths/list'
auth_str = base64.b64encode(b'vms:vms-api-7f3c9a1e2b6d4f80').decode()
req = urllib.request.Request(url)
req.add_header('Authorization', 'Basic ' + auth_str)
r = urllib.request.urlopen(req, timeout=5)
data = json.loads(r.read().decode())
items = data.get('items', [])
print(f'Total paths: {len(items)}')
for p in items[:5]:
    name = p.get('name', '')
    ready = p.get('ready', 'N/A')
    source = p.get('source', {})
    if isinstance(source, dict):
        s_type = source.get('type', 'N/A')
        s_id = source.get('id', 'N/A')
    else:
        s_type = type(source).__name__
        s_id = str(source)[:30]
    print(f'  {name:10s}: ready={str(ready):5s} source_type={s_type} id={s_id}')
