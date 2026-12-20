import urllib.request, json, base64

url = 'http://127.0.0.1:9997/v3/paths/list'
auth_str = base64.b64encode(b'vms:vms-api-7f3c9a1e2b6d4f80').decode()
req = urllib.request.Request(url)
req.add_header('Authorization', 'Basic ' + auth_str)
r = urllib.request.urlopen(req, timeout=5)
data = json.loads(r.read().decode())
items = data.get('items', [])
print(f'Total paths: {len(items)}')

# Show paths with 1/1 or 1/2
for p in items:
    name = p.get('name', '')
    if '1/1' in name or '1/2' in name or '2/1' in name:
        ready = p.get('ready', 'N/A')
        source = p.get('source', {})
        if isinstance(source, dict):
            s_type = source.get('type', 'N/A')
            s_id = source.get('id', 'N/A')
            print(f'  {name}: ready={ready}, source_type={s_type}, source_id={s_id}')
        else:
            print(f'  {name}: ready={ready}, source={source}')

