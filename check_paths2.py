import urllib.request, json, base64

try:
    # List paths with Basic auth
    url = 'http://127.0.0.1:9997/v3/paths/list'
    auth_str = base64.b64encode(b'vms:vms-api-7f3c9a1e2b6d4f80').decode()
    req = urllib.request.Request(url)
    req.add_header('Authorization', f'Basic {auth_str}')
    r = urllib.request.urlopen(req, timeout=5)
    data = json.loads(r.read().decode())
    items = data.get('items', [])
    print(f'Total paths: {len(items)}')
    # Show first 20 paths
    for item in items[:20]:
        name = item.get('name', 'N/A')
        source = item.get('source', {})
        ready = item.get('ready', 'N/A')
        print(f'  name: {name}')
        print(f'    source type: {source.get("type", "N/A")}')
        print(f'    ready: {ready}')
        print()
except Exception as e:
    print('Error:', e)
