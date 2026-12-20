import urllib.request, json, base64

url = 'http://127.0.0.1:9997/v3/paths/list'
auth_str = base64.b64encode(b'vms:vms-api-7f3c9a1e2b6d4f80').decode()
req = urllib.request.Request(url)
req.add_header('Authorization', 'Basic ' + auth_str)
r = urllib.request.urlopen(req, timeout=5)
data = json.loads(r.read().decode())
items = data.get('items', [])
print('Total paths:', len(items))

# Show h264 paths
h264_paths = [i for i in items if 'h264' in i.get('name', '')]
print('h264 paths:', len(h264_paths))
for p in h264_paths:
    name = p.get('name', '')
    ready = p.get('ready', 'N/A')
    source = p.get('source', {})
    s_type = source.get('type', 'N/A')
    print('  %s: ready=%s, source_type=%s' % (name, ready, s_type))

# Show some other paths
other_paths = [i for i in items if not 'h264' in i.get('name', '')]
print('other paths count:', len(other_paths))
for p in other_paths[:3]:
    name = p.get('name', '')
    ready = p.get('ready', 'N/A')
    source = p.get('source', {})
    s_type = source.get('type', 'N/A')
    print('  %s: ready=%s, source_type=%s' % (name, ready, s_type))
