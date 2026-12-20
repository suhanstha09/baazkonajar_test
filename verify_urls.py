import urllib.request, json

try:
    r = urllib.request.urlopen('http://127.0.0.1:3002/api/cameras', timeout=5)
    data = json.loads(r.read().decode())
    cameras = data.get('cameras', [])
    c = cameras[0]
    streams = c.get('streams', {})
    main = streams.get('main', {}) or {}
    print(f'Camera: {c["id"]}')
    print(f'  main hls: {main.get("hls", "N/A")}')
    print(f'  main rtsp: {main.get("rtsp", "N/A")}')
except Exception as e:
    print('Error:', e)
