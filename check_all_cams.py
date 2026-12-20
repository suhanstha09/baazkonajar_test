import urllib.request, json

try:
    r = urllib.request.urlopen('http://127.0.0.1:3002/api/cameras', timeout=5)
    data = json.loads(r.read().decode())
    cameras = data.get('cameras', [])
    print(f'Total cameras: {len(cameras)}')
    for c in cameras:
        streams = c.get('streams', {})
        main = streams.get('main', {}) or {}
        sub = streams.get('sub', {}) or {}
        has_rtsp_main = bool(main.get('rtsp'))
        has_hls_main = bool(main.get('hls'))
        has_rtsp_sub = bool(sub.get('rtsp'))
        has_hls_sub = bool(sub.get('hls'))
        name = c.get('name', c.get('id', 'unknown'))
        cam_id = c.get('id', 'unknown')
        print(f'  {cam_id}: {"OK" if has_hls_main or has_hls_sub else "MISSING"} | main_hls={has_hls_main} main_rtsp={has_rtsp_main} sub_hls={has_hls_sub} sub_rtsp={has_rtsp_sub}')
except Exception as e:
    print('Error:', e)
