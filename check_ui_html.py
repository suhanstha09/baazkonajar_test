import urllib.request
import re

try:
    r = urllib.request.urlopen('http://127.0.0.1:3000/', timeout=5)
    content = r.read().decode('utf-8', errors='replace')
    # Find video tags
    videos = re.findall(r'<video[^>]*>', content)
    print(f'Found {len(videos)} video tags')
    for v in videos[:3]:
        print(v[:200])
    # Find URLs with port 8890 or 8891
    urls = re.findall(r'http://127\.0\.0\.1:889[01][^"\']*', content)
    print(f'Found {len(urls)} URLs with port 8890/8891')
    for u in urls[:3]:
        print(u)
except Exception as e:
    print('Error:', e)
