import urllib.request
import re

try:
    r = urllib.request.urlopen('http://127.0.0.1:3000/', timeout=5)
    content = r.read().decode('utf-8', errors='replace')
    
    # Search for camera-related patterns (simple approach)
    lower_content = content.lower()
    
    # Count occurrences of key terms
    terms = ['camera', 'stream', 'hls', 'src', 'video', 'play', 'tiandy', 'hik']
    for term in terms:
        count = lower_content.count(term)
        if count > 0:
            print(f'Pattern "{term}": {count} occurrences')
    
    # Show any HTTP URLs found
    for m in re.finditer(r'http[^\s<>]{10,}', content):
        print(f'URL: {m.group()[:100]}')
        
except Exception as e:
    print('Error:', e)
