"""Open (or replace) the Cloudflare quick tunnel to the Forma3D server and print the studio link.

    exec(open('/kaggle/working/Forma3d-Studio/kaggle/tunnel.py').read())
"""
import json, os, re, sys, subprocess, time, urllib.request
from IPython.display import HTML, display
W = '/kaggle/working' if os.path.isdir('/kaggle/working') else '/content'
PLATFORM = 'kaggle' if W == '/kaggle/working' else 'colab'
CF = W + '/cloudflared'
subprocess.run(['pkill', '-f', '[c]loudflared tunnel'])  # re-running this cell replaces the old tunnel
time.sleep(2)
if not os.path.exists(CF):
    subprocess.run(['wget', '-q', 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64', '-O', CF])
    os.chmod(CF, 0o755)
public = None
for attempt in range(4):  # Cloudflare sometimes refuses quick tunnels for a minute ("429 Too Many Requests")
    log = open(W + '/tunnel.log', 'w')
    tunnel = subprocess.Popen([CF, 'tunnel', '--url', 'http://localhost:8000', '--no-autoupdate'],
                              stdout=log, stderr=subprocess.STDOUT, start_new_session=True)  # survives interrupts
    for _ in range(30):
        time.sleep(2)
        m = re.search(r'https://[a-z0-9-]+\.trycloudflare\.com', open(W + '/tunnel.log').read())
        if m or tunnel.poll() is not None:
            break
    if m:
        public = m.group(0); break
    tunnel.kill()
    print('Cloudflare did not give a link yet:', open(W + '/tunnel.log').read().strip().splitlines()[-1:])
    print(f'retrying in {30 * (attempt + 1)} s ...'); time.sleep(30 * (attempt + 1))
if not public:
    raise SystemExit('No tunnel link from Cloudflare. Wait a few minutes and run this cell again.')
print('Tunnel created:', public)
print('Waiting until it answers from the internet (usually 10–40 s)…')
ok = False
for i in range(45):
    try:
        req = urllib.request.Request(public + '/api/health', headers={'User-Agent': 'Mozilla/5.0'})
        print('  ', urllib.request.urlopen(req, timeout=10).read().decode()); ok = True; break
    except Exception as e:
        time.sleep(3)
studio = 'https://raj-anand-14.github.io/Forma3d-Studio/frontend/?server=' + public
if ok:
    display(HTML(f'<p style="font-size:16px">✅ Your GPU is online. <a href="{studio}" target="_blank"><b>Open Forma3D Studio connected to this GPU →</b></a></p>'
                 f'<p>The top-right status in the studio should say <b>GPU server: hunyuan</b>. Or paste <code>{public}</code> into Settings → Your GPU server → Connect.</p>'))
else:
    print('The tunnel did not answer yet. Run this cell again.')
if ok:
    try:
        urllib.request.urlopen(urllib.request.Request('http://localhost:8000/api/self', data=json.dumps({'url': public}).encode(),
                                                       headers={'Content-Type': 'application/json'}), timeout=10)
    except Exception as e:
        print('could not tell the server its own link:', e)
    try:
        sys.path.insert(0, W + '/Forma3d-Studio/kaggle'); import publish_url; publish_url.publish(PLATFORM, public)
    except Exception as e:
        print('publish skipped:', e)
print(studio)
