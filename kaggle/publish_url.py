"""Publish this GPU server's public link to servers.json in the GitHub repo, so the studio can find whichever
GPU (Kaggle or Colab) is online and fail over between them.

Needs a GitHub token with write access to the repo ("Contents: read & write"), stored as a secret named
GH_TOKEN in Kaggle (Add-ons -> Secrets) or Colab (the key icon), or as the environment variable GH_TOKEN.
The token is never printed. Without it this step is skipped and the ?server= link still works.
"""
import base64, json, os, time, urllib.request

REPO = 'raj-anand-14/Forma3d-Studio'


def _token():
    t = os.environ.get('GH_TOKEN')
    if t:
        return t
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret('GH_TOKEN')
    except Exception:
        pass
    try:
        from google.colab import userdata
        return userdata.get('GH_TOKEN')
    except Exception:
        return None


def _api(path, token, data=None, method='GET'):
    req = urllib.request.Request('https://api.github.com/repos/' + REPO + path, method=method,
                                 data=json.dumps(data).encode() if data else None,
                                 headers={'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json',
                                          'User-Agent': 'forma3d-gpu'})
    return json.loads(urllib.request.urlopen(req, timeout=20).read())


def publish(name, url):
    """name: 'kaggle' or 'colab'. Returns True when servers.json now lists this url."""
    token = _token()
    if not token:
        print('(no GH_TOKEN secret: skipped publishing to servers.json; the link above still works)')
        return False
    for _ in range(3):  # retry if the other notebook wrote at the same moment
        try:
            cur = _api('/contents/servers.json', token)
            reg = json.loads(base64.b64decode(cur['content']))
            sha = cur['sha']
        except Exception:
            reg, sha = {}, None
        reg[name] = {'url': url, 't': int(time.time())}
        body = {'message': f'{name} GPU online', 'branch': 'main',
                'content': base64.b64encode(json.dumps(reg, indent=1).encode()).decode()}
        if sha:
            body['sha'] = sha
        try:
            _api('/contents/servers.json', token, body, 'PUT')
            print(f'Published {name} to servers.json: the studio will find this GPU automatically.')
            return True
        except Exception as e:
            err = str(e)
            time.sleep(2)
    print('Could not publish to servers.json (' + err + '). The ?server= link still works.')
    return False
