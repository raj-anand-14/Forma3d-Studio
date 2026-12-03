"""Restart the Forma3D GPU server on Kaggle (same settings as notebook step 3), keeping the tunnel.

    exec(open('/kaggle/working/Forma3d-Studio/kaggle/restart_server.py').read())
"""
import os
import subprocess
import time
import urllib.request

W = '/kaggle/working' if os.path.isdir('/kaggle/working') else '/content'
gpus = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.count('GPU ')
env = dict(os.environ, FORMA3D_ENGINE='hunyuan', PYTHONPATH=W + '/Hunyuan3D-2', FORMA3D_CORS='*',
           HY_MODEL='tencent/Hunyuan3D-2', HY_SUBFOLDER='hunyuan3d-dit-v2-0-turbo',
           FORMA3D_PAINT_SUBFOLDER='hunyuan3d-paint-v2-0', FORMA3D_FRONT_WEIGHT='2.0',
           FORMA3D_SUPERRES='esrgan', FORMA3D_ESRGAN=W + '/RealESRGAN_x4plus.pth',
           PX_DIR=W + '/px')
if gpus >= 2:  # shape model on GPU 0; painting and Pixal3D on GPU 1
    env.update(CUDA_VISIBLE_DEVICES='0', FORMA3D_PAINT_GPU='1')
# Smart Mesh (quad remeshing): a small standalone package, no dependencies changed
subprocess.run(['pip', 'install', '-q', '--no-deps', 'pynanoinstantmeshes'])
# Real-ESRGAN weights for the HD-input step (blurry photo -> HD before building), 64 MB, once per session
if not os.path.exists(W + '/RealESRGAN_x4plus.pth'):
    subprocess.run(['wget', '-q', '-O', W + '/RealESRGAN_x4plus.pth',
                    'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth'])
subprocess.run(['pkill', '-f', '[u]vicorn server:app'])
time.sleep(3)
server = subprocess.Popen(['python', '-u', '-m', 'uvicorn', 'server:app', '--host', '0.0.0.0', '--port', '8000',
                           '--no-access-log'], cwd=W + '/Forma3d-Studio/backend', env=env,
                          stdout=open(W + '/server.log', 'w'), stderr=subprocess.STDOUT,
                          start_new_session=True)
for _ in range(60):
    try:
        print(urllib.request.urlopen('http://localhost:8000/api/health').read().decode())
        break
    except Exception:
        time.sleep(2)
else:
    print(open(W + '/server.log').read()[-3000:])
