"""Start (or restart) the Forma3D server and its public link in one go, after steps 1-2 have installed everything.

    exec(open('/kaggle/working/Forma3d-Studio/kaggle/start_all.py').read())
"""
import subprocess, sys
print(subprocess.run('cd /kaggle/working/Forma3d-Studio && git pull -q && git log --oneline -1',
                     shell=True, capture_output=True, text=True).stdout)
ok = subprocess.run([sys.executable, '-c', 'import hy3dgen.shapegen'], cwd='/kaggle/working/Hunyuan3D-2',
                    capture_output=True).returncode == 0
if not ok:
    raise SystemExit('Hunyuan3D-2 is not installed in this session: run step 2 first, then this cell again.')
exec(open('/kaggle/working/Forma3d-Studio/kaggle/restart_server.py').read())
exec(open('/kaggle/working/Forma3d-Studio/kaggle/tunnel.py').read())
