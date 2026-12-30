"""Find this Streamlit instance by listener, working directory, entry point and health."""
from pathlib import Path
import socket
import subprocess
import sys
import urllib.request
import webbrowser
import psutil

ROOT = Path(__file__).resolve().parent
HOST = '127.0.0.1'

def ours(port):
    for conn in psutil.net_connections('tcp4'):
        if conn.status != 'LISTEN' or conn.laddr != (HOST,port) or not conn.pid:
            continue
        try:
            proc = psutil.Process(conn.pid)
            args = proc.cmdline()
            if Path(proc.cwd()).resolve()!=ROOT or args[1:5]!=['-m','streamlit','run','app.py']:
                continue
            if '--server.address='+HOST not in args or '--server.port='+str(port) not in args:
                continue
            with urllib.request.urlopen(f'http://{HOST}:{port}/_stcore/health',timeout=3) as r:
                return r.read()==b'ok'
        except (OSError,psutil.Error):
            continue
    return False

def choose():
    free = None
    for port in range(8513,8533):
        with socket.socket() as sock:
            try:
                sock.bind((HOST,port))
                free = free or port
            except OSError:
                if ours(port):
                    return port,True
    if free is None:
        raise RuntimeError('Ports 8513 through 8532 are busy. No process was stopped.')
    return free,False

if __name__=='__main__':
    port,reuse = choose()
    url = f'http://{HOST}:{port}'
    quiet = '--server.headless=true' in sys.argv
    print('Job Acceptance Prediction System', 'already running at' if reuse else 'starting at',url,flush=True)
    if reuse:
        if not quiet:
            webbrowser.open(url)
    else:
        sys.exit(subprocess.call([sys.executable,'-m','streamlit','run','app.py',
            '--server.address='+HOST,'--browser.gatherUsageStats=false','--server.port='+str(port),
            '--server.headless='+str(quiet).lower()],cwd=ROOT))
