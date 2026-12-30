"""Simulate a free port, unrelated listener and verified project instance."""
from unittest.mock import patch, MagicMock
from launch import choose, ours, ROOT, HOST

def bind(addr):
    if addr[1]==8513:
        raise OSError('busy')

with patch('launch.socket.socket') as s,patch('launch.ours') as verify:
    verify.return_value=False
    assert choose()==(8513,False)
    s.return_value.__enter__.return_value.bind.side_effect=bind
    assert choose()==(8514,False)
    verify.return_value=True
    assert choose()==(8513,True)

with patch('launch.psutil.net_connections') as listeners,patch('launch.psutil.Process') as process:
    listeners.return_value=[MagicMock(status='LISTEN',laddr=(HOST,8513),pid=42)]
    process.return_value.cwd.return_value=str(ROOT.parent)
    process.return_value.cmdline.return_value=['python','-m','streamlit','run','app.py','--server.address='+HOST,'--server.port=8513']
    assert not ours(8513)
print('PASS launcher selection and unrelated project rejection')
