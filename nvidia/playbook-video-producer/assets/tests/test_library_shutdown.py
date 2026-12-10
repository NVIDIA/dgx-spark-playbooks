"""Exercise cooperative shutdown on an ephemeral server, never the live library."""
import importlib.util
from pathlib import Path
import sys
import threading
import time
from urllib.request import urlopen

from flask import Flask

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))


def test_library_stop_drains_active_request_and_clears_stale_signal(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('test_library_server', ROOT / 'surfaces/library_server.py')
    library = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(library)
    monkeypatch.setattr(library, 'DATA', str(tmp_path))
    app = Flask(__name__)
    monkeypatch.setattr(library, 'app', app)
    entered, release, ready = threading.Event(), threading.Event(), threading.Event()

    @app.get('/hold')
    def hold():
        entered.set()
        assert release.wait(5)
        return 'save completed'

    signal = tmp_path / 'index/library_stop.flag'
    signal.parent.mkdir()
    signal.touch()  # An old shutdown must not prevent a new library session.
    original = library.make_server
    servers = []

    def capture_server(*args, **kwargs):
        server = original(*args, **kwargs)
        servers.append(server)
        ready.set()
        return server

    monkeypatch.setattr(library, 'make_server', capture_server)
    server_thread = threading.Thread(target=library.serve, args=(0,), daemon=True)
    responses = []
    request_thread = None
    try:
        server_thread.start()
        assert ready.wait(3)
        url = f'http://127.0.0.1:{servers[0].server_port}/hold'

        def request():
            with urlopen(url, timeout=5) as response:
                responses.append(response.read())

        request_thread = threading.Thread(target=request, daemon=True)
        request_thread.start()
        assert entered.wait(3)
        signal.touch()
        time.sleep(0.7)  # Let the server observe shutdown while the save is active.
        assert server_thread.is_alive()
        release.set()
        request_thread.join(3)
        server_thread.join(3)
        assert responses == [b'save completed']
        assert not server_thread.is_alive()
        assert not signal.exists()
    finally:
        release.set()
        signal.touch()
        if request_thread:
            request_thread.join(3)
        server_thread.join(3)
