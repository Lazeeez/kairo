import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import install_models as im
from manifest_signing import PRETRAINED_SHA256


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def server():
    """Serves `files` and honours Range, like GitHub and Hugging Face. `drop` cuts the first reply short."""
    class Handler(BaseHTTPRequestHandler):
        files, ranges, drop = {}, [], set()

        def do_GET(self):
            data = self.files.get(self.path)
            if data is None:
                self.send_error(404)
                return
            start = int(self.headers.get("Range", "bytes=0-")[6:-1])
            self.ranges.append(start)
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            if self.path in self.drop:
                self.drop.discard(self.path)
                self.wfile.write(data[start:len(data) // 2])
            else:
                self.wfile.write(data[start:])

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    Handler.url = f"http://127.0.0.1:{httpd.server_port}"
    yield Handler
    httpd.shutdown()


def test_download_continues_after_a_dropped_connection(server, tmp_path, monkeypatch):
    monkeypatch.setattr(im.time, "sleep", lambda _: None)
    data = bytes(range(256)) * 20_000
    server.files["/m.onnx"], server.drop = data, {"/m.onnx"}
    im.download(f"{server.url}/m.onnx", tmp_path / "m.onnx", sha(data))
    assert (tmp_path / "m.onnx").read_bytes() == data
    assert server.ranges[0] == 0 and server.ranges[1] > 0
    assert list(tmp_path.iterdir()) == [tmp_path / "m.onnx"]


def test_a_changed_or_missing_file_is_not_installed(server, tmp_path):
    server.files["/m.onnx"] = b"changed upstream"
    with pytest.raises(RuntimeError, match="not the file Kairo was tested with"):
        im.download(f"{server.url}/m.onnx", tmp_path / "m.onnx", sha(b"original"))
    with pytest.raises(RuntimeError, match="HTTP 404"):
        im.download(f"{server.url}/gone.onnx", tmp_path / "gone.onnx", sha(b"original"))
    assert not list(tmp_path.iterdir())


@pytest.fixture
def models(server, tmp_path, monkeypatch):
    server.files.update({f"/{name.split('/')[1]}": name.encode() for name in im.HELPERS})
    catalog = {"models": [{"file": name, "sha256": sha(name.encode())} for name in im.HELPERS]}
    (tmp_path / "manifest.json").write_text(json.dumps(catalog), encoding="utf-8")
    monkeypatch.setattr(im, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(im, "HELPERS_URL", server.url)
    return tmp_path


def test_helpers_are_downloaded_once_and_repaired(server, models):
    im.install_helpers()
    assert all((models / name).read_bytes() == name.encode() for name in im.HELPERS)
    server.ranges.clear()
    im.install_helpers()
    assert server.ranges == []
    (models / im.HELPERS[0]).write_bytes(b"damaged")
    im.install_helpers()
    assert (models / im.HELPERS[0]).read_bytes() == im.HELPERS[0].encode()


def test_helpers_trained_on_this_pc_are_kept(server, models):
    (models / "onnx").mkdir()
    for name in im.HELPERS:
        (models / name).write_bytes(b"mine")
    own = {"models": [{"file": name, "sha256": sha(b"mine")} for name in im.HELPERS]}
    (models / "manifest.local.json").write_text(json.dumps(own), encoding="utf-8")
    im.install_helpers()
    assert server.ranges == [] and (models / im.HELPERS[0]).read_bytes() == b"mine"
    (models / im.HELPERS[0]).unlink()
    with pytest.raises(RuntimeError, match="delete"):
        im.install_helpers()


def test_every_published_model_has_a_source():
    assert set(PRETRAINED_SHA256) <= set(im.PRETRAINED)
    names = set(im.HELPERS) | set(im.PRETRAINED)
    # CI replaces manifest.json with one that lists only the helper models.
    catalog = json.loads((im.MODELS_DIR / "manifest.json").read_text(encoding="utf-8"))
    for entry in catalog["models"]:
        assert entry["file"] in names
        assert "weights_sha256" not in entry or entry["file"] + ".data" in names
