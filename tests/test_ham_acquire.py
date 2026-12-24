"""HAM10000 acquisition: resumable download, Dataverse layout and manual install. SYNTHETIC files, no internet."""
import hashlib
import importlib.util
import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest

from src.data import ham
from tests.synth_data import make_ham

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location("download_data", ROOT / "scripts" / "download_data.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


@pytest.fixture()
def server():
    files, ranges = {}, []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_GET(self):
            data = files[self.path.split("?")[0]]
            rng = self.headers.get("Range")
            start = int(rng.split("=")[1].rstrip("-")) if rng else 0
            ranges.append(rng)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Length", str(len(data) - start)); self.end_headers()
            self.wfile.write(data[start:])

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", files, ranges
    srv.shutdown()


def test_stream_resumes_partial_file_and_checks_md5(server, tmp_path):
    url, files, ranges = server
    data = bytes(range(256)) * 4000
    files["/f"] = data
    dest = tmp_path / "f.bin"
    (tmp_path / "f.bin.part").write_bytes(data[:1000])
    _module().stream(url + "/f", dest, size=len(data), md5sum=hashlib.md5(data).hexdigest())
    assert dest.read_bytes() == data and ranges == ["bytes=1000-"]


def _zip_of(folder: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for p in folder.glob("*.jpg"):
            z.write(p, p.name)
    return buf.getvalue()


def test_local_install_with_tab_metadata(tmp_path):
    src = make_ham(tmp_path / "gen", n_lesions=8)
    manual = tmp_path / "manual"; manual.mkdir()
    (manual / "HAM10000_images_part_1.zip").write_bytes(_zip_of(src / "HAM10000_images_part_1"))
    pd.read_csv(src / "HAM10000_metadata.csv").to_csv(manual / "HAM10000_metadata.tab", sep="\t", index=False)
    assert "lesion_id" in ham.load_metadata(manual).columns          # .tab is understood directly
    out = tmp_path / "out"; out.mkdir()
    m = _module(); m.ham_local(out, manual); m.OUTPUTS = tmp_path / "rep"
    rep = m.validate_ham(out)
    assert rep["missing_images"] == 0 and rep["corrupt_images"] == 0 and rep["images_found"] == rep["metadata_rows"]
    assert rep["complete"] is False                                  # synthetic set is not the 10,015-image release


def test_dataverse_layout_downloads_only_training_files(server, tmp_path, monkeypatch):
    url, files, _ = server
    src = make_ham(tmp_path / "gen", n_lesions=6)
    z = _zip_of(src / "HAM10000_images_part_1")
    files["/api/access/datafile/1"] = files["/api/access/datafile/2"] = z
    files["/api/access/datafile/3"] = (src / "HAM10000_metadata.csv").read_bytes()
    entry = lambda i, name, **kw: {"label": name, "dataFile": {"id": i, "filename": name, **kw}}
    listing = [entry(1, "HAM10000_images_part_1.zip", filesize=len(z), md5=hashlib.md5(z).hexdigest()),
               entry(2, "HAM10000_images_part_2.zip", filesize=len(z)), entry(3, "HAM10000_metadata.tab"),
               entry(4, "ISIC2018_Task3_Test_Images.zip")]
    m = _module(); m.DATAVERSE = url
    real_get = m.requests.get

    class Listing:
        def raise_for_status(self): pass
        def json(self): return {"data": {"latestVersion": {"files": listing}}}

    monkeypatch.setattr(m.requests, "get", lambda u, **kw: Listing() if ":persistentId" in u else real_get(u, **kw))
    out = tmp_path / "out"; out.mkdir()
    m.ham_dataverse(out)
    assert (out / "HAM10000_metadata.csv").exists() and len(ham.load_metadata(out)) == len(ham.index_images(out))


def test_refused_listing_falls_back_to_direct_official_files(server, tmp_path, monkeypatch):
    url, files, _ = server
    src = make_ham(tmp_path / "gen", n_lesions=6)
    files["/api/access/datafile/1"] = _zip_of(src / "HAM10000_images_part_1")
    files["/api/access/datafile/3"] = (src / "HAM10000_metadata.csv").read_bytes()
    m = _module(); m.DATAVERSE = url
    m.HAM_DIRECT = {"HAM10000_images_part_1.zip": {"id": 1}, "HAM10000_metadata.csv": {"id": 3}}
    assert "python-requests" not in m.UA["User-Agent"]

    def refused():
        raise m.requests.HTTPError("403 Forbidden")

    monkeypatch.setattr(m, "ham_listing", refused)
    out = tmp_path / "out"; out.mkdir()
    m.ham_dataverse(out)
    assert len(ham.index_images(out)) == len(ham.load_metadata(out))


def test_isic_ids_are_filtered_by_individual_license():
    import pandas as pd
    m = _module()
    ids, report = m.select_isic_ids_by_license(
        ["ISIC_0000001", "ISIC_0000002", "ISIC_0000003", "ISIC_0000004", "ISIC_0000001"],
        pd.DataFrame({
            "isic_id": ["ISIC_0000001", "ISIC_0000002", "ISIC_0000003"],
            "copyright_license": ["CC-0", "CC-BY-NC", "UNKNOWN"],
        }),
    )
    assert ids == ["ISIC_0000001", "ISIC_0000002"]
    assert report["selected_count"] == 2
    assert report["skipped_by_license_or_reason"] == {"UNKNOWN": 1, "missing_metadata_or_license": 1}


def test_isic_license_filter_requires_official_columns():
    import pandas as pd
    m = _module()
    with pytest.raises(m.DownloadError, match="licensing columns"):
        m.select_isic_ids_by_license(["ISIC_0000001"], pd.DataFrame({"isic_id": ["ISIC_0000001"]}))


def test_imapp_mask_download_requires_license_acknowledgement(tmp_path, monkeypatch):
    from types import SimpleNamespace
    m = _module()
    with pytest.raises(SystemExit, match="CC BY-NC-ND 4.0"):
        m.cmd_imapp(SimpleNamespace(accept_imapp_cc_by_nc_nd=False))
