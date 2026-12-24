#!/usr/bin/env python
"""Dataset downloaders (HAM10000, IMA++, ISIC images) with checksum manifests and alternative sources.

Usage:
  python scripts/download_data.py ham10000 [--source dataverse|kaggle] [--from-dir D:\\folder]
  python scripts/download_data.py imapp
  python scripts/download_data.py isic [--ids-file data/metadata/imapp/ISIC_ids.txt] [--limit N] [--workers 4]
  python scripts/download_data.py check            # verify manifests of everything downloaded

IMPORTANT
- Licence/terms: HAM10000 (CC BY-NC 4.0 on Harvard Dataverse; ISIC terms apply), IMA++ (see the Zenodo record), ISIC Archive
  (per-image licences). Read them before redistributing images. This script only downloads for personal research use.
- These downloaders were written against the public APIs of Harvard Dataverse, Zenodo and the ISIC Archive. They could NOT be
  executed in the build environment (no outbound access), so they are untested against the live services.
- Nothing is faked: if a source is unreachable or needs credentials, the script stops and tells you what to do.
"""
from __future__ import annotations
import argparse
import json
import logging
import os
import shutil
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import DATA, HAM_CLASSES, OUTPUTS, RAW  # noqa: E402
from src.data.ham import index_images, load_metadata, read_table  # noqa: E402
from src.data.integrity import md5, read_ok, verify_manifest, write_manifest  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("download")

HAM_DOI = "doi:10.7910/DVN/DBW86T"
DATAVERSE = "https://dataverse.harvard.edu"
ZENODO_RECORD = "14201693"
ISIC_API = "https://api.isic-archive.com/api/v2"
HAM_TOTAL = 10015
# Harvard Dataverse answers 403 to the default "python-requests/x.y" User-Agent, so identify the project instead.
UA = {"User-Agent": "DermaVisionAI/1.0 (educational research project)"}
# Fallback if the dataset listing is refused: the same official files by their Dataverse id (MD5s from the record page).
HAM_DIRECT = {"HAM10000_images_part_1.zip": {"id": 3172585, "md5": "4639bfa73ab251610530a97c898e6e46"},
              "HAM10000_images_part_2.zip": {"id": 3172584, "md5": "da43d6cc50f6613013be07e8986b384b"},
              "HAM10000_metadata.csv": {"id": 4338392}}
HAM_PAGE = "https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T"
MANUAL = f"""
Manual download:
  1. Open {HAM_PAGE}
  2. Download HAM10000_images_part_1.zip, HAM10000_images_part_2.zip and HAM10000_metadata
     (for the metadata choose "Comma Separated Values (Original File Format)"). Save them in a folder on D:.
  3. Run: python scripts/download_data.py ham10000 --from-dir <that folder>"""


class DownloadError(Exception):
    pass


def stream(url: str, dest: Path, headers: dict | None = None, retries: int = 8, size: int | None = None,
           md5sum: str | None = None, params: dict | None = None) -> Path:
    """Resumable download: bytes are kept in <file>.part and continued with an HTTP Range request on the next run."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    attempt = 0
    while attempt < retries:
        attempt += 1
        have = part.stat().st_size if part.exists() else 0
        if size and have > size:
            part.unlink(); have = 0
        try:
            if not (size and have == size):
                h = {**UA, "Accept-Encoding": "identity", **(headers or {})}
                if have:
                    h["Range"] = f"bytes={have}-"
                with requests.get(url, stream=True, timeout=(30, 120), headers=h, params=params) as r:
                    if r.status_code == 416:      # the server cannot continue from here: start again
                        part.unlink(missing_ok=True); continue
                    if r.status_code in (401, 403) or r.status_code == 202:
                        raise DownloadError(f"The server refused {url} (HTTP {r.status_code}). Body: {r.text[:200]!r}")
                    r.raise_for_status()
                    resume = have > 0 and r.status_code == 206
                    if have and not resume:
                        log.info("server ignored the resume request; restarting %s", dest.name)
                        have = 0
                    expected = size or (have + int(r.headers["content-length"]) if "content-length" in r.headers else None)
                    done, shown = have, time.time()
                    with open(part, "ab" if resume else "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk); done += len(chunk)
                            if time.time() - shown > 5:
                                log.info("  %s: %.0f MB%s", dest.name, done / 1e6, f" / {expected / 1e6:.0f} MB" if expected else "")
                                shown = time.time()
                if expected and part.stat().st_size < expected:
                    raise requests.ConnectionError("connection closed early")
            if md5sum and md5(part).lower() != md5sum.lower():
                part.unlink()
                raise requests.RequestException("MD5 mismatch; the partial file was discarded")
            part.replace(dest)
            return dest
        except requests.RequestException as e:
            log.warning("attempt %d/%d failed for %s: %s", attempt, retries, dest.name, e)
            if part.exists() and part.stat().st_size > have:
                attempt = 0                      # progress was made, keep resuming
            time.sleep(min(2 * max(attempt, 1), 15))
    raise DownloadError(f"Could not download {url}. Run the same command again to resume.")


def unzip(p: Path, to: Path) -> None:
    with zipfile.ZipFile(p) as z:
        bad = z.testzip()
        if bad:
            raise SystemExit(f"Corrupt zip member {bad} in {p}")
        z.extractall(to)


def extract_images(zip_path: Path, to: Path) -> int:
    """Extract the .jpg members (flat) and skip files already extracted with the same size, so it can be resumed."""
    n = 0
    to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:            # zipfile verifies each member's CRC while reading
        for m in z.infolist():
            name = Path(m.filename).name
            if m.is_dir() or not name.lower().endswith(".jpg") or name.startswith("._"):
                continue
            dest = to / name
            n += 1
            if dest.exists() and dest.stat().st_size == m.file_size:
                continue
            tmp = dest.with_name(name + ".part")
            tmp.write_bytes(z.read(m))
            tmp.replace(dest)
    log.info("%s: %d images in %s", zip_path.name, n, to)
    return n


def ham_listing() -> dict:
    meta = requests.get(f"{DATAVERSE}/api/datasets/:persistentId/", params={"persistentId": HAM_DOI}, headers=UA, timeout=60)
    meta.raise_for_status()
    wanted = {}
    for f in meta.json()["data"]["latestVersion"]["files"]:
        label = f.get("label") or f["dataFile"]["filename"]
        low = label.lower()
        if low.startswith("ham10000_images_part") and low.endswith(".zip"):
            wanted[label] = f["dataFile"]
        elif low.startswith("ham10000_metadata"):
            wanted["HAM10000_metadata.csv"] = f["dataFile"]
    if len(wanted) < 3:
        raise ValueError(f"listing lacks the image parts or the metadata (found {sorted(wanted)})")
    return wanted


def ham_dataverse(out: Path) -> None:
    try:
        wanted = ham_listing()
    except (requests.RequestException, ValueError, KeyError) as e:
        log.warning("Dataverse listing failed (%s); using direct file downloads from the same record", e)
        wanted = HAM_DIRECT
    for name, df in wanted.items():
        dest = out / name
        url = f"{DATAVERSE}/api/access/datafile/{df['id']}"
        if name.endswith(".csv"):              # ingested table: ask for the original CSV (size/md5 differ from the .tab)
            if not dest.exists():
                stream(url, dest, params={"format": "original"})
        else:
            size, digest = df.get("filesize"), df.get("md5")
            if dest.exists() and (not size or dest.stat().st_size == size):
                log.info("%s already downloaded", name)
            else:
                stream(url, dest, size=size, md5sum=digest)
            extract_images(dest, out / dest.stem)


def ham_local(out: Path, src: Path) -> None:
    """Install files downloaded by hand in a browser (also accepts Dataverse's "download all" dataverse_files.zip)."""
    if not src.is_dir():
        raise SystemExit(f"--from-dir is not a folder: {src}")
    for bundle in src.glob("*.zip"):
        with zipfile.ZipFile(bundle) as z:
            for m in z.infolist():
                name = Path(m.filename).name
                if name.lower().startswith(("ham10000_images_part", "ham10000_metadata")):
                    dest = out / name
                    if not dest.exists() or dest.stat().st_size != m.file_size:
                        log.info("unpacking %s from %s", name, bundle.name)
                        with z.open(m) as s, open(dest, "wb") as d:
                            shutil.copyfileobj(s, d, 1 << 20)
    zips = {p.name.lower(): p for d in (out, src) for p in d.glob("*.zip") if p.name.lower().startswith("ham10000_images_part")}
    for p in zips.values():
        extract_images(p, out / p.stem)
    metas = [p for d in (src, out) for p in sorted(d.glob("HAM10000_metadata*")) if p.is_file()]
    if metas:
        read_table(metas[0]).to_csv(out / "HAM10000_metadata.csv", index=False)
    if not zips or not metas:
        raise SystemExit(f"Need HAM10000_images_part_1.zip, HAM10000_images_part_2.zip and HAM10000_metadata in {src}\n{MANUAL}")


def ham_kaggle(out: Path) -> None:
    if not (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")) and not (Path.home() / ".kaggle/kaggle.json").exists():
        raise SystemExit("Kaggle credentials missing. Set KAGGLE_USERNAME/KAGGLE_KEY or create ~/.kaggle/kaggle.json, then retry.")
    if not shutil.which("kaggle"):
        raise SystemExit("The 'kaggle' command is not installed (pip install kaggle), or download the ZIP in a browser and use --from-dir.")
    subprocess.run(["kaggle", "datasets", "download", "-d", "kmader/skin-cancer-mnist-ham10000", "-p", str(out), "--unzip"], check=True)


def validate_ham(out: Path) -> dict:
    """Check the real files on disk against the metadata."""
    meta = load_metadata(out)
    files = [p for p in out.rglob("*") if p.suffix.lower() == ".jpg"]
    imgs = index_images(out)
    ids = set(meta["image_id"])
    log.info("checking %d images ...", len(ids))
    missing = sorted(ids - set(imgs))
    corrupt = sorted(i for i in ids & set(imgs) if not read_ok(imgs[i])[0])
    rep = {"expected_images": HAM_TOTAL, "metadata_rows": int(len(meta)), "images_found": len(ids & set(imgs)),
           "missing_images": len(missing), "missing_examples": missing[:10], "corrupt_images": len(corrupt), "corrupt": corrupt[:50],
           "duplicate_ids_in_metadata": int(meta["image_id"].duplicated().sum()), "duplicate_image_files": len(files) - len(imgs),
           "missing_values": {c: int(meta[c].isna().sum()) for c in ("image_id", "lesion_id", "dx")},
           "unknown_labels": sorted(set(meta["dx"].dropna()) - set(HAM_CLASSES)),
           "label_distribution": {k: int(v) for k, v in meta["dx"].value_counts().items()}}
    rep["complete"] = (len(meta) == HAM_TOTAL and not missing and not corrupt and not rep["duplicate_ids_in_metadata"]
                       and not rep["unknown_labels"] and not any(rep["missing_values"].values()))
    path = OUTPUTS / "reports" / "ham10000_validation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return rep


def cmd_ham(a):
    out = RAW / "ham10000"
    out.mkdir(parents=True, exist_ok=True)
    log.info("HAM10000 folder: %s", out)
    source = "local" if a.from_dir else a.source
    free = shutil.disk_usage(out).free / 1e9
    if not list(out.rglob("*.jpg")) and free < 6:
        log.warning("only %.1f GB free on this drive; about 6 GB is needed (ZIPs + extracted images)", free)
    try:
        if source == "local":
            ham_local(out, Path(a.from_dir or out))
        else:
            (ham_dataverse if source == "dataverse" else ham_kaggle)(out)
    except (DownloadError, requests.RequestException, KeyError, ValueError) as e:
        raise SystemExit(f"DOWNLOAD NOT COMPLETED: {e}\n{MANUAL}")
    rep = validate_ham(out)
    imgs = [p for p in out.rglob("*.jpg")]
    write_manifest(imgs + list(out.glob("*.csv")), out, DATA / "metadata" / "ham10000_manifest.json")
    if not rep["complete"]:
        raise SystemExit("HAM10000 is NOT complete (see the report above). Fix the download and run the command again.")
    print("HAM10000 is complete. Next: python scripts/audit_datasets.py ham10000")


def cmd_imapp(a):
    if not a.accept_imapp_cc_by_nc_nd:
        raise SystemExit(
            "IMA++ mask files are published under CC BY-NC-ND 4.0. This workflow does not assume that model-training "
            "or derivative use is permitted. Review the Zenodo terms and obtain any required permission, then rerun "
            "with --accept-imapp-cc-by-nc-nd. U-Net remains disabled by default."
        )
    out = RAW / "imapp"
    out.mkdir(parents=True, exist_ok=True)
    rec = requests.get(f"https://zenodo.org/api/records/{ZENODO_RECORD}", timeout=60)
    rec.raise_for_status()
    files = rec.json().get("files", [])
    log.info("Zenodo files: %s", [f["key"] for f in files])
    for f in files:
        dest = out / f["key"]
        if not dest.exists():
            stream(f["links"]["self"], dest)
        if f["key"] == "segs.zip" or f["key"].endswith(".zip"):
            unzip(dest, out / dest.stem)
    write_manifest([p for p in out.rglob("*") if p.is_file() and p.suffix != ".zip"], out, DATA / "metadata" / "imapp_manifest.json")
    log.info("NOTE: IMA++ masks only; original images must come from the ISIC Archive (run the `isic` command).")


def _isic_one(iid: str, out: Path, exp: dict) -> tuple[str, str]:
    try:
        return _isic_fetch(iid, out, exp)
    except (DownloadError, requests.RequestException, ValueError, OSError) as e:
        return iid, f"error_{type(e).__name__}"


def _isic_fetch(iid: str, out: Path, exp: dict) -> tuple[str, str]:
    """Official API shape (see github.com/kakumarabhishek/ISIC-API-Image-Downloader): GET /api/v2/images/<id> -> files.full.url."""
    dest = out / f"{iid}.jpg"
    if dest.exists() and read_ok(dest)[0]:
        return iid, "present"
    r = requests.get(f"{ISIC_API}/images/{iid}", timeout=60)
    if r.status_code != 200:
        return iid, f"http_{r.status_code}"
    url = r.json().get("files", {}).get("full", {}).get("url")
    if not url:
        return iid, "no_full_url"
    stream(url, dest)
    ok, hw = read_ok(dest)
    if not ok:
        dest.unlink(missing_ok=True); return iid, "corrupt_download"
    e = exp.get(iid)
    return iid, "ok" if not e or (hw[1], hw[0]) == e else f"size_mismatch_{hw[1]}x{hw[0]}_vs_{e[0]}x{e[1]}"


def select_isic_ids_by_license(ids: list[str], metadata: "pd.DataFrame") -> tuple[list[str], dict]:
    """Select only IDs with an explicit image-level license suitable for non-commercial research.

    IMA++ image metadata records the ISIC contributor license per image. Unknown/missing licenses are
    excluded rather than silently treated as reusable. This does not grant redistribution rights.
    """
    import pandas as pd
    required = {"isic_id", "copyright_license"}
    if not required.issubset(metadata.columns):
        raise DownloadError(f"ISIC metadata is missing required licensing columns: {sorted(required - set(metadata.columns))}")
    license_map = {
        str(row.isic_id).strip(): str(row.copyright_license).strip().upper()
        for row in metadata[["isic_id", "copyright_license"]].itertuples(index=False)
    }
    allowed = {"CC-0", "CC0", "CC-BY", "CC-BY-NC"}
    selected, skipped = [], {}
    seen = set()
    for raw in ids:
        iid = str(raw).strip()
        if not iid or iid in seen:
            continue
        seen.add(iid)
        license_name = license_map.get(iid, "")
        if license_name in allowed:
            selected.append(iid)
        else:
            reason = license_name or "missing_metadata_or_license"
            skipped[reason] = skipped.get(reason, 0) + 1
    report = {
        "allowed_licenses": sorted(allowed),
        "selected_count": len(selected),
        "skipped_count": sum(skipped.values()),
        "skipped_by_license_or_reason": skipped,
        "scope": "non-commercial research only; check each image attribution and terms before reuse or redistribution",
    }
    return selected, report


def cmd_isic(a):
    from concurrent.futures import ThreadPoolExecutor
    import pandas as pd
    ids = [l.strip() for l in Path(a.ids_file).read_text(encoding="utf-8").split() if l.strip()]
    meta = DATA / "metadata" / "imapp" / "IMAplusplus_img_metadata.csv"
    if not meta.is_file():
        raise SystemExit(f"Official image-level license metadata is missing: {meta}. Refusing to download ISIC IDs without license records.")
    metadata = pd.read_csv(meta)
    ids, license_report = select_isic_ids_by_license(ids, metadata)
    if a.limit:
        ids = ids[: a.limit]
    exp = {r.isic_id: (int(r.pixels_x), int(r.pixels_y)) for r in metadata.itertuples()}
    out = RAW / "isic_images"; out.mkdir(parents=True, exist_ok=True)
    log.info("%d ISIC ids selected after per-image license validation (%d workers).", len(ids), a.workers)
    license_report.update({"requested_count": len([l for l in Path(a.ids_file).read_text(encoding="utf-8").split() if l.strip()]),
                           "limited_count": len(ids), "download_stats": {}, "images_directory": str(out)})
    stats: dict = {}
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (iid, st) in enumerate(ex.map(lambda x: _isic_one(x, out, exp), ids), 1):
            bucket = st.split("_")[0] if st.startswith("size") else st
            stats[bucket] = stats.get(bucket, 0) + 1
            if st not in ("ok", "present"):
                log.warning("%s: %s", iid, st)
            if i % 200 == 0:
                log.info("progress %d/%d %s", i, len(ids), stats)
    license_report["download_stats"] = stats
    report_path = DATA / "metadata" / "isic_download_license_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(license_report, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("done: %s; license report: %s", stats, report_path)
    write_manifest(list(out.glob("*.jpg")), out, DATA / "metadata" / "isic_images_manifest.json")


def cmd_check(a):
    for name, root in [("ham10000", RAW / "ham10000"), ("imapp", RAW / "imapp"), ("isic_images", RAW / "isic_images")]:
        m = DATA / "metadata" / f"{name}_manifest.json"
        if m.exists():
            bad = verify_manifest(root, m)
            print(f"{name}: {'OK' if not bad else f'{len(bad)} problems'}", *bad[:10], sep="\n  ")
        else:
            print(f"{name}: not downloaded")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    h = sp.add_parser("ham10000"); h.add_argument("--source", choices=["dataverse", "kaggle"], default="dataverse"); h.add_argument("--from-dir", help="folder with files downloaded by hand"); h.set_defaults(f=cmd_ham)
    im = sp.add_parser("imapp"); im.add_argument("--accept-imapp-cc-by-nc-nd", action="store_true", help="acknowledge CC BY-NC-ND 4.0 restrictions; this flag does not grant derivative or redistribution rights"); im.set_defaults(f=cmd_imapp)
    i = sp.add_parser("isic"); i.add_argument("--ids-file", default=str(DATA / "metadata" / "imapp" / "ISIC_ids.txt")); i.add_argument("--limit", type=int); i.add_argument("--workers", type=int, default=4); i.set_defaults(f=cmd_isic)
    sp.add_parser("check").set_defaults(f=cmd_check)
    a = ap.parse_args()
    try:
        a.f(a)
    except (DownloadError, requests.RequestException) as e:
        raise SystemExit(f"DOWNLOAD NOT COMPLETED: {e}")


if __name__ == "__main__":
    main()
