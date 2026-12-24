#!/usr/bin/env python
"""Fetch the OFFICIAL IMA++ metadata files from the authors' GitHub repository (pinned commit) into data/metadata/.

These are real files published by the dataset authors (small CSV/TXT, no images, no masks). Every file is stored with its
source URL, commit, SHA-256 and size in data/metadata/imapp/PROVENANCE.json so the catalog can state exactly where each number comes from.
Works wherever github.com (raw) is reachable. Re-running verifies existing files and only downloads what is missing."""
import hashlib, json, sys, time
from pathlib import Path
import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import DATA  # noqa: E402

REPO, COMMIT = "sfu-mial/IMAplusplus", "9b20f490e5ac690459fbc4ff2c5060d85acff3be"   # commit of 2026-03-06 inspected by the project
FILES = {  # repo path -> local path under data/metadata/
 "output/metadata/IMAplusplus_seg_metadata.csv": "imapp/IMAplusplus_seg_metadata.csv",
 "output/metadata/IMAplusplus_img_metadata.csv": "imapp/IMAplusplus_img_metadata.csv",
 "output/metadata/IMAplusplus_multiannotator_subset_seg_metadata.csv": "imapp/IMAplusplus_multiannotator_subset_seg_metadata.csv",
 "output/metadata/IMAplusplus_seg_metadata_qa_results.csv": "imapp/IMAplusplus_seg_metadata_qa_results.csv",
 "output/metadata/ISIC_ids.txt": "imapp/ISIC_ids.txt",
 "output/metrics/IMAplusplus_multiannotator_subset_IAA_metrics_summary.csv": "imapp/IMAplusplus_multiannotator_subset_IAA_metrics_summary.csv",
 "dataset_analysis/data_files/HAM10000/segs.txt": "ham10000/official_image_ids.txt",
}
NOTES = {"license": "Repository code: Apache-2.0. Per-image licences are in IMAplusplus_img_metadata.csv (copyright_license: CC-0 / CC-BY-NC). "
                    "The masks themselves are distributed on Zenodo (doi:10.5281/zenodo.14201692): read that record's terms before redistributing.",
         "ham10000/official_image_ids.txt": "List of HAM10000 ISIC ids published in the IMA++ repository (dataset_analysis/data_files/HAM10000/segs.txt). Used only to check HAM10000 completeness; it carries no labels."}
out = DATA / "metadata"; prov_path = out / "imapp" / "PROVENANCE.json"
prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {"repo": f"https://github.com/{REPO}", "commit": COMMIT, "files": {}}
for src, dst in FILES.items():
    p = out / dst; p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{src}"
        r = requests.get(url, timeout=120); r.raise_for_status(); p.write_bytes(r.content); print("downloaded", dst, len(r.content), "bytes")
    b = p.read_bytes()
    prov["files"][dst] = {"source": f"https://github.com/{REPO}/blob/{COMMIT}/{src}", "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b),
                          "retrieved_at": prov["files"].get(dst, {}).get("retrieved_at", time.strftime("%Y-%m-%dT%H:%M:%S")), **({"note": NOTES[dst]} if dst in NOTES else {})}
prov["notes"] = {"license": NOTES["license"]}
prov_path.write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")
print("provenance written:", prov_path); print({k: v["bytes"] for k, v in prov["files"].items()})
