#!/usr/bin/env python
"""Probe every external source the project depends on and write a factual access report (outputs/reports/source_access.json).
Nothing is downloaded beyond response headers/first bytes. Run it on any machine to see what that machine can reach."""
import json, sys, time
from pathlib import Path
import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import OUTPUTS  # noqa: E402

SOURCES = {
 "datasets": {
  "HAM10000 – Harvard Dataverse API": "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/DBW86T",
  "HAM10000 – Kaggle": "https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000",
  "IMA++ – Zenodo API": "https://zenodo.org/api/records/14201693",
  "IMA++ – GitHub repo (metadata)": "https://github.com/sfu-mial/IMAplusplus",
  "ISIC Archive API": "https://api.isic-archive.com/api/v2/images/?limit=1",
  "ISIC Challenge data": "https://challenge.isic-archive.com/data/"},
 "rag": {
  "NCBI E-utilities (PMC)": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pmc&term=dermoscopy&retmax=1&retmode=json",
  "PubMed Central site": "https://pmc.ncbi.nlm.nih.gov/",
  "NCBI Bookshelf NBK537131": "https://www.ncbi.nlm.nih.gov/books/NBK537131/",
  "AAD – ABCDEs of melanoma": "https://www.aad.org/public/diseases/skin-cancer/abcdes-melanoma",
  "NCI – Skin cancer": "https://www.cancer.gov/types/skin",
  "Hugging Face (embedding model)": "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/config.json",
  "PyTorch (ImageNet weights)": "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth"},
 "tooling": {"PyPI": "https://pypi.org/simple/numpy/", "GitHub raw": "https://raw.githubusercontent.com/sfu-mial/IMAplusplus/main/README.md"}}
UA = {"User-Agent": "DermaVisionAI-research-probe/1.0 (educational project)"}
rep = {"probed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "results": {}}
for grp, items in SOURCES.items():
    for name, url in items.items():
        t0 = time.time()
        try:
            r = requests.get(url, headers=UA, timeout=20, stream=True)
            rep["results"][name] = {"group": grp, "url": url, "reachable": True, "http": r.status_code, "content_type": r.headers.get("content-type"), "seconds": round(time.time() - t0, 2)}
            r.close()
        except Exception as e:
            rep["results"][name] = {"group": grp, "url": url, "reachable": False, "error": type(e).__name__ + ": " + str(e)[:140]}
        v = rep["results"][name]; print(f"{'OK ' if v.get('reachable') and v.get('http', 999) < 400 else 'NO '} {name:40s} {v.get('http', v.get('error', ''))}")
out = OUTPUTS / "reports"; out.mkdir(parents=True, exist_ok=True)
(out / "source_access.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
