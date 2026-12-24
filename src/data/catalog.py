"""SQLite catalog of the datasets actually used by the project (single file: <data>/derma.db).

It links, per dataset: images, masks (annotator/tool/skill/kind, QA flags, expected vs actual md5), licences, provenance of every
metadata file, audit findings and the reproducible train/val/test splits. Training scripts keep reading the exported split CSVs;
the API and the UI read the catalog. File-level columns (file_present, md5_ok, readable) are only set to 1 after a real scan of files on disk."""
from __future__ import annotations
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config.settings as S
from src.data import imapp_official as io

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets(name TEXT PRIMARY KEY, task TEXT, source TEXT, license_note TEXT, metadata_loaded_at TEXT);
CREATE TABLE IF NOT EXISTS images(dataset TEXT, image_id TEXT, path TEXT, file_present INTEGER DEFAULT 0, readable INTEGER, width INTEGER, height INTEGER,
  expected_width INTEGER, expected_height INTEGER, size_ok INTEGER, label TEXT, license TEXT, patient_id TEXT, lesion_id TEXT, group_id TEXT, extra TEXT, PRIMARY KEY(dataset,image_id));
CREATE TABLE IF NOT EXISTS masks(dataset TEXT, mask_id TEXT, image_id TEXT, annotator TEXT, tool TEXT, skill TEXT, kind TEXT, expected_md5 TEXT, path TEXT,
  file_present INTEGER DEFAULT 0, md5_ok INTEGER, qa_issue TEXT, qa_severity TEXT, usable INTEGER, PRIMARY KEY(dataset,mask_id));
CREATE TABLE IF NOT EXISTS splits(dataset TEXT, task TEXT, image_id TEXT, split TEXT, group_id TEXT, target_mask TEXT, target_kind TEXT, seed INTEGER, PRIMARY KEY(dataset,task,image_id));
CREATE TABLE IF NOT EXISTS audits(dataset TEXT, check_name TEXT, value TEXT, status TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS provenance(file TEXT PRIMARY KEY, source TEXT, sha256 TEXT, bytes INTEGER, retrieved_at TEXT);
CREATE INDEX IF NOT EXISTS ix_masks_img ON masks(dataset,image_id); CREATE INDEX IF NOT EXISTS ix_splits ON splits(dataset,task,split);
"""
NOW = lambda: time.strftime("%Y-%m-%dT%H:%M:%S")


def db_path() -> Path:
    return S.DATA / "derma.db"


class Catalog:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.path)
        self.con.executescript(SCHEMA)

    def close(self): self.con.close()
    def _replace(self, table: str, df: pd.DataFrame, where: str, args: tuple):
        self.con.execute(f"DELETE FROM {table} WHERE {where}", args); df.to_sql(table, self.con, if_exists="append", index=False); self.con.commit()

    # ---------------- IMA++ (official metadata) ----------------
    def load_imapp(self, meta_dir: Path, consensus: str = "MV", seed: int = S.SEED, splits_dir: Path | None = None) -> dict:
        m = io.load(meta_dir); mk = io.masks_table(m["seg"], m["qa"]); it = io.image_table(m["img"], mk); tt = io.training_table(it, consensus)
        sp = io.make_splits(tt, splits_dir or (S.DATA / "metadata" / "splits"), seed); leak = io.leakage(sp)
        c = self.con; c.execute("DELETE FROM datasets WHERE name='imapp'")
        c.execute("INSERT INTO datasets VALUES('imapp','segmentation','https://zenodo.org/records/14201693 (IMA++ masks) + ISIC Archive (images); metadata: github.com/sfu-mial/IMAplusplus',?,?)",
                  ((meta_dir / "PROVENANCE.json").read_text(encoding="utf-8") and json.loads((meta_dir / "PROVENANCE.json").read_text(encoding="utf-8")).get("notes", {}).get("license", ""), NOW()))
        imgs = pd.DataFrame({"dataset": "imapp", "image_id": tt.isic_id, "expected_width": tt.pixels_x, "expected_height": tt.pixels_y, "license": tt.copyright_license,
                             "patient_id": tt.patient_id, "lesion_id": tt.lesion_id, "group_id": tt.group_id.astype(str),
                             "extra": [json.dumps({"n_human": int(n), "annotators": a, "dx1": d1, "dx2": d2, "dx_confirm": dc}) for n, a, d1, d2, dc in zip(tt.n_human, tt.annotators.fillna(""), tt.diagnosis_1, tt.diagnosis_2, tt.diagnosis_confirm_type)]})
        self._replace("images", imgs, "dataset='imapp'", ())
        ms = pd.DataFrame({"dataset": "imapp", "mask_id": mk.seg_filename, "image_id": mk.isic_id, "annotator": mk.annotator, "tool": mk.tool, "skill": mk.skill, "kind": mk.kind,
                           "expected_md5": mk.mask_md5, "qa_issue": mk.qa_issue, "qa_severity": mk.qa_severity, "usable": mk.usable.astype(int)})
        self._replace("masks", ms, "dataset='imapp'", ())
        rows = [pd.DataFrame({"dataset": "imapp", "task": "segmentation", "image_id": d.isic_id, "split": n, "group_id": d.group_id.astype(str), "target_mask": d.target_mask,
                              "target_kind": d.target_kind, "seed": seed}) for n, d in sp.items()]
        self._replace("splits", pd.concat(rows), "dataset='imapp' AND task='segmentation'", ())
        aud = io.metadata_audit(m)
        self.save_audit("imapp", [(k, json.dumps(v) if isinstance(v, (dict, list)) else str(v), "info") for k, v in aud.items()] +
                        [(f"split_{k}", str(v), "ok" if (v == 0 or v is True) else "problem") for k, v in leak.items()])
        self.load_provenance(meta_dir / "PROVENANCE.json")
        return {"audit": aud, "leakage": leak, "split_sizes": {k: len(v) for k, v in sp.items()}, "excluded": int((tt.target_kind == "none").sum())}

    def load_provenance(self, path: Path):
        if not Path(path).exists(): return
        for f, v in json.loads(Path(path).read_text(encoding="utf-8")).get("files", {}).items():
            self.con.execute("INSERT OR REPLACE INTO provenance VALUES(?,?,?,?,?)", (f, v["source"], v["sha256"], v["bytes"], v["retrieved_at"]))
        self.con.commit()

    # ---------------- HAM10000 (needs the real download) ----------------
    def load_ham(self, root: Path, seed: int = S.SEED, splits_dir: Path | None = None, rep_dir: Path | None = None) -> dict:
        from src.data import ham
        stats = ham.audit(root, rep_dir or (S.OUTPUTS / "reports" / "dataset"))
        meta = pd.read_csv((rep_dir or (S.OUTPUTS / "reports" / "dataset")) / "ham10000_audit_images.csv")
        meta = meta[meta.file_found & meta.readable]
        sp = ham.make_splits(meta, splits_dir or (S.DATA / "metadata" / "splits"), seed); leak = ham.check_leakage(sp, meta)
        groups = ham.merged_groups(meta.dropna(subset=["image_id", "dx", "lesion_id"]).reset_index(drop=True))
        c = self.con; c.execute("DELETE FROM datasets WHERE name='ham10000'")
        c.execute("INSERT INTO datasets VALUES('ham10000','classification','https://doi.org/10.7910/DVN/DBW86T (Harvard Dataverse)','CC BY-NC 4.0 per Dataverse record: verify before redistributing',?)", (NOW(),))
        base = meta.dropna(subset=["image_id", "dx", "lesion_id"]).reset_index(drop=True)
        imgs = pd.DataFrame({"dataset": "ham10000", "image_id": base.image_id, "path": base.path, "file_present": 1, "readable": 1, "width": base.width, "height": base.height, "label": base.dx,
                             "lesion_id": base.lesion_id, "group_id": groups.astype(str), "extra": [json.dumps({"md5": a, "dhash": b}) for a, b in zip(base.md5, base.dhash)]})
        self._replace("images", imgs, "dataset='ham10000'", ())
        rows = [pd.DataFrame({"dataset": "ham10000", "task": "classification", "image_id": d.image_id, "split": n, "group_id": d.lesion_id, "seed": seed}) for n, d in sp.items()]
        self._replace("splits", pd.concat(rows), "dataset='ham10000' AND task='classification'", ())
        self.save_audit("ham10000", [(k, json.dumps(v, default=str) if isinstance(v, (dict, list)) else str(v), "info") for k, v in stats.items() if k not in ("problems", "warnings")] +
                        [(p["check"], str(p["value"]), "problem") for p in stats["problems"]] + [(w["check"], str(w["value"]), "warning") for w in stats["warnings"]] +
                        [(f"split_{k}", str(v), "ok" if (v == 0 or v is True) else "problem") for k, v in leak.items()])
        return {"stats": stats, "leakage": leak, "split_sizes": {k: len(v) for k, v in sp.items()}}

    # ---------------- file scans (only here do file-level flags become 1) ----------------
    def refresh_imapp_files(self, images_dir: Path | None, masks_dir: Path | None, meta_dir: Path, check_md5: bool = True) -> dict:
        m = io.load(meta_dir); rep = io.file_audit(m, images_dir, masks_dir, check_md5)
        imgs = io.locate(images_dir, {".jpg", ".jpeg", ".png"}); stems = {Path(n).stem.upper(): str(p) for n, p in imgs.items()}; msk = io.locate(masks_dir, {".png"})
        c = self.con
        for iid, in c.execute("SELECT image_id FROM images WHERE dataset='imapp'").fetchall():
            p = stems.get(iid.upper()); c.execute("UPDATE images SET path=?, file_present=? WHERE dataset='imapp' AND image_id=?", (p, int(p is not None), iid))
        bad = set(rep["masks_md5_bad"]) if rep["masks_md5_bad_count"] <= 50 else None
        for mid, exp in c.execute("SELECT mask_id, expected_md5 FROM masks WHERE dataset='imapp'").fetchall():
            p = msk.get(mid); c.execute("UPDATE masks SET path=?, file_present=? WHERE dataset='imapp' AND mask_id=?", (str(p) if p else None, int(p is not None), mid))
        self.save_audit("imapp", [(f"files_{k}", json.dumps(v) if isinstance(v, (list, dict)) else str(v), "problem" if (k.endswith("_count") and v) else "info") for k, v in rep.items()])
        c.commit(); return rep

    def save_audit(self, dataset: str, rows: list[tuple]):
        self.con.execute("DELETE FROM audits WHERE dataset=? AND (check_name LIKE 'files_%' = ?)", (dataset, int(any(r[0].startswith("files_") for r in rows))))
        self.con.executemany("INSERT INTO audits VALUES(?,?,?,?,?)", [(dataset, a, b, c, NOW()) for a, b, c in rows]); self.con.commit()

    # ---------------- reading ----------------
    def q(self, sql: str, args=()) -> list[tuple]: return self.con.execute(sql, args).fetchall()

    def summary(self) -> dict:
        out = {}
        for name, task, src, lic, loaded in self.q("SELECT * FROM datasets"):
            d = {"task": task, "source": src, "license_note": lic, "metadata_loaded_at": loaded}
            d["images_in_metadata"] = self.q("SELECT COUNT(*) FROM images WHERE dataset=?", (name,))[0][0]
            d["images_on_disk"] = self.q("SELECT COUNT(*) FROM images WHERE dataset=? AND file_present=1", (name,))[0][0]
            d["masks_in_metadata"] = self.q("SELECT COUNT(*) FROM masks WHERE dataset=?", (name,))[0][0]
            d["masks_on_disk"] = self.q("SELECT COUNT(*) FROM masks WHERE dataset=? AND file_present=1", (name,))[0][0]
            d["splits"] = {s: n for s, n in self.q("SELECT split, COUNT(*) FROM splits WHERE dataset=? GROUP BY split", (name,))}
            d["licences"] = {str(l): n for l, n in self.q("SELECT license, COUNT(*) FROM images WHERE dataset=? GROUP BY license", (name,))}
            d["labels"] = {str(l): n for l, n in self.q("SELECT label, COUNT(*) FROM images WHERE dataset=? AND label IS NOT NULL GROUP BY label", (name,))}
            d["leakage_free"] = {"true": True, "false": False}.get((self.q("SELECT value FROM audits WHERE dataset=? AND check_name='split_leakage_free'", (name,)) or [("",)])[0][0].lower())
            d["audit_problems"] = [r[0] for r in self.q("SELECT check_name FROM audits WHERE dataset=? AND status='problem' AND check_name NOT LIKE 'split_%'", (name,))]
            out[name] = d
        out["_provenance"] = [{"file": f, "source": s, "sha256": h, "bytes": b} for f, s, h, b, _ in self.q("SELECT * FROM provenance")]
        return out
