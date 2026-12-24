"""DEV/QA helper: trains tiny SMOKE models on SYNTHETIC data into a temp folder so the UI can be inspected with models present.
Usage: DERMA_MODELS=/tmp/m DERMA_OUTPUTS=/tmp/o python tests/ui/make_smoke_env.py /tmp/work
The resulting models are flagged smoke_test everywhere; never copy them into models/."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config.settings as S
from src.classification import efficientnet, svm
from src.data import ham, imapp
from src.segmentation import unet
from tests.synth_data import make_ham, make_imapp

w = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()); w.mkdir(parents=True, exist_ok=True)
root = make_ham(w / "h", n_lesions=40); meta = ham.load_metadata(root); imgs = ham.index_images(root)
meta["path"] = meta["image_id"].map(lambda i: str(imgs[i])); sp = ham.make_splits(meta, w / "s")
svm.train(sp["train"], sp["val"], sp["test"], out_dir=S.MODELS, rep_dir=S.OUTPUTS / "reports", smoke=True, grid={"C": [1], "gamma": ["scale"], "k": ["all"]})
efficientnet.train(sp["train"].head(24), sp["val"].head(12), sp["test"].head(12), out_dir=S.MODELS, rep_dir=S.OUTPUTS / "reports", epochs_head=1, epochs_ft=1, batch=8, pretrained=False, workers=0, smoke=True)
make_imapp(w / "m", w / "i", n=14); tab = imapp.build_consensus(imapp.index_masks(w / "m"), imapp.index_images(w / "i"), w / "c"); isp = imapp.make_splits(tab, w / "is")
unet.train(isp["train"], isp["val"], isp["test"], out_dir=S.MODELS, rep_dir=S.OUTPUTS / "reports", epochs=1, batch=4, size=64, base=8, workers=0, smoke=True)
print("smoke env ready:", S.MODELS)
