"""Processing Journey: executes real operations on the user's image and records each step.

Every step stores: before/after image files, technique, section id, parameters, a measured result, and
bilingual (en/ar) explanation. Nothing here is a static asset: all images are produced from the input.
Steps are tagged track = "lab" (educational, sections S1/S2/S4/S6) or "pipeline" (what model inference used).
"""
from __future__ import annotations
import json
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from src.features import edges, surf
from src.morphology import ops
from src.preprocessing import basic

TEXT = {
    "resize": ("Resizing", "تغيير الأبعاد", "S1", "Resize (INTER_AREA)",
               "Scales the image to a fixed size so every later step sees the same resolution.",
               "يغيّر حجم الصورة إلى أبعاد ثابتة لتعمل بقية الخطوات على دقة موحدة.",
               "Models and feature extractors need a fixed input size.", "النماذج ومستخرجات الخصائص تحتاج حجم إدخال ثابتًا."),
    "gray": ("Grayscale conversion", "التحويل إلى تدرج الرمادي", "S1", "cvtColor RGB→GRAY",
             "Keeps only brightness. Used here for the educational experiments only; the colour image is preserved.",
             "يحتفظ بالسطوع فقط. يُستخدم هنا للتجارب التعليمية فقط مع الاحتفاظ بالصورة الملونة.",
             "Thresholding, edges and GLCM work on one channel. Colour is kept for EfficientNetB0.", "العتبة والحواف وGLCM تعمل على قناة واحدة، واللون محفوظ لـ EfficientNetB0."),
    "salt_pepper": ("Salt & pepper noise (experiment)", "ضوضاء الملح والفلفل (تجربة)", "S1", "Random impulse noise",
                    "Randomly turns pixels black or white to simulate sensor noise.", "يحوّل بكسلات عشوائية إلى أسود أو أبيض لمحاكاة ضوضاء المستشعر.",
                    "Lets us see how filters recover a damaged image. Not applied to your analysis path.", "لنرى كيف تستعيد المرشحات الصورة التالفة. لا تُطبّق على مسار تحليلك."),
    "median": ("Median filter", "المرشح الوسيط", "S1", "medianBlur",
               "Replaces each pixel with the median of its neighbourhood.", "يستبدل كل بكسل بوسيط جيرانه.",
               "Median filtering removes impulse noise while keeping edges.", "المرشح الوسيط يزيل ضوضاء النبضات مع الحفاظ على الحواف."),
    "gaussian": ("Gaussian blur", "تمويه غاوسي", "S1", "GaussianBlur",
                 "Smooths the image with a bell-shaped kernel.", "يُنعّم الصورة بنواة على شكل جرس.",
                 "Reduces fine noise before thresholding and edge detection.", "يقلل الضوضاء الدقيقة قبل العتبة واكتشاف الحواف."),
    "threshold": ("Otsu thresholding", "العتبة بطريقة أوتسو", "S1", "THRESH_BINARY_INV + OTSU",
                  "Chooses the intensity threshold automatically that best separates dark and bright pixels.",
                  "يختار تلقائيًا عتبة الشدة التي تفصل البكسلات الداكنة عن الفاتحة.",
                  "Gives a rough binary mask used by the morphology experiments. It is not the U-Net segmentation.", "ينتج قناعًا ثنائيًا تقريبيًا تستخدمه تجارب المورفولوجيا. وهو ليس تقسيم U-Net."),
    "opening": ("Opening", "الفتح", "S2", "erode → dilate", "Erosion followed by dilation.", "تآكل يليه تمدد.", "Removes small specks while keeping the main shape.", "يزيل البقع الصغيرة مع الحفاظ على الشكل الرئيسي."),
    "closing": ("Closing", "الإغلاق", "S2", "dilate → erode", "Dilation followed by erosion.", "تمدد يليه تآكل.", "Closes small gaps inside the region.", "يسد الفجوات الصغيرة داخل المنطقة."),
    "fill": ("Region filling", "ملء المناطق", "S2", "flood fill from border", "Fills holes that are not connected to the background.", "يملأ الثقوب غير المتصلة بالخلفية.", "Makes the region solid for shape analysis.", "يجعل المنطقة مصمتة لتحليل الشكل."),
    "components": ("Largest connected component", "أكبر مكوّن متصل", "S2", "connectedComponentsWithStats", "Labels connected blobs and keeps the largest one.", "يرقّم الكتل المتصلة ويحتفظ بأكبرها.", "Discards isolated fragments such as hair or bubbles.", "يتجاهل الأجزاء المعزولة مثل الشعر أو الفقاعات."),
    "boundary": ("Boundary extraction", "استخراج الحدود", "S2", "mask − erode(mask)", "Subtracts the eroded mask from the mask to leave only the outline.", "يطرح القناع المتآكل من القناع ليبقى المحيط فقط.", "Shows the region outline for shape study.", "يُظهر محيط المنطقة لدراسة الشكل."),
    "roberts": ("Roberts edges", "حواف روبرتس", "S4", "2×2 cross gradient", "Small diagonal gradient kernels.", "نوى تدرج قطرية صغيرة.", "Fast but noise-sensitive edge detector.", "كاشف حواف سريع لكنه حساس للضوضاء."),
    "sobel": ("Sobel edges", "حواف سوبل", "S4", "Sobel 3×3", "Horizontal and vertical gradients combined into a magnitude.", "تدرجات أفقية ورأسية مجمعة في مقدار واحد.", "Highlights intensity changes with some smoothing.", "يبرز تغيرات الشدة مع قدر من التنعيم."),
    "prewitt": ("Prewitt edges", "حواف بريويت", "S4", "Prewitt 3×3", "Like Sobel with uniform weights.", "مثل سوبل بأوزان متساوية.", "A simple alternative gradient operator.", "مؤثر تدرج بسيط بديل."),
    "canny": ("Canny edges", "حواف كاني", "S4", "Canny", "Gradient, non-maximum suppression and hysteresis thresholds.", "تدرج وكبت غير الأعظم وعتبات هستيرية.", "Gives thin, connected edges. Edge detection alone is not segmentation.", "يعطي حوافًا رفيعة متصلة. اكتشاف الحواف وحده ليس تقسيمًا."),
    "harris": ("Harris corners", "زوايا هاريس", "S4", "cornerHarris", "Finds points where intensity changes strongly in all directions.", "يجد نقاطًا تتغير فيها الشدة بقوة في كل الاتجاهات.", "Local structure study only; not used by the classifiers.", "لدراسة البنية المحلية فقط؛ لا تستخدمه النماذج."),
    "sift": ("SIFT keypoints", "نقاط SIFT", "S4", "SIFT", "Scale-invariant keypoints with orientation.", "نقاط مفتاحية ثابتة التدرج مع اتجاه.", "Experiment on local features; not part of the final classifiers.", "تجربة على الخصائص المحلية؛ ليست جزءًا من المصنفات النهائية."),
    "surf": ("SURF-style keypoints", "نقاط على نمط SURF", "S6", "Integral image + approx. Hessian + Haar orientation",
             "A from-scratch re-implementation of the SURF stages (integral image, approximate Hessian, Haar orientation, 64-d descriptor). It is not OpenCV's SURF.",
             "إعادة تنفيذ من الصفر لمراحل SURF (الصورة التكاملية وهيسيان التقريبي واتجاه Haar ووصف من 64 بعدًا). وهي ليست SURF الخاصة بـ OpenCV.",
             "Demonstrates SURF concepts. This is not OpenCV SURF.", "توضح مفاهيم SURF. هذه ليست SURF الأصلية في OpenCV."),
}


TEXT.update({
    "p_effnet_prep": ("EfficientNetB0 input (RGB)", "مدخل EfficientNetB0 (RGB)", "—", "Resize 224×224 + ImageNet normalisation",
                      "Resizes the colour image to the network's input size. Colour is kept: no grayscale.", "يغيّر حجم الصورة الملونة إلى حجم مدخل الشبكة مع الحفاظ على اللون دون تحويل إلى رمادي.",
                      "EfficientNetB0 was pre-trained on RGB images and colour carries diagnostic information.", "تم تدريب EfficientNetB0 مسبقًا على صور RGB، واللون يحمل معلومات مهمة."),
    "p_unet": ("U-Net lesion segmentation", "تقسيم الآفة بنموذج U-Net", "—", "U-Net (consensus-mask training)",
               "A trained U-Net predicts a mask of the lesion region; the overlay outlines it.", "يتنبأ نموذج U-Net المدرب بقناع لمنطقة الآفة، ويوضح الإطار حدودها.",
               "Separates the lesion from the surrounding skin. This is the segmentation used by the system.", "يفصل الآفة عن الجلد المحيط، وهو التقسيم المعتمد في النظام."),
    "p_svm_features": ("SVM feature extraction", "استخراج خصائص SVM", "S3", "Colour hist + GLCM + HOG + shape + gradients",
                       "Builds a numeric feature vector. Shape features use a classical Otsu+morphology mask (the same used when the SVM was trained).",
                       "يبني متجه خصائص رقميًا. تستخدم خصائص الشكل قناعًا كلاسيكيًا (أوتسو + مورفولوجيا) هو نفسه المستخدم عند تدريب SVM.",
                       "The SVM learns from these handcrafted features instead of raw pixels.", "يتعلم SVM من هذه الخصائص المصممة يدويًا بدل البكسلات الخام."),
})


class Journey:
    def __init__(self, out_dir: Path, rgb: np.ndarray, analysis_id: str | None = None):
        self.id = analysis_id or uuid.uuid4().hex[:12]
        self.dir = Path(out_dir) / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.steps: list[dict] = []
        self.original = rgb
        basic.save_image(self.dir / "original.png", rgb)

    def _save(self, name: str, img: np.ndarray) -> str:
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        basic.save_image(self.dir / name, img)
        return name

    def record(self, key: str, before: np.ndarray, after: np.ndarray, params: dict, result: dict, track: str = "lab", ok: bool = True, note: str | None = None) -> None:
        t = TEXT[key]
        i = len(self.steps) + 1
        self.steps.append({
            "index": i, "key": key, "track": track, "section": t[2], "technique": t[3], "ok": ok,
            "name": {"en": t[0], "ar": t[1]}, "what": {"en": t[4], "ar": t[5]}, "why": {"en": t[6], "ar": t[7]},
            "params": params, "result": result, "note": note,
            "before": self._save(f"{i:02d}_{key}_before.png", before), "after": self._save(f"{i:02d}_{key}_after.png", after),
            "executed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })

    def save(self) -> dict:
        doc = {"analysis_id": self.id, "steps": self.steps}
        (self.dir / "journey.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        return doc


def _g3(g): return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


def run_processing_lab(rgb: np.ndarray, out_dir: Path, analysis_id: str | None = None, size: int = 256, seed: int = 42,
                       journey: "Journey | None" = None) -> dict:
    """Run the educational Lab (S1, S2, S4, S6) on the user's image. All outputs are computed here.
    Pass an existing `journey` to append to it (its caller then saves it)."""
    J = journey or Journey(out_dir, rgb, analysis_id)
    small = basic.resize(rgb, (size, size))
    J.record("resize", rgb, small, {"size": [size, size]}, {"in": list(rgb.shape[:2]), "out": [size, size]})
    gray = basic.to_gray(small)
    J.record("gray", small, _g3(gray), {}, {"mean": round(float(gray.mean()), 2), "std": round(float(gray.std()), 2)})
    noisy = basic.add_salt_pepper(gray, 0.04, seed)
    J.record("salt_pepper", _g3(gray), _g3(noisy), {"amount": 0.04, "seed": seed}, {"changed_pixels": int((noisy != gray).sum())})
    med = basic.median_filter(noisy, 5)
    J.record("median", _g3(noisy), _g3(med), {"ksize": 5}, {"mae_vs_clean": round(float(np.abs(med.astype(int) - gray).mean()), 3), "mae_noisy_vs_clean": round(float(np.abs(noisy.astype(int) - gray).mean()), 3)})
    blur = basic.gaussian_blur(gray, 5)
    J.record("gaussian", _g3(gray), _g3(blur), {"ksize": 5}, {"laplacian_var_before": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2), "laplacian_var_after": round(float(cv2.Laplacian(blur, cv2.CV_64F).var()), 2)})
    mask, t = basic.threshold(blur, "otsu")
    J.record("threshold", _g3(blur), _g3(mask), {"method": "otsu"}, {"threshold": t, "foreground_pct": round(100 * float((mask > 0).mean()), 2)})
    se = ops.structuring_element("ellipse", 5)
    o = ops.opening(mask, se); J.record("opening", _g3(mask), _g3(o), {"se": "ellipse 5x5"}, {"removed_px": int((mask > 0).sum() - (o > 0).sum())})
    c = ops.closing(o, se); J.record("closing", _g3(o), _g3(c), {"se": "ellipse 5x5"}, {"added_px": int((c > 0).sum() - (o > 0).sum())})
    f = ops.fill_regions(c); J.record("fill", _g3(c), _g3(f), {}, {"filled_px": int((f > 0).sum() - (c > 0).sum())})
    cc = ops.connected_components(f); lc = ops.largest_component(f)
    J.record("components", _g3(f), _g3(lc), {"connectivity": 8}, {"components": cc["count"], "largest_area_px": cc["components"][0]["area"] if cc["count"] else 0})
    bd = ops.boundary(lc); J.record("boundary", _g3(lc), _g3(bd), {"se": "rect 3x3"}, {"boundary_px": int((bd > 0).sum())})
    g = basic.gaussian_blur(gray, 3)
    for key, fn in (("roberts", edges.roberts), ("sobel", edges.sobel), ("prewitt", edges.prewitt)):
        e = fn(g); J.record(key, _g3(gray), _g3(e), {}, {"mean_magnitude": round(float(e.mean()), 2)})
    cn = edges.canny(gray, 50, 150); J.record("canny", _g3(gray), _g3(cn), {"low": 50, "high": 150}, {"edge_px": int((cn > 0).sum())})
    _, cm = edges.harris(gray); J.record("harris", small, edges.draw_corners(small, cm), {"k": 0.04}, {"corner_px": int(cm.sum())})
    kps, _ = edges.sift(gray); J.record("sift", small, edges.draw_keypoints(small, kps), {"nfeatures": 500}, {"keypoints": len(kps)})
    real = surf.opencv_surf_available()
    sk = surf.detect(gray); kk, desc = surf.describe(gray, sk[:40])
    J.record("surf", small, surf.draw(small, kk), {"sizes": [9, 15, 21], "descriptor_dim": 64},
             {"keypoints": len(sk), "described": len(kk), "opencv_surf_available": real}, note="surf_style_only" if real else "opencv_surf_unavailable")
    return J.save() if journey is None else {"analysis_id": J.id, "steps": J.steps}
