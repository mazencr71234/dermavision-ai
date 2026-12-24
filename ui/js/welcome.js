/* DermaVision AI — Welcome page interactions, i18n, parallax & ambient particles */
(function () {
  const I18N = {
    en: {
      brand_sub: "Medical Intelligence",
      nav_vision: "The Vision",
      nav_process: "The Process",
      nav_intel: "The Intelligence",
      nav_launch: "Launch Platform",
      hero_eyebrow: "DermaVision AI · Medical Intelligence",
      hero_h1: "A Deeper Perspective on Skin.",
      hero_h1_sub: "Beyond What the Eye Can See.",
      hero_body: "Exploring skin intelligence through medical imaging and artificial intelligence.",
      hero_cta: "Explore Platform",
      hero_secondary: "Read the Vision",
      meta_classes_k: "Lesion Classes",
      meta_classes_v: "7 Clinical Taxa",
      meta_models_k: "Architecture",
      meta_models_v: "EffNetB0 · SVM · U-Net",
      meta_lang_k: "Bilingual Interface",
      meta_lang_v: "English & العربية",
      cap_epidermis: "Epidermis",
      cap_contour: "Lesion Boundary",
      cap_scan: "AI Scan Plane",
      s1_label: "The Vision",
      s1_title: "Precision imaging meets disciplined scientific clarity.",
      s1_lead: "DermaVision AI is built as a research and educational platform connecting classical medical image processing with modern deep learning for dermoscopic skin-lesion analysis.",
      s1_body: "Every visual layer — from noise suppression and contrast enhancement to morphological structure, lesion boundary segmentation, and multi-model classification — is made transparent and inspectable. Designed to illuminate how artificial intelligence interprets skin patterns while respecting clinical boundaries.",
      c_akiec: "Actinic keratoses & intraepithelial carcinoma",
      c_bcc: "Basal cell carcinoma",
      c_bkl: "Benign keratosis-like lesions",
      c_df: "Dermatofibroma",
      c_mel: "Melanoma",
      c_nv: "Melanocytic nevi",
      c_vasc: "Vascular lesions",
      s2_label: "The Process",
      s2_title: "Six transparent stages from dermoscopy to insight.",
      p1_t: "Image Input",
      p1_d: "Automated validation verifies format, integrity, resolution, sharpness, brightness, and contrast while always preserving the original image.",
      p2_t: "Preprocessing",
      p2_d: "Targeted color-preserving resizing, grayscale analysis, salt-and-pepper noise simulation, and median and Gaussian filtering.",
      p3_t: "Morphology",
      p3_d: "Otsu thresholding, opening, closing, region filling, connected-component labeling, and boundary extraction for structural clarity.",
      p4_t: "Feature Extraction",
      p4_d: "Edges (Roberts, Sobel, Prewitt, Canny), corners (Harris), keypoints (SIFT, SURF-style), GLCM texture, HOG, color histograms, and shape descriptors.",
      p5_t: "Segmentation",
      p5_d: "U-Net delineates the lesion contour with hole filling and largest-component postprocessing, visualised as both mask and clinical overlay.",
      p6_t: "Classification",
      p6_d: "Parallel inference from EfficientNetB0 and RBF-SVM across all seven HAM10000 lesion classes with full score distributions.",
      s3_label: "The Intelligence",
      s3_title: "Complementary models guided by scientific evidence.",
      i_eff_tag: "Deep Learning · Primary Classifier",
      i_eff_title: "EfficientNetB0",
      i_eff_desc: "Transfer-learned convolutional architecture operating on full RGB dermoscopic images to capture subtle pigmentation networks and asymmetric visual cues across all seven classes.",
      i_svm_title: "SVM Baseline",
      i_svm_desc: "Calibrated RBF Support Vector Machine trained on handcrafted color, GLCM texture, HOG, and classical morphological shape descriptors.",
      i_unet_title: "U-Net Segmentation",
      i_unet_desc: "Encoder–decoder architecture with skip connections producing high-resolution lesion masks and area-fraction measurements.",
      i_rag_title: "Evidence-Grounded Assistant",
      i_rag_desc: "Multilingual semantic retrieval over curated peer-reviewed dermatology literature via FAISS — answering concisely in Arabic and English without external API keys.",
      s4_label: "Enter the Platform",
      s4_title: "Begin Exploring DermaVision AI.",
      s4_body: "Launch the full interactive workspace to analyse dermoscopic images, inspect every processing stage, review real metrics, and ask evidence-grounded questions.",
      s4_cta: "Explore Platform",
      foot_note: "Research and educational prototype. Not a medical device and not a diagnosis.",
    },
    ar: {
      brand_sub: "الذكاء الطبي",
      nav_vision: "الرؤية",
      nav_process: "العملية",
      nav_intel: "الذكاء",
      nav_launch: "الدخول للمنصة",
      hero_eyebrow: "DermaVision AI · الذكاء الطبي",
      hero_h1: "منظور أعمق للجلد.",
      hero_h1_sub: "ما وراء ما تراه العين.",
      hero_body: "استكشاف ذكاء الجلد عبر التصوير الطبي والذكاء الاصطناعي.",
      hero_cta: "استكشف المنصة",
      hero_secondary: "اقرأ الرؤية",
      meta_classes_k: "فئات الآفات",
      meta_classes_v: "٧ فئات سريرية",
      meta_models_k: "المعمارية",
      meta_models_v: "EffNetB0 · SVM · U-Net",
      meta_lang_k: "واجهة ثنائية اللغة",
      meta_lang_v: "العربية و English",
      cap_epidermis: "البشرة",
      cap_contour: "حدود الآفة",
      cap_scan: "مستوى المسح الذكي",
      s1_label: "الرؤية",
      s1_title: "دقة التصوير الطبي تلتقي بالوضوح العلمي المنهجي.",
      s1_lead: "صُممت منصة DermaVision AI كمنظومة بحثية وتعليمية تربط تقنيات معالجة الصور الطبية الكلاسيكية بالتعلم العميق الحديث لتحليل صور الآفات الجلدية الديرموسكوبية.",
      s1_body: "كل طبقة بصرية — من تنقية الضوضاء وتحسين التباين إلى العمليات المورفولوجية وتقسيم حدود الآفة والتصنيف متعدد النماذج — تُعرض بشفافية كاملة وقابلة للفحص التفاعلي مع احترام الحدود السريرية.",
      c_akiec: "التقرنات السفعية والسرطان داخل الظهارة",
      c_bcc: "سرطان الخلايا القاعدية",
      c_bkl: "الآفات الشبيهة بالتقرن الحميد",
      c_df: "الورم الليفي الجلدي",
      c_mel: "الميلانوما",
      c_nv: "الشامات الميلانينية",
      c_vasc: "الآفات الوعائية",
      s2_label: "العملية",
      s2_title: "ست مراحل شفافة من صورة الديرموسكوب إلى الفهم.",
      p1_t: "إدخال الصورة",
      p1_d: "تحقق آلي من الصيغة وسلامة الملف والدقة والحدة والسطوع والتباين مع الاحتفاظ الدائم بالصورة الأصلية.",
      p2_t: "المعالجة الأولية",
      p2_d: "إعادة تحجيم تحافظ على الألوان، وتحليل التدرج الرمادي، وتقليل الضوضاء باستخدام مرشحات Median و Gaussian.",
      p3_t: "المورفولوجيا",
      p3_d: "عتبة Otsu وعمليات الفتح والإغلاق وملء المناطق والمكونات المتصلة واستخراج الحدود لتوضيح بنية الآفة.",
      p4_t: "استخراج الخصائص",
      p4_d: "كشف الحواف (Roberts و Sobel و Prewitt و Canny)، والزوايا (Harris)، ونقاط المفتاح، وملمس GLCM، و HOG، واللون، والشكل.",
      p5_t: "التقسيم",
      p5_d: "شبكة U-Net تحدد حدود الآفة بدقة مع ملء الفجوات وعرض القناع والتراكب البصري ونسبة المساحة.",
      p6_t: "التصنيف",
      p6_d: "استدلال متوازٍ من EfficientNetB0 و RBF-SVM عبر الفئات السبع مع توزيع كامل لدرجات النماذج.",
      s3_label: "الذكاء",
      s3_title: "نماذج متكاملة يستند فيها التفسير إلى الأدلة العلمية.",
      i_eff_tag: "تعلم عميق · المصنف الرئيسي",
      i_eff_title: "EfficientNetB0",
      i_eff_desc: "معمارية تعلم عميق بالنقل تعمل على صور الديرموسكوب الملونة RGB لالتقاط الشبكات الصبغية الدقيقة والمؤشرات البصرية غير المتماثلة عبر الفئات السبع.",
      i_svm_title: "SVM الأساسي",
      i_svm_desc: "آلة متجهات داعمة بنواة RBF مدربة على خصائص اللون وملمس GLCM و HOG وقياسات الشكل المورفولوجي.",
      i_unet_title: "تقسيم U-Net",
      i_unet_desc: "معمارية مُرمِّز–مُفكِّك بوصلات تخطٍ تُنتج أقنعة دقيقة للآفة وتقيس نسبتها المساحية من الصورة.",
      i_rag_title: "المساعد الطبي المستند للأدلة",
      i_rag_desc: "استرجاع دلالي متعدد اللغات عبر FAISS من مراجع علمية محكّمة — يجيب بإيجاز بالعربية والإنجليزية دون الحاجة لمفاتيح API خارجية.",
      s4_label: "دخول المنصة",
      s4_title: "ابدأ استكشاف DermaVision AI.",
      s4_body: "افتح مساحة العمل التفاعلية الكاملة لتحليل صور الديرموسكوب واستعراض كل خطوة معالجة ومراجعة المقاييس الفعلية وطرح أسئلتك العلمية.",
      s4_cta: "استكشف المنصة",
      foot_note: "نموذج بحثي وتعليمي وليس جهازًا طبيًا ولا يُعد تشخيصًا.",
    },
  };

  function applyLang(l) {
    const lang = l === "ar" ? "ar" : "en";
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
    try { localStorage.setItem("derma.lang", lang); } catch (_) {}
    document.querySelectorAll("[data-w]").forEach((el) => {
      const k = el.dataset.w;
      if (I18N[lang][k] != null) el.textContent = I18N[lang][k];
    });
    const arrow = lang === "ar" ? "←" : "→";
    document.querySelectorAll(".arrow").forEach((el) => { el.textContent = arrow; });
  }

  document.querySelectorAll(".w-lang button").forEach((btn) => {
    btn.addEventListener("click", () => applyLang(btn.dataset.l));
  });
  let saved = "en";
  try { saved = localStorage.getItem("derma.lang") || "en"; } catch (_) {}
  applyLang(saved);

  // Navbar scroll state
  const nav = document.getElementById("wNav");
  const onScroll = () => nav.classList.toggle("scrolled", window.scrollY > 36);
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // Reveal on scroll
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } });
  }, { threshold: 0.12 });
  document.querySelectorAll(".reveal").forEach((el) => io.observe(el));

  // Subtle mouse parallax for 3D microscopic specimen
  const stage = document.getElementById("specimenStage");
  const stack = document.getElementById("specimenStack");
  if (stage && stack && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    let tx = 0, ty = 0, cx = 0, cy = 0;
    addEventListener("pointermove", (e) => {
      const r = stage.getBoundingClientRect();
      const nx = ((e.clientX - (r.left + r.width / 2)) / Math.max(window.innerWidth, 1)) * 2;
      const ny = ((e.clientY - (r.top + r.height / 2)) / Math.max(window.innerHeight, 1)) * 2;
      tx = Math.max(-1, Math.min(1, nx));
      ty = Math.max(-1, Math.min(1, ny));
    }, { passive: true });
    (function loop() {
      cx += (tx - cx) * 0.045;
      cy += (ty - cy) * 0.045;
      stack.style.transform = `rotateX(${56 - cy * 8}deg) rotateZ(${-28 + cx * 12}deg)`;
      requestAnimationFrame(loop);
    })();
  }

  // Subtle ambient microscopic particles
  const canvas = document.getElementById("particles");
  if (canvas && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const ctx = canvas.getContext("2d");
    let w = 0, h = 0;
    const resize = () => {
      w = canvas.width = window.innerWidth;
      h = canvas.height = window.innerHeight;
    };
    resize();
    addEventListener("resize", resize);
    const colors = ["rgba(45,119,117,0.55)", "rgba(214,174,112,0.42)", "rgba(217,130,114,0.36)"];
    const pts = Array.from({ length: 42 }, (_, i) => ({
      x: Math.random() * w,
      y: Math.random() * h,
      r: Math.random() * 1.9 + 0.6,
      vx: (Math.random() - 0.5) * 0.18,
      vy: (Math.random() - 0.5) * 0.14 - 0.04,
      c: colors[i % colors.length],
    }));
    (function tick() {
      ctx.clearRect(0, 0, w, h);
      for (const p of pts) {
        p.x += p.vx; p.y += p.vy;
        if (p.x < -10) p.x = w + 10; if (p.x > w + 10) p.x = -10;
        if (p.y < -10) p.y = h + 10; if (p.y > h + 10) p.y = -10;
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle = p.c;
        ctx.fill();
      }
      requestAnimationFrame(tick);
    })();
  }

  // Lightly reflect live backend availability in status dots (no developer jargon)
  fetch("/api/status").then((r) => r.ok ? r.json() : null).then((s) => {
    if (!s || !s.models) return;
    if (s.models.efficientnet && s.models.efficientnet.available) document.getElementById("dotEff")?.classList.add("live");
    if (s.models.svm && s.models.svm.available) document.getElementById("dotSvm")?.classList.add("live");
    if (s.models.unet && s.models.unet.available) document.getElementById("dotUnet")?.classList.add("live");
    if (s.rag && s.rag.index_built) document.getElementById("dotRag")?.classList.add("live");
  }).catch(() => {});
})();
