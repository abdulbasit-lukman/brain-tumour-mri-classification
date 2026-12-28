# Design notes

## The one-sentence version
I trained a lightweight image classifier to tell meningioma, glioma and
pituitary tumour apart on contrast-enhanced MRI slices, and — the important
part — I evaluated it on patients the model had never seen, then checked
whether its Grad-CAM saliency actually lands on the tumour an expert outlined.

## Why patient-level splitting matters (the core idea)
Each patient contributes many slices (median 13, up to 38) — adjacent cuts
through the same tumour, on the same scanner, in the same session. If you
split randomly by slice, near-duplicates of test slices sit in the training
set and the model partly memorises patients and scanners instead of learning
what distinguishes tumour types. Accuracy looks great and means little.
This dataset ships patient IDs, so there is no excuse: I split by patient,
stratified by tumour type, with zero overlap asserted in code. The README
also reports a random slice-level split with the identical protocol, so the
size of the leakage effect is visible rather than hidden.

A caveat I keep in mind: patient IDs are only as good as the source data.
If the same person appeared under two IDs, or slices were duplicated across
patients in the original collection, my split would not catch it. I verified
what I could — 233 unique patient IDs, each with a single tumour type — and
I state the rest as an assumption.

## Why MobileNetV2 + logistic regression
- MobileNetV2 is a small convolutional network (~3.5M parameters) designed
  for phones. It keeps this whole pipeline trainable on CPU with no GPU,
  which makes the project reproducible for anyone, including me.
- It was pretrained on ImageNet (1.2M everyday photos). Transfer learning:
  early layers already detect edges and textures, so with ~2,100 training
  slices I only train a multinomial logistic-regression head on its 1280
  pooled features. Less overfitting, and the head is a linear score I can
  fold back into Grad-CAM exactly.
- `class_weight="balanced"` because glioma slices outnumber meningioma
  roughly 2:1; without it the head can buy accuracy by under-calling the
  minority class, and meningioma recall is exactly what I want to watch.
- Trade-off: freezing the backbone leaves accuracy on the table versus
  fine-tuning. That is future work; this is the honest lightweight baseline,
  and its gap to fine-tuned results in the literature is expected, not a bug.

## Why these metrics
- Accuracy alone hides the class imbalance, so I lead with balanced
  accuracy and macro-F1 alongside it.
- Per-class recall (sensitivity) is the clinically legible number: of the
  slices that truly are glioma, how many did I catch? Confusing glioma with
  a typically benign meningioma is a different error from the reverse, and
  the confusion matrix shows which way mistakes fall.
- One-vs-rest ROC-AUC summarises ranking quality across thresholds.
- Slice-level metrics are not patient diagnosis. I also aggregate slice
  probabilities per patient (mean probability, then argmax) and report
  patient-level accuracy on the held-out patients — that is closer to the
  unit a clinician cares about, though still not a diagnosis.

## Grad-CAM — what it does and does not prove
Grad-CAM highlights regions that most increased the predicted class score.
This dataset is unusually kind to explainability checks: every slice has an
expert tumour mask, so instead of eyeballing a few heatmaps I measure
agreement across the whole test set — the fraction of CAM mass inside the
mask (against the mask's area fraction as the chance baseline) and how often
the CAM peak falls inside the mask (the pointing game). The figure still
shows individual examples, including a mistake, next to the expert outline.

Even good agreement is a sanity check, not proof of clinical reasoning.
Tumour type correlates with location (pituitary tumours sit in the pituitary
gland; meningiomas arise from the meninges), slice view and acquisition
details can leak class information, and saliency can look plausible for the
wrong reasons. A neuroradiologist would need to judge whether the model
uses tumour appearance or shortcuts.

## Limitations to state before anyone asks
1. **Every slice contains a tumour.** There is no "no tumour" class, so
   this model cannot detect whether a tumour is present — it only sorts
   known-tumour slices into three types. Shown a healthy scan, it would
   still confidently pick one of the three.
2. **Not a diagnostic device.** No clinical validation, no calibration
   study, no regulatory approval. Research and education only.
3. Two hospitals in China, 2005–2010, one sequence (T1 contrast-enhanced).
   Performance on Nigerian scanners, other protocols, or other populations
   is unproven — local validation is the key next step.
4. Small patient count (233; 37 in test), so test metrics carry real
   uncertainty; a few patients either way move the numbers.
5. Frozen backbone and 224×224 downsampling from 512×512 discard detail;
   fine-tuning and larger inputs would likely help.
6. Single split, not cross-validation. The original release provides
   5-fold indices; running those folds is the natural robustness check.

## Likely questions and short answers
- "Why is your accuracy lower than papers reporting 98–99%?" — Those
  usually fine-tune large networks and often split by slice, leaking
  patients across splits. My random-split comparison shows the inflation
  on this exact protocol; the patient-split number estimates performance
  on a new patient, with a frozen phone-sized backbone.
- "Can it tell if I have a tumour?" — No. Every training slice has one;
  there is no healthy class. That is the first limitation in the README.
- "Could you fine-tune for higher accuracy?" — Probably, and it is listed
  as future work. The frozen model is the reproducible CPU baseline.
- "What would make this stronger?" — Patient-level cross-validation,
  fine-tuning with proper augmentation, calibration, Grad-CAM reviewed by
  a neuroradiologist, and ideally external validation on scans from a
  different hospital — a Nigerian cohort would be the meaningful test for
  the setting I care about.
