# Brain Tumour Type Classification from MRI Slices

**Question:** Can a lightweight transfer-learning model distinguish
meningioma, glioma and pituitary tumour on contrast-enhanced MRI slices —
how well does it do on **patients it has never seen**, and does it actually
look at the tumour?

Many published results on this dataset split slices randomly, so adjacent
slices of the same patient's tumour appear in both training and test sets
(leakage), and report 95–99% accuracy. This project's differentiator is
methodological: **patient-level train/validation/test splits with zero
patient overlap**, a same-protocol random-split comparison that quantifies
the leakage effect, and Grad-CAM saliency checked **quantitatively against
the expert tumour masks** across the whole test set — not just eyeballed on
a few favourable examples. That last check is uncomfortable, and I report
it anyway (below).

> **Not a diagnostic device.** Every slice in this dataset contains a
> tumour; there is no "no tumour" class, so this model cannot detect
> whether a tumour is present. It only sorts known-tumour slices into
> three types. Research and education only.

## Headline results (held-out patients)

Test set: 498 slices from 37 patients never seen in training
(117 meningioma, 222 glioma, 159 pituitary).

| Metric | Patient-level split (honest) | Random slice split (leaky, for comparison) |
|---|---|---|
| Accuracy | **0.871** | 0.900 |
| Balanced accuracy | **0.840** | 0.885 |
| Macro F1 | **0.846** | 0.884 |
| ROC-AUC (macro, one-vs-rest) | **0.967** | 0.976 |

Per-class test performance (patient-level split):

| Class | Support | Precision | Recall (sensitivity) | F1 |
|---|---|---|---|---|
| Meningioma | 117 | 0.802 | **0.624** | 0.702 |
| Glioma | 222 | 0.875 | 0.946 | 0.909 |
| Pituitary | 159 | 0.904 | 0.950 | 0.926 |

Confusion matrix (rows = true, columns = predicted, in the order above):
`[[73, 29, 15], [11, 210, 1], [7, 1, 151]]`. The weak spot is meningioma:
only 62% of meningioma slices are caught, with most misses read as glioma.
Aggregating slice probabilities per patient (mean probability, then argmax)
gives **patient-level accuracy 0.892 (33/37 patients)**. Validation set
(34 different patients, 446 slices): accuracy 0.859, balanced accuracy
0.848, macro F1 0.827, ROC-AUC 0.958, patient-level accuracy 0.882 (30/34).
Full numbers in [`results/metrics.json`](results/metrics.json).

**Reading the leakage comparison honestly:** with a frozen pretrained
backbone, the random slice split inflates accuracy by ~2.9 points, balanced
accuracy by ~4.5 points and macro F1 by ~3.8 points (AUC by 0.009). The two
test sets differ in size and class mix, so this is indicative, not perfectly
controlled. The patient-level numbers are the ones that estimate performance
on a new patient — and they are well below the 95–99% headline accuracies
commonly reported on this dataset with slice-level splits and fine-tuned
networks. Part of that gap is leakage in those reports; part is my frozen
backbone. Both parts are the point of reporting it this way.

![Split comparison](figures/split_comparison.svg)
![Confusion matrix](figures/confusion_matrix.svg)
![ROC curve](figures/roc_curve.svg)

## Does it look at the tumour? (Grad-CAM vs expert masks)

Every slice ships with an expert-drawn tumour mask, so I measured Grad-CAM
agreement on all 498 test slices instead of trusting a few heatmaps:

- Mean fraction of Grad-CAM mass inside the tumour mask: **0.031**
  (median 0.019), against a chance baseline of **0.016** (the mask's mean
  area fraction). Saliency is only about twice as concentrated on the
  tumour as chance.
- Pointing game — CAM peak inside the mask: **6.4%** of slices.

So no: this classifier mostly does **not** base its decision on the tumour
region itself. It likely exploits surrounding anatomy, tumour location,
slice view and acquisition context — cues that correlate with tumour type
in this collection but may not generalise. The accuracy above should be
read with that in mind. This is exactly why I measured it: a model can
score 0.87 and still be right for the wrong reasons.

![Grad-CAM examples](figures/gradcam_examples.svg)

Examples are from held-out patients: a correct slice per class and the most
confident mistake, each with the expert mask outlined in the bottom row.
Note also the extreme probabilities (several at ~1.00, including the
mistake): the head is overconfident, and I have not calibrated it.

## Dataset

Jun Cheng brain tumour dataset (figshare): 3,064 T1-weighted
contrast-enhanced MRI slices (512×512) from 233 patients — meningioma 708
slices / 82 patients, glioma 1,426 / 89, pituitary 930 / 62 — acquired at
Nanfang Hospital, Guangzhou, and the General Hospital of Tianjin Medical
University, 2005–2010. Each slice has a pathologically confirmed label, an
expert tumour mask and a patient ID. Verified on download: 3,064 slices,
233 unique patient IDs, each patient with a single tumour type, median 13
slices per patient (range 1–38).

- Original release: https://doi.org/10.6084/m9.figshare.1512427
- Download used here (parquet conversion of the same release, no account
  needed): https://huggingface.co/datasets/chehablab/JCBTD
- Source papers: Cheng et al. 2015, *PLOS ONE* 10(10):e0140381;
  Cheng et al. 2016, *PLOS ONE* 11(6):e0157272.
- **Licence: CC BY 4.0** (as stated on the figshare release and the
  conversion). Raw data is **not redistributed** in this repo (`data/` is
  gitignored); download it from the link above and cite Cheng et al.

Patient IDs make honest evaluation possible here, with one assumption I
cannot verify from the data alone: that IDs are not duplicated for the same
person and slices are not duplicated across patients in the source
collection. If either happened upstream, my split would not catch it.

## Method

1. **Patient-level split (seed 42), stratified by tumour type**, 70/15/15:
   train 162 patients / 2,120 slices · validation 34 / 446 · test 37 / 498.
   Zero patient overlap, asserted in code; patient lists are recorded in
   `results/metrics.json`.
2. **Model:** MobileNetV2 pretrained on ImageNet, backbone frozen,
   224×224 input, 1280-d pooled features → multinomial logistic regression
   (standardised features, C=1.0, `class_weight="balanced"` so the head
   cannot buy accuracy by under-calling meningioma). MobileNetV2
   (~3.5M parameters) keeps the pipeline trainable on CPU.
3. **Augmentation:** horizontal flips of training slices only (via flipped
   feature extraction). No augmentation touches validation/test.
4. **Leakage comparison:** identical protocol retrained on a naive random
   slice-level 70/15/15 split, evaluated on its test set, clearly labelled.
5. **Explainability:** Grad-CAM on the final convolutional block against
   the exact evaluated classifier (scaler folded into the head weights),
   for the predicted class; agreement with expert masks measured on every
   test slice (CAM mass inside mask, pointing game), plus example figures
   including a confident mistake.
6. **Patient-level aggregation:** mean slice probability per patient,
   reported alongside slice-level metrics.

## Limitations

- **Not a diagnostic device, and no "no tumour" class** (see the note at
  the top). Shown a healthy scan, the model would still pick one of the
  three tumour types, probably confidently.
- **Saliency mostly misses the tumour** (above). Until that is understood
  and fixed — e.g. mask-guided training, tighter crops, fine-tuning with
  localisation checks — the accuracy should not be trusted to transfer.
- **Two hospitals, one country, 2005–2010, one sequence.** Performance on
  Nigerian scanners, other protocols or other populations is unproven;
  external/local validation is the key next step.
- **Small patient count:** 37 test patients, so test metrics carry real
  uncertainty. This is a single split, not cross-validation; the original
  release's 5-fold indices are the natural robustness check.
- **Frozen backbone, downsampled input** (512→224): fine-tuning would
  likely raise accuracy; this is the lightweight, CPU-trainable baseline.
- **Overconfident probabilities;** no calibration analysis.
- **Patient-ID assumption** (above): split integrity rests on the source
  IDs being correct and unique per person.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data
curl -L -o data/jcbt.parquet \
  https://huggingface.co/datasets/chehablab/JCBTD/resolve/main/data/train-00000-of-00001.parquet
.venv/bin/python train.py --smoke   # tiny subset, verifies the pipeline
.venv/bin/python train.py           # full run; features cached in data/
```

Compute note: the full run here was CPU-only and took ~8.5 minutes
wall-clock on a shared VM (feature extraction for 3,064 slices plus flipped
copies dominated; the Grad-CAM/mask pass over 498 test slices took ~80 s).
With the feature cache present, retraining the head and regenerating
figures/metrics takes a couple of minutes.

## Key takeaways

- Evaluation design can matter more than model choice: the same model
  scores differently depending on whether patients leak across splits,
  and reporting both numbers is more credible than reporting the bigger one.
- Accuracy without a localisation check is incomplete evidence. Here the
  mask-agreement measurement — only possible because the dataset ships
  expert masks — shows a model that is often right for the wrong reasons.
- Per-class recall communicates clinical risk better than a single
  accuracy figure: meningioma recall (0.62) is the number that matters
  most in this report, and accuracy hides it.
- Transfer learning makes a medical-imaging baseline feasible on CPU with
  no GPU, at a deliberate accuracy trade-off versus fine-tuning.

Design notes: [`NOTES.md`](NOTES.md).

## Possible next steps

Patient-level 5-fold cross-validation using the original fold indices;
fine-tuning with mask-guided attention and re-measuring CAM/mask agreement;
calibration; and external validation on scans from a different hospital —
ideally a Nigerian cohort — before any claim beyond this dataset.
