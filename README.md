# Extended Details — Hierarchical and Bidirectional Cross-Attention-aided Liquid Neural Networks for Audio-Visual Deepfake Detection

This document is a **supplement to the published short (8-page) version** of our paper. During revision the paper was accepted as a short paper and condensed from 12 pages to 8, which required removing several tables, a qualitative figure, an extended related-work discussion, and a number of references. None of these change the method or the headline results — they provide the **full experimental record and context** behind the numbers reported in the paper.

Everything below was present in the full-length version and is reproduced here verbatim (all scores in %, mean ± std over five seeds `{0,1,2,3,4}` unless noted) so the repository preserves the complete evidence base.

**Paper:** Pani, Mohiuddin, Romanov, Kaplun, Sarkar — *Hierarchical and Bidirectional Cross-Attention-aided Liquid Neural Networks for Audio-Visual Deepfake Detection.*

**Contents of this supplement**

1. [Dataset details](#1-dataset-details)
2. [Full SOTA comparison (with unimodal & ensemble baselines)](#2-full-state-of-the-art-comparison)
3. [Computational footprint](#3-computational-footprint)
4. [Demographic subgroup cross-category evaluation](#4-demographic-subgroup-cross-category-evaluation)
5. [Subgroup fairness analysis](#5-subgroup-fairness-analysis)
6. [Qualitative visualizations](#6-qualitative-visualizations)
7. [Extended related work](#7-extended-related-work)
8. [Additional references](#8-additional-references)

> **Note on scope.** The published paper already contains the component-wise ablation, the temporal-encoder and hierarchy-depth studies, the cross-dataset transfer matrix, the robustness/A-V-offset test, the loss formulation, and the implementation details. Those are **not** repeated here. This file holds only material that the page limit forced out.

---

## 1. Dataset details

The short paper describes the three benchmarks in a single prose paragraph. The full version gave their scale, resolution, and domain in a table.

| Dataset | Size / Resolution | Description and Domain |
|---|---|---|
| **FakeAVCeleb** (Khalid et al., 2021) | ~20,000 videos (500 real, ~19,500 fake); 490 identities; HD resolution from YouTube sources | Large-scale multimodal deepfake dataset of real and lip-synced synthetic celebrity videos, generated with multiple SOTA techniques, designed for audio, visual, and audio-visual detection benchmarking, spanning diverse ethnic backgrounds (Caucasian American/European, African, and East/South Asian) to reduce racial bias. |
| **LAV-DF** (Cai et al., 2022) | 136,304 videos (36,431 real, 99,873 fake); 153 identities; varied spatial/temporal resolutions | Multimodal deepfake dataset containing videos with **localized** audio and visual manipulations that simulate subtle, realistic artifacts, enabling audio-visual deepfake detection and benchmarking of advanced multimodal models. |
| **PolyGlotFake** (Hou et al., 2024) | 15,238 videos (766 real, 14,472 fake); 7 languages; heterogeneous resolutions across sources | Multilingual, multimodal deepfake dataset featuring audio-visual manipulations across seven languages, created with text-to-speech, voice cloning, and lip-sync techniques for multilingual and cross-lingual audio-visual deepfake detection and benchmarking. |

**Why it matters.** The three sets stress complementary axes: FakeAVCeleb stresses demographic breadth, LAV-DF stresses *localized* (segment-level) manipulations, and PolyGlotFake stresses *multilingual* voice cloning. This is why PolyGlotFake is used as the hardest benchmark for the ablation, robustness, and cross-dataset studies, while the direct SOTA comparison is restricted to FakeAVCeleb and LAV-DF (the only two for which official retraining splits are publicly available for the baselines).

---

## 2. Full state-of-the-art comparison

The short paper reports only the four AV multimodal baselines retrained under our protocol. The full table additionally includes **unimodal** and **ensemble** baselines as contextual reference, together with the modality/category breakdown.

| Model | Modality | Category | FakeAVCeleb Acc | FakeAVCeleb AUC | LAV-DF Acc | LAV-DF AUC | AVG Acc | AVG AUC |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| LipForensics (Haliassos et al., 2021) | V | Unimodal | 91.96 | 96.79 | 73.18 | 79.74 | 82.57 | 88.27 |
| RawGAT (Tak et al., 2021) | A | Unimodal | 55.09 | 77.97 | 73.96 | 82.52 | 64.53 | 80.25 |
| RealForensics (Haliassos et al., 2022) | V | Unimodal | 97.33 | 98.78 | 74.83 | 71.77 | 86.08 | 85.28 |
| SSLAS (Tak et al., 2022) | A | Unimodal | 51.31 | 76.24 | 72.30 | 94.31 | 63.78 | 85.28 |
| LipForensics + RawGAT | AV | Ensemble | 56.21 | 98.49 | 70.95 | 99.85 | 63.58 | 99.17 |
| RealForensics + RawGAT | AV | Ensemble | 57.77 | 99.91 | 64.03 | 99.88 | 60.90 | 99.90 |
| EnsembleAVDF&dagger; (Hashmi et al., 2022) | AV | Ensemble | 98.29 | 98.72 | 74.17 | 99.90 | 86.23 | 99.31 |
| MRDF&dagger; (Zou et al., 2024) | AV | Multimodal | 94.77 | 90.36 | 98.47 | 99.80 | 96.62 | 95.08 |
| AVTS&dagger; (Sung et al., 2023) | AV | Multimodal | 97.30 | 96.89 | 69.13 | 77.61 | 83.22 | 87.25 |
| AVD-DDL&dagger; (Chugh et al., 2020) | AV | Multimodal | 97.81 | 99.66 | 99.28 | 99.92 | 98.55 | 99.79 |
| **Ours** | AV | Multimodal | **99.67 ± 0.12** | **99.88** | **99.33 ± 0.13** | **99.74** | **99.50** | **99.81** |

**&dagger;** Rows marked with a dagger are **retrained under our identical identity-disjoint protocol** and are therefore directly comparable. The remaining (unimodal and first two ensemble) rows are reproduced from the original papers under differing protocols and are reported **only as contextual reference**.

**Why it matters.** The contextual rows make the central argument visible: strong *unimodal* detectors (RealForensics, 97.33% on FakeAVCeleb) collapse under cross-benchmark shift (74.83% on LAV-DF), and naive AV *ensembles* of a visual and an audio expert can post high AUC while failing on accuracy (e.g., 56–58% Acc on FakeAVCeleb), indicating poor operating-point calibration. Our model is the only system that stays above 99% accuracy on **both** benchmarks, which is the behavior the short paper claims but cannot fully show once these rows are removed.

---

## 3. Computational footprint

Measured on a single NVIDIA RTX 3090 for a 4-second clip (`T = S = 20`). The short paper quotes our own numbers in prose; the full table also lists the baselines.

| Model | Params (M) | GFLOPs | Latency (ms) | Mem. (GB) |
|---|:--:|:--:|:--:|:--:|
| EnsembleAVDF (Hashmi et al., 2022) | 46.2 | 38.7 | 95 | 4.8 |
| MRDF (Zou et al., 2024) | 24.5 | 21.3 | 63 | 3.2 |
| AVD-DDL (Chugh et al., 2020) | 18.9 | 16.8 | 54 | 2.7 |
| **Ours** | **8.6** | **12.4** | **41** | **2.1** |

**Why it matters.** The model is the lightest compared system on **every** axis — roughly 5× fewer parameters than EnsembleAVDF and ~2× fewer than AVD-DDL, at the lowest GFLOPs, latency, and memory. The sub-50 ms latency is what supports the near-real-time screening claim, and it is a direct consequence of the compact liquid cells, the 20-token fusion, and the shrinking projection levels (`{256, 128, 64}`).

---

## 4. Demographic subgroup cross-category evaluation

This was the largest single table removed. It reports a gender-based train/test cross-category study on FakeAVCeleb using the dataset-provided (coarse, potentially noisy) subgroup labels. Scores are seed-averaged; **per-cell standard deviation does not exceed 0.45%**.

Each block fixes a **gender** training/testing configuration. Within a block, the **row** is the ethnicity the model was trained on and the **column** is the ethnicity it was tested on; each cell is reported as `Acc / F1`. Diagonal cells are gender- and ethnicity-matched.

### Men → Men

| Train \ Test | African | East Asian | South Asian | American | European |
|---|:--:|:--:|:--:|:--:|:--:|
| African | **95.43 / 94.27** | 93.36 / 92.18 | 93.26 / 92.15 | 92.25 / 91.17 | 92.39 / 91.25 |
| East Asian | 93.34 / 92.13 | **95.57 / 94.43** | 93.74 / 92.89 | 92.16 / 91.24 | 92.22 / 91.27 |
| South Asian | 93.45 / 92.61 | 93.69 / 92.82 | **95.53 / 94.40** | 92.37 / 91.44 | 92.49 / 91.57 |
| American | 92.88 / 91.97 | 93.29 / 92.25 | 93.39 / 92.30 | **95.67 / 94.78** | 94.69 / 93.56 |
| European | 92.79 / 91.91 | 93.15 / 92.37 | 93.24 / 92.45 | 94.83 / 93.77 | **95.62 / 94.71** |

### Men → Women

| Train \ Test | African | East Asian | South Asian | American | European |
|---|:--:|:--:|:--:|:--:|:--:|
| African | **92.48 / 91.39** | 90.66 / 89.68 | 90.60 / 89.53 | 89.43 / 88.32 | 89.37 / 88.45 |
| East Asian | 90.33 / 89.49 | **92.54 / 91.31** | 90.46 / 89.11 | 89.29 / 88.16 | 89.41 / 88.06 |
| South Asian | 90.35 / 89.46 | 90.73 / 89.56 | **92.42 / 91.39** | 89.55 / 88.45 | 89.48 / 88.40 |
| American | 89.19 / 88.22 | 89.22 / 88.27 | 89.20 / 88.24 | **92.67 / 91.59** | 90.55 / 89.71 |
| European | 89.13 / 88.09 | 89.17 / 88.11 | 89.36 / 88.26 | 90.61 / 89.64 | **92.59 / 91.66** |

### Women → Men

| Train \ Test | African | East Asian | South Asian | American | European |
|---|:--:|:--:|:--:|:--:|:--:|
| African | **92.68 / 91.34** | 90.59 / 89.77 | 90.72 / 89.58 | 89.37 / 88.49 | 89.49 / 88.55 |
| East Asian | 90.68 / 89.49 | **92.45 / 91.37** | 90.79 / 89.57 | 89.74 / 88.93 | 89.37 / 88.28 |
| South Asian | 90.28 / 89.36 | 90.47 / 89.55 | **92.39 / 91.47** | 89.65 / 88.59 | 89.76 / 88.69 |
| American | 89.81 / 88.79 | 89.75 / 88.57 | 89.79 / 88.66 | **92.67 / 91.73** | 90.73 / 89.59 |
| European | 89.54 / 88.38 | 89.64 / 88.48 | 89.75 / 88.62 | 90.58 / 89.43 | **92.39 / 91.29** |

### Women → Women

| Train \ Test | African | East Asian | South Asian | American | European |
|---|:--:|:--:|:--:|:--:|:--:|
| African | **95.56 / 94.36** | 93.47 / 92.48 | 93.69 / 92.77 | 92.26 / 91.83 | 92.33 / 91.46 |
| East Asian | 93.44 / 92.35 | **95.67 / 94.54** | 93.39 / 92.27 | 92.48 / 91.38 | 92.19 / 91.22 |
| South Asian | 93.77 / 92.58 | 93.48 / 92.53 | **95.25 / 94.36** | 92.61 / 91.59 | 92.18 / 91.27 |
| American | 92.74 / 91.65 | 93.45 / 92.39 | 93.51 / 92.47 | **95.78 / 94.88** | 94.64 / 93.68 |
| European | 92.38 / 91.65 | 93.26 / 92.34 | 93.57 / 92.44 | 94.72 / 93.66 | **95.86 / 94.77** |

**Why it matters.** Three patterns support the paper's generalization claim:

- **Diagonal dominance is mild, not extreme.** The strongest results lie on each block's diagonal, but off-diagonal degradation is small — indicating the model relies on *transferable* forgery artifacts rather than memorizing subgroup-specific appearance.
- **Gender shift > ethnicity shift.** Gender-crossed blocks (Men→Women, Women→Men) trail gender-matched blocks (Men→Men, Women→Women) by about 3%, a larger gap than any ethnicity cross. Even so, the weakest cell still exceeds **88% F1**.
- **Symmetry.** Men→Men and Women→Women are close (≈95.5% on the diagonal), and the two crossed blocks mirror each other, consistent with the fairness audit below attributing the gender gap to train/test distribution shift rather than intrinsic bias.

---

## 5. Subgroup fairness analysis

Intra-dataset fairness audit on FakeAVCeleb. FPR and FNR are reported per demographic subgroup; the maximum pairwise accuracy gap across subgroups is **6.5%**.

| Subgroup | Acc | FPR | FNR | F1 |
|---|:--:|:--:|:--:|:--:|
| African | 95.49 ± 0.21 | 3.9 | 5.1 | 94.31 |
| East Asian | 95.61 ± 0.20 | 3.7 | 5.0 | 94.48 |
| South Asian | 95.39 ± 0.23 | 4.1 | 5.2 | 94.38 |
| American | 95.72 ± 0.19 | 3.6 | 4.8 | 94.83 |
| European | 95.74 ± 0.19 | 3.5 | 4.9 | 94.74 |
| Male | 95.66 ± 0.20 | 3.7 | 4.9 | 94.61 |
| Female | 95.58 ± 0.21 | 3.8 | 5.0 | 94.52 |
| **Overall** | **99.67 ± 0.12** | **0.3** | **0.4** | **97.81** |

**Why it matters.** Per-subgroup accuracies cluster within 1% (African 95.49% to European 95.74%), error rates are balanced (FPR 3.5–4.1%, FNR 4.8–5.2%), and the male/female aggregates differ by under 0.1% (95.66% vs 95.58%) — confirming the earlier gender gap stems from train/test shift rather than intrinsic bias. The slightly higher FNR than FPR reflects a safer tendency to miss rather than to falsely flag.

**Reading the numbers correctly.** Because the labels are coarse, these figures are a *behavioral audit*, not a certified fairness guarantee. The per-subgroup accuracies (~95%) are also **not expected to aggregate to the overall 99.67%**: each subgroup evaluation uses a different test set with its own size, class distribution, demographic composition, and sample difficulty, and smaller subgroup samples amplify the proportional impact of individual misclassifications.

---

## 6. Qualitative visualizations

The full version included a qualitative figure (facial and audio channels for real vs fake PolyGlotFake samples) and a short section describing it. The figure is shown below; its content and the observations drawn from it are summarized below.

Each visual result showed, for a representative clip: (i) facial region extraction from selected video frames, (ii) explicit isolation of the **eye** and **lip** regions, and (iii) the corresponding audio **Mel-spectrogram** — i.e., the intermediate stages the model actually consumes.

- **Fake example:** the lip contour is inconsistent with the spoken sound, the eye region shows irregular blinking, and the spectrogram exhibits smeared formant transitions typical of synthesis.
<img width="610" height="396" alt="Facial Extraction Fake" src="https://github.com/user-attachments/assets/430803ed-6c1c-4253-bde5-3ab8363beee5" />
  
- **Real example:** coherent articulation and aligned audio-visual onsets.
<img width="590" height="390" alt="Facial Extraction Real" src="https://github.com/user-attachments/assets/57807123-2d0a-429b-8f36-f2c7cc551dca" />

**Why it matters.** The visualization is the interpretability evidence for the architecture: it shows the eye/lip region encoders and the audio branch are attending to the physiologically meaningful cues (blink dynamics, lip-sound alignment, formant continuity) that the cross-modal consistency and synchronization scores are designed to quantify.

> If you want to regenerate this figure, the relevant intermediate tensors are the eye/lip crops produced by the region encoders and the log-Mel spectrogram from the audio preprocessing stage; overlay them per frame for a matched real/fake pair.

---

## 7. Extended related work

The full version discussed a broader set of prior work (woven into the introduction) that the short paper had to compress. The additional threads were:

**Unimodal / image-forgery lineage.** Vision-transformer and attention-driven image-forgery detectors — Ganguly et al. (VixNet, ViT + Xception), Raza et al. (2022), Naskar et al. (deep feature stacking + meta-learning), Mohiuddin et al. (hierarchical feature selection), Roy et al. (DeepSpace, attention-driven Xception with a task-specific subspace), and Karmakar et al. (D4-Net, dual-branch deep learner) — were cited to motivate why image-era detectors fail to transfer to modern video deepfakes.

**Visual-only temporal detectors.** Yin et al. (dynamic difference learning with spatio-temporal correlation) and Ganiyusufoglu et al. (3D-CNN spatio-temporal features) were discussed as adding temporal cues but overlooking audio evidence; Zhao et al. (ISTVT) decomposes self-attention into spatial/temporal components with a self-subtraction mechanism.

**Affective / dissonance cues.** Mittal et al. (*Emotions Don't Lie*, perceptual/affective cues) and Chugh et al. (audio-visual dissonance) were cited as early multimodal signals of forgery.

**Audio-visual joint learning.** Yang et al. (Avoid-DF, audio-visual joint learning), Katamneni & Rattani (Mis-AvoiDD, modality-invariant + modality-specific representations), Raza & Malik (MultimodalTrace), and Feng et al. (self-supervised audio-visual anomaly detection) were positioned as prior fusion strategies that operate largely on globally pooled representations and rarely report behavior across demographic subgroups — the gap this work targets.

**Generation side & robustness context.** Zhao et al. (Ta2V, text-audio guided video generation) illustrates audio-driven forgery, and Liu et al. (trace-removal attack) motivates robustness to anti-forensic manipulation.

**Tooling.** The pipeline relies on OpenCV (Bradski), the Haar cascade classifier (Soo), MoviePy (Zulko), and STFT (Durak & Arikan) — cited in the full version but trimmed from the short one.

---

## 8. Additional references

References cited in the full version but removed from the short paper's bibliography. (The short paper's own reference list already covers Cai, Cheng, Chugh, Feng, Hasani, Hashmi, Hou, Ilyas, Javed, Katamneni & Rattani 2024, Kazemi, Khalid, Lin, Raza & Malik, Sung, Wang, Yin, Zhao 2023, and Zou.)

- Bradski, G. (2000). *The OpenCV library.* Dr. Dobb's Journal: Software Tools for the Professional Programmer, 25(11):120–123.
- Durak, L. and Arikan, O. (2003). *Short-time Fourier transform: two fundamental properties and an optimal implementation.* IEEE Transactions on Signal Processing, 51(5):1231–1242.
- Ganguly, S., Ganguly, A., Mohiuddin, S., Malakar, S., and Sarkar, R. (2022). *VixNet: Vision transformer with Xception network for deepfakes based video and image forgery detection.* Expert Systems with Applications, 210:118423.
- Ganiyusufoglu, I., Ngô, L. M., Savov, N., Karaoglu, S., and Gevers, T. (2020). *Spatio-temporal features for generalized detection of deepfake videos.* arXiv preprint arXiv:2010.11844.
- Haliassos, A., Vougioukas, K., Petridis, S., and Pantic, M. (2021). *Lips don't lie: A generalisable and robust approach to face forgery detection.* CVPR, pages 5039–5049.
- Haliassos, A., Mira, R., Petridis, S., and Pantic, M. (2022). *Leveraging real talking faces via self-supervision for robust forgery detection.* CVPR, pages 14950–14962.
- Karmakar, O., Mohiuddin, S., Ali, A., Kaplun, D., Romanov, S., and Sarkar, R. (2025). *D4-Net: Detecting deepfakes using a dual-branch deep learner.* Proceedings of the 3rd International Workshop on Multimodal and Responsible Affective Computing, pages 160–168.
- Katamneni, V. S. and Rattani, A. (2023). *Mis-AvoiDD: Modality invariant and specific representation for audio-visual deepfake detection.* ICMLA, pages 1371–1378. IEEE.
- Liu, C., Chen, H., Zhu, T., Zhang, J., and Zhou, W. (2023). *Making deepfakes more spurious: evading deep face forgery detection via trace removal attack.* IEEE Transactions on Dependable and Secure Computing, 20(6):5182–5196.
- Mittal, T., Bhattacharya, U., Chandra, R., Bera, A., and Manocha, D. (2020). *Emotions don't lie: An audio-visual deepfake detection method using affective cues.* ACM Multimedia, pages 2823–2832.
- Mohiuddin, S., Sheikh, K. H., Malakar, S., Velásquez, J. D., and Sarkar, R. (2023). *A hierarchical feature selection strategy for deepfake video detection.* Neural Computing and Applications, 35(13):9363–9380.
- Naskar, G., Mohiuddin, S., Malakar, S., Cuevas, E., and Sarkar, R. (2024). *Deepfake detection using deep feature stacking and meta-learning.* Heliyon, 10(4).
- Raza, A., Munir, K., and Almutairi, M. (2022). *A novel deep learning approach for deepfake image detection.* Applied Sciences, 12(19):9820.
- Roy, A., Mohiuddin, S., Minenko, M., Kaplun, D., and Sarkar, R. (2025). *DeepSpace: Navigating the frontier of deepfake identification using attention-driven Xception and a task-specific subspace.* Proceedings Copyright, 163:172.
- Soo, S. (2014). *Object detection using Haar-cascade classifier.* Institute of Computer Science, University of Tartu, 2(3):1–12.
- Tak, H., Jung, J.-w., Patino, J., Kamble, M., Todisco, M., and Evans, N. (2021). *End-to-end spectro-temporal graph attention networks for speaker verification anti-spoofing and speech deepfake detection.* arXiv preprint arXiv:2107.12710. (RawGAT)
- Tak, H., Todisco, M., Wang, X., Jung, J.-w., Yamagishi, J., and Evans, N. (2022). *Automatic speaker verification spoofing and deepfake detection using wav2vec 2.0 and data augmentation.* arXiv preprint arXiv:2202.12233. (SSLAS)
- Veerasamy, N. and Pieterse, H. (2022). *Rising above misinformation and deepfakes.* International Conference on Cyber Warfare and Security, vol. 17, pages 340–348.
- Yang, C.-Z., Ma, J., Wang, S., and Liew, A. W.-C. (2020). *Preventing deepfake attacks on speaker authentication by dynamic lip movement analysis.* IEEE Transactions on Information Forensics and Security, 16:1841–1854.
- Yang, W., Zhou, X., Chen, Z., Guo, B., Ba, Z., Xia, Z., Cao, X., and Ren, K. (2023). *Avoid-DF: Audio-visual joint learning for detecting deepfake.* IEEE Transactions on Information Forensics and Security, 18:2015–2029.
- Zhao, M., Wang, W., Chen, T., Zhang, R., and Li, R. (2024). *Ta2V: Text-audio guided video generation.* IEEE Transactions on Multimedia, 26:7250–7264.
- Zulko (2024). *MoviePy: Video editing with Python.*

---

*This supplement reproduces content from the full-length version of the paper for archival and reproducibility purposes. For the method, core ablations, and headline results, see the published paper.*
