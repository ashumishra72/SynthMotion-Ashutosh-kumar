# SynthMotion — Ashutosh Kumar: Pose Extraction, Pose-Conditioned Video Generation and Model C

**ECE 649 Generative AI · Instructor: Dr. Willie McClinton · December 2, 2026**
Individual part of the team project SynthMotion (team: Milan Diaz, **Ashutosh Kumar**, Ziyi Xu, Ziyang Geng)

This repository contains **only my individual part** of the project (presentation slides 8–16): the code, the saved
results, examples, and a complete guide to run everything, from setting up Python to getting every result.
**Every number on my slides can be recomputed with one command** (39 of 39 match, see [Part A](#part-a--check-every-result-no-gpu-about-5-minutes)).

![Original KTH clip, extracted skeleton and generated video](examples/running_original_pose_generated.gif)

*Left: real KTH clip. Middle: the skeleton I extract with MediaPipe. Right: the new video generated from that skeleton.*

---

## Contents

1. [What my part does](#1-what-my-part-does)
2. [Main results (as on my slides)](#2-main-results-as-on-my-slides)
3. [Folder structure](#3-folder-structure)
4. [What you need](#4-what-you-need)
5. [Setup: from zero to a working environment](#5-setup-from-zero-to-a-working-environment)
6. [Part A — Check every result (no GPU, about 5 minutes)](#part-a--check-every-result-no-gpu-about-5-minutes)
7. [Part B — Run the full pipeline from the KTH videos (GPU, about 2.5 hours)](#part-b--run-the-full-pipeline-from-the-kth-videos-gpu-about-25-hours)
8. [Part C — Train model C](#part-c--train-model-c)
9. [Where each slide's numbers come from](#9-where-each-slides-numbers-come-from)
10. [Method details](#10-method-details)
11. [Notes and limitations](#11-notes-and-limitations)
12. [Troubleshooting](#12-troubleshooting)
13. [References](#13-references)

---

## 1. What my part does

Action-recognition models trained on small datasets such as KTH often learn the **background** instead of the
**movement**. SynthMotion keeps the movement of a real video and changes everything else (person, clothes, place,
light), so the action label stays correct without any new labelling.

```
Real KTH clip ──► MediaPipe pose ──► OpenPose skeleton ──► SD 1.5 + ControlNet + AnimateLCM ──► new video
 160×120 grey      33 landmarks        18 joints, 512×384     6 LCM steps, CFG 1.5                 16 frames
                                                                     │
                       pose check (PCK 91.5%) ◄── re-detect pose ◄───┘──► quality check (Ziyi) ──► train model C
```

| Step | Command | What happens |
|---|---|---|
| 1 · Clips | `python extract_pose.py --make-clips` | Rebuilds the real clips from the KTH videos using the saved clip list (same clips and same train/val/test split as the reported run). |
| 2 · Pose extraction | `python extract_pose.py` | MediaPipe PoseLandmarker finds 33 body landmarks in every frame of the training clips (4× upscale, forward + backward tracking, gaps ≤ 3 frames filled). |
| 3 · Generation | `python generate_videos.py` | The landmarks become an 18-joint OpenPose skeleton (512×384). Stable Diffusion 1.5 (epiCRealism) + ControlNet OpenPose + AnimateLCM turn 16 skeleton frames, a prompt and a seed into a new 16-frame video. |
| 3b · Prompt control | `python generate_videos.py --same-pose-demo` | Same skeleton and seed, four prompts: only the appearance changes. |
| 3c · Pose fidelity | `python evaluate.py fidelity` | MediaPipe runs again on each new video; PCK compares its joints with the source, against a control. |
| 3d · Results | `python evaluate.py results` | Every table, figure and example video. |
| 5 · Model C | `python train_model_c.py train` | VideoMAE-Small trained on real clips + the 218 generated clips that passed the quality check, with the same recipe as models A and B. |
| ✓ · Slide check | `python evaluate.py slides` | Recomputes every number on my slides and marks each PASS / FAIL. |

---

## 2. Main results (as on my slides)

**Pose extraction (slide 10)**

| | Walking | Jogging | Running | All |
|---|---|---|---|---|
| Frames with a detected pose | 85.7% | 82.9% | 71.9% | **80.1%** |

200 clips have a pose in every frame and 23 in none. 397 clips have a pose in ≥ 75% of frames; 300 of them
(100 per class) were used as generation sources.

**Generation run (slide 12)**

| Clips | Distinct prompts | Mean time per clip | Total time | Peak GPU memory |
|---|---|---|---|---|
| 300 | 281 | 21.2 s | 1.77 h | 7.52 GB (8 GB laptop GPU) |

Pilot: plain AnimateDiff (20 DPM++ steps, CFG 7.5) took 63.0 s per clip; AnimateLCM (6 steps, CFG 1.5) took 25.6 s.

**Does the motion survive? (slides 14 and 15)** PCK = share of 12 body joints within half a torso length of the
source joint (strict: a quarter). The control scores each clip against other sources of the same class.

| Metric | Own source | Control |
|---|---|---|
| Position PCK@0.5 | **90.9%** | 11.8% |
| Aligned PCK@0.5 | **91.5%** | 74.8% |
| Aligned strict PCK@0.25 | **80.6%** | 45.2% |

Aligned gain +16.7 points (95% CI 15.2–18.4, bootstrap over people) · 97.7% of clips beat their control at the strict
limit · median hip error 0.086 torso lengths · 35 clips fail the pose check only in grey vs 7 only in colour.
One skeleton with four prompts (12 clips, seed 2026): aligned PCK **96.9%**.

**Model C (slide 16)** VideoMAE-Small, 400 AdamW updates, batch 8, lr 5e-5, real clips + 218 QC-accepted generated
clips (0.39 per real clip), 230 test clips.

| Seed | Test accuracy | Macro-F1 | Update chosen by validation |
|---|---|---|---|
| 0 | 93.04% | 91.96% | 250 |
| 1 | 95.22% | 94.78% | 400 |
| 2 | 78.26% | 70.66% | 150 |
| **Mean ± SD** | **88.84 ± 9.23%** | **85.80 ± 13.19%** | |

**Seed 2:** validation chose update 150, a choice decided by 2 of 150 validation clips; that checkpoint called 37 of
52 jogging clips "running". A diagnostic rerun reached 93.0% by update 400. Lesson: declare the checkpoint rule before
testing (test accuracy is used only to explain the run, never to pick a checkpoint).

<p>
<img src="examples/running_same_pose_4_prompts_pose_on_top.gif" width="100%" alt="One skeleton, four prompts, with the skeleton drawn on top">
</p>

*One skeleton, four prompts (beach, city street, snow, gym), with the input skeleton drawn on top of each generated
person: the body follows it in every scene and every frame.*

---

## 3. Folder structure

```
repository root
├── README.md                    this guide
├── requirements.txt             Python packages (exact versions used)
├── .gitignore                   keeps data, unpacked outputs and model weights out of Git
├── code/                        5 Python files + one settings file
│   ├── common.py                shared helpers: settings, folder paths, reading clips, writing videos
│   ├── extract_pose.py          steps 1-2: rebuild the clips, MediaPipe pose extraction, pose helpers
│   ├── generate_videos.py       steps 3 / 3b: pose-conditioned video generation, same-pose demo
│   ├── evaluate.py              steps 3c / 3d: pose fidelity, tables, figures, reproducibility, slide check
│   ├── train_model_c.py         step 5: train model C, summarise runs, seed 2 diagnosis
│   ├── config.yaml              every setting (data path, generation, prompts, training recipe)
│   ├── run_pipeline.ps1         runs every step in order (Windows)
│   └── run_pipeline.sh          runs every step in order (Linux / macOS)
├── examples/                    GIFs and videos: original → skeleton → generated; one skeleton, four prompts
└── results/
    ├── tables/                  result tables; summary.json holds every number; slide_check.csv
    ├── figures/                 report figures; presentation/ holds the diagrams used on the slides
    ├── training/                model C results, confusion matrices, seed analysis, seed 2 diagnosis
    ├── samples/                 one example of every output file per action, with a short guide
    └── full_results.zip         every pipeline output: clip list, poses, provenance, QC, pose checks, training runs
```

After unpacking `full_results.zip` (Setup, step 6) two more folders appear: `results/outputs/` and
`results/training/runs/` and `results/training/logs/`.

---

## 4. What you need

| | Part A: check the results | Part B: full pipeline | Part C: train model C |
|---|---|---|---|
| Python | 3.11 | 3.11 | 3.11 |
| GPU | not needed | NVIDIA, ≥ 8 GB memory | NVIDIA, ≥ 4 GB memory |
| Dataset | not needed | KTH walking, jogging, running (≈ 0.6 GB) | clips from Part B |
| Disk space | ≈ 0.5 GB | ≈ 15 GB (models download once) | ≈ 1 GB |
| Time | ≈ 5 minutes | ≈ 2.5 hours | ≈ 3 minutes per run |
| Internet | to install packages | to install packages and download the models | to download VideoMAE |

Tested on Windows with an NVIDIA RTX 5060 Laptop GPU (8 GB), PyTorch 2.11.0 + CUDA 12.8. Part A also runs on
Linux and macOS without a GPU.

---

## 5. Setup: from zero to a working environment

Do these steps once. Commands are shown for **Windows (PowerShell)** and **Linux / macOS (Terminal)** where they differ.

### Step 1 — Install Python 3.11

- **Windows:** download Python 3.11 from [python.org/downloads](https://www.python.org/downloads/). In the installer,
  **tick "Add python.exe to PATH"**, then click *Install Now*.
- **macOS:** download the macOS installer from [python.org/downloads](https://www.python.org/downloads/), or run
  `brew install python@3.11`.
- **Linux (Ubuntu):** `sudo apt install python3.11 python3.11-venv`

Check it (open a **new** terminal first):

```bash
python --version          # Windows       -> Python 3.11.x
python3.11 --version      # Linux / macOS -> Python 3.11.x
```

### Step 2 — Install Git (to download the repository)

Download from [git-scm.com](https://git-scm.com/downloads) and install with the default options. Check: `git --version`.
(Without Git: on the GitHub page click **Code → Download ZIP** and unzip it.)

### Step 3 — Download this repository

```bash
git clone <this repository's URL>
cd <repository folder>
```

All commands below are run from this **repository folder** unless the step says `cd code`.

### Step 4 — Create and activate a virtual environment

A virtual environment keeps this project's packages separate from the rest of your computer.

| | Create (once) | Activate (every new terminal) |
|---|---|---|
| Windows PowerShell | `python -m venv .venv` | `.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `python -m venv .venv` | `.venv\Scripts\activate.bat` |
| Linux / macOS | `python3.11 -m venv .venv` | `source .venv/bin/activate` |

When it is active, the prompt starts with `(.venv)`. Then update pip:

```bash
python -m pip install --upgrade pip
```

If PowerShell refuses to activate it, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.

### Step 5 — Install the packages

**For Part A only** (checking the results, no GPU):

```bash
pip install numpy pandas scipy matplotlib opencv-python "imageio[ffmpeg]" pyyaml tqdm
```

**For Parts B and C** (GPU), install PyTorch with CUDA first, then everything else:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Check that PyTorch sees the GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

It must print `True` and your GPU's name. (RTX 50-series GPUs need the `cu128` build shown above; older GPUs can
also use `cu121` or `cu124`.)

### Step 6 — Unpack the saved results

```bash
python -m zipfile -e results/full_results.zip results
```

This creates `results/outputs/` (clip list, poses, generation records, quality check, pose checks) and
`results/training/runs/` (every training run). Every part below needs this step.

---

## Part A — Check every result (no GPU, about 5 minutes)

After Setup steps 1–6 (Part A packages are enough):

```bash
cd code
python evaluate.py slides
```

**Expected output** (shortened):

```
[PASS] slide 10  frames with a detected pose, all training clips      80.1%
[PASS] slide 12  generated clips                                       300
[PASS] slide 14  aligned PCK@0.5 on the 12 same-pose clips             96.9%
[PASS] slide 15  aligned PCK@0.5: own source vs control                91.5% vs 74.8%
[PASS] slide 16  model C test accuracy, seeds 0 / 1 / 2                93.0 / 95.2 / 78.3
[PASS] slide 16  seed 2: jogging clips predicted as running            37/52
...
39 of 39 slide numbers match the saved results.  Saved ...results/tables/slide_check.csv
```

Then the model C results per seed and the seed 2 confusion matrix:

```bash
python train_model_c.py summary
```

```
 seed  test_clips  test_acc  macro_f1  recall_jogging  best_update  val_margin_clips  n_real  n_synthetic
    0         230    0.9304    0.9196          0.8269          250                 4     562          218
    1         230    0.9522    0.9478          0.9423          400                 2     562          218
    2         230    0.7826    0.7066          0.2885          150                 2     562          218

Mean ± sample SD over 3 seeds:  accuracy 88.84 ± 9.23 %   macro-F1 85.80 ± 13.19 %

Seed 2 confusion matrix (rows = true class, columns = predicted):
pred     walking  jogging  running
walking       86        8        2
jogging        0       15       37
running        0        3       79
-> 37 of 52 jogging clips predicted as running
```

Finally, recompute the pose-fidelity scores (slide 15) from the saved re-detected poses:

```bash
python evaluate.py fidelity
```

This prints a table per action and rewrites `results/outputs/synthetic/animatediff/pose_fidelity.csv` **with
identical values** (it reuses the saved MediaPipe re-detections, so it needs no GPU and no videos).

---

## Part B — Run the full pipeline from the KTH videos (GPU, about 2.5 hours)

After Setup steps 1–6 with the **GPU packages**.

### B1 — Download the KTH dataset

1. Open the [KTH Recognition of Human Actions page](https://www.csc.kth.se/cvap/actions/).
2. Download **walking.zip**, **jogging.zip** and **running.zip**.
3. Unzip them into a `data` folder inside the repository folder, one sub-folder per action:

```
repository folder
├── data/
│   ├── walking/   person01_walking_d1_uncomp.avi ... (100 videos)
│   ├── jogging/   person01_jogging_d1_uncomp.avi ... (100 videos)
│   └── running/   person01_running_d1_uncomp.avi ... (100 videos)
├── code/
└── results/
```

To keep the videos somewhere else, change `data: root:` in `code/config.yaml`. The `data` folder is in `.gitignore`.

### B2 — Run every step with one command

```bash
cd code
powershell -ExecutionPolicy Bypass -File run_pipeline.ps1     # Windows
bash run_pipeline.sh                                          # Linux / macOS
```

The script runs the steps below in order, prints the time of each, and stops at the first error. **Finished work is
reused**: if it stops (for example the laptop sleeps), run the same command again and it continues where it left off.

### B3 — Or run each step yourself

Run from the `code` folder, in this order:

| # | Command | Time (8 GB GPU) | What you should see |
|---|---|---|---|
| 1 | `python extract_pose.py --make-clips` | ≈ 2 min | `942 clips written` and `562 of 562 training clips are identical to the clips of the reported run` |
| 2 | `python extract_pose.py` | ≈ 5–15 min (CPU) | `397 / 562 training clips have a pose in >= 75% of frames` (instant if the saved poses match) |
| 3 | `python generate_videos.py` | ≈ 1.8 h | `300 clips planned, 0 already done, 300 recorded but missing (will be rebuilt)`, then a progress bar |
| 3b | `python generate_videos.py --same-pose-demo` | ≈ 5 min | 12 videos in `results/outputs/synthetic/same_pose_demo/videos/` |
| 3c | `python evaluate.py fidelity` | ≈ 1 min | a table per action, `Saved ...pose_fidelity.csv` |
| 3d | `python evaluate.py results` | ≈ 3 min | `Tables, figures and example videos written to ...` |
| 5 | `python train_model_c.py train --seed 0` (then `--seed 1`, `--seed 2`) | ≈ 3 min each | see Part C |
| 6 | `python train_model_c.py summary` | seconds | the model C table from Part A |
| ✓ | `python evaluate.py slides` | seconds | `39 of 39 slide numbers match the saved results.` |

What each step uses and writes:

| # | Reads | Writes |
|---|---|---|
| 1 | `data/*/*.avi`, `results/outputs/manifest/real_clips.csv` | `results/outputs/clips/real/*.npy` (942 clips, 18 × 120 × 160 grey) |
| 2 | training clips | `results/outputs/pose/*.npz`, `results/outputs/manifest/pose_index.csv` |
| 3 | poses, `config.yaml` | `results/outputs/synthetic/animatediff/` `clips/`, `videos/`, `pose_videos/`, `provenance.jsonl` |
| 3b | poses | `results/outputs/synthetic/same_pose_demo/` |
| 3c | generated clips, `qc.csv` | `pose_fidelity.csv` (+ the same-pose demo's) |
| 3d | everything above | `results/tables/`, `results/figures/`, `examples/` |
| 5 | real + generated clips, `qc.csv` | `results/training/runs/<run>_s<seed>/` |

Notes:

- **Models download automatically** from Hugging Face the first time (several GB: epiCRealism with its CLIP text
  encoder and VAE, ControlNet OpenPose, AnimateLCM, VideoMAE) and the MediaPipe pose model. Later runs reuse them.
- **Step 3 rebuilds the same 300 videos.** `provenance.jsonl` (from `full_results.zip`) stores the source clip, prompt
  and seed of every video, so step 3 regenerates exactly those videos. Our check found the regenerated clip
  bit-identical (`results/tables/reproducibility_check.json`). Small differences can appear on a different GPU or
  PyTorch version.
- **The quality check** (`qc.csv`) is Ziyi's step 4 of the team project. Its result for these 300 videos is in
  `full_results.zip`, so my steps 3c and 5 run without it.

### B4 — Make a brand-new set of videos (optional)

To generate a new set instead of rebuilding the saved one, give it a new name:

```bash
python generate_videos.py --budget 30 --tag new                        # 30 new videos in synthetic/animatediff_new
python generate_videos.py --budget 30 --conditioning-scale 0.5 --tag cs0.5   # weaker pose control, for comparison
```

### B5 — Reproducibility check (optional)

Run steps 1 and 2 in a second copy of the repository, generate the first 3 videos there with
`python generate_videos.py --budget 3 --tag check`, then compare the copy with the saved outputs:

```bash
python evaluate.py check-repro --fresh "path/to/second/copy/results/outputs"
```

Our check (`results/tables/reproducibility_check.json`): the 942-clip list and all 562 pose files were identical,
and the regenerated clip was bit-identical (mean grey difference 0.0).

---

## Part C — Train model C

Needs the real clips (Part B step 1) and the generated clips (Part B step 3).

The saved runs are already in `results/training/runs/`, and a finished run is skipped. To train again next to them,
use a new output folder with `--out`:

```bash
cd code
python train_model_c.py train --seed 0 --out ../results/training/runs_new
python train_model_c.py train --seed 1 --out ../results/training/runs_new
python train_model_c.py train --seed 2 --out ../results/training/runs_new
python train_model_c.py summary --runs ../results/training/runs_new
```

Each run prints its validation accuracy every 50 updates and ends with a line such as:

```
=== C_gen_s0: 562 real + 218 synthetic clips, 400 updates ===
  step   50  loss ...  val acc ...
  ...
  best val 0.853 @ step 250  ->  TEST acc 0.930
```

Re-trained accuracies can differ slightly from the saved ones (GPU non-determinism), which is why the results are
reported over three seeds.

Baselines with the identical recipe (for comparison on the same split):

```bash
python train_model_c.py train --run A_real --seed 0 --out ../results/training/runs_new
python train_model_c.py train --run B_conv --seed 0 --out ../results/training/runs_new
```

Seed 2 diagnosis (why seed 2 scored 78.3%), which keeps every checkpoint and scores each one:

```bash
python train_model_c.py train --seed 2 --diagnostic-dir ../results/training/diag
python train_model_c.py diagnose --dir ../results/training/diag/C_gen_s2
```

Our diagnosis is in `results/training/diagnostics/C_gen_s2_by_update.csv`.

---

## 9. Where each slide's numbers come from

| Slide | Content | Result file | Command |
|---|---|---|---|
| 9 | My pipeline | `results/figures/presentation/pipeline_end_to_end.png`, `results/tables/summary.json` | `evaluate.py results` |
| 10 | Pose extraction | `outputs/manifest/pose_index.csv`, `results/tables/pose_detection_by_class.csv` | `extract_pose.py` |
| 11 | Generator architecture | `results/figures/presentation/generator_architecture.png`, `code/config.yaml` | — |
| 12 | Generation run | `outputs/synthetic/animatediff/provenance.jsonl`, `results/training/results/results.json` (pilot) | `generate_videos.py` |
| 13 | Example videos | `examples/*_original_pose_generated.*`, `outputs/synthetic/animatediff/qc.csv` | `evaluate.py results` |
| 14 | One skeleton, four prompts | `outputs/synthetic/same_pose_demo/pose_fidelity.csv`, `examples/*_same_pose_4_prompts*` | `generate_videos.py --same-pose-demo` |
| 15 | Pose fidelity (PCK) | `outputs/synthetic/animatediff/pose_fidelity.csv`, `results/tables/action_preservation.csv` | `evaluate.py fidelity` |
| 16 | Model C and seed 2 | `results/training/model_c_summary.csv`, `results/training/confusion_C_gen_s2.csv`, `results/training/diagnostics/` | `train_model_c.py summary` |

Paths starting with `outputs/` are inside `results/` after unpacking `full_results.zip`.
`results/tables/slide_check.csv` lists every slide number with its recomputed value.

---

## 10. Method details

**Clips.** Every second frame of a KTH video (12.5 fps), 18 frames per clip (1.44 s), resized to 160×120 grey. The
generator and classifier use the middle 16 frames. People are split into train / validation / test (15 / 4 / 6
people), so no person appears in two sets; only **training** clips are used as generation sources.

**Pose extraction.** Frames are upscaled 4× to 640×480 (bicubic) before MediaPipe PoseLandmarker (VIDEO mode). The
tracker often locks on late, so it also runs on the reversed clip, and a frame missed going forward takes the backward
result. Gaps of up to 3 frames are filled by linear interpolation. Each OpenPose joint is the mean of its MediaPipe
landmarks (neck = midpoint of shoulders 11 and 12) and is drawn only if visibility > 0.3.

**Generator** (all 1.95 B parameters pretrained and frozen, fp16, VAE slicing):

| Part | Model | Role |
|---|---|---|
| Text encoder | CLIP ViT-L/14 text encoder (123 M) | prompt → 77 × 768 tokens |
| Pose control | ControlNet v1.1 OpenPose (361 M) | adds skeleton features to the U-Net at 13 points through zero convolutions |
| Denoiser | SD 1.5 epiCRealism U-Net (860 M) | spatial ResNet + self-attention per frame, cross-attention to the text |
| Motion | AnimateLCM motion adapter | 21 temporal attention modules across the 16 frames |
| Fast sampling | AnimateLCM LoRA (weight 0.8) | 6 LCM steps (t = 999 → 179), classifier-free guidance 1.5 |
| Decoder | VAE (84 M) | latent 64×48×4 → 512×384 RGB, saved as 160×120 grey for the classifier |

**Prompts.** `"full body photo of {actor} {verb} {background}, {lighting}, realistic, sharp focus"` with 8 actors ×
12 backgrounds × 6 lighting styles = 576 prompts per class, plus a fixed negative prompt. Sources, prompts and seeds
are drawn with `np.random.default_rng(1234)`.

**Pose fidelity.** MediaPipe runs again on each generated clip, on the 160×120 grey version the classifier sees.
PCK counts the 12 body joints within 0.5 (strict 0.25) torso lengths of the source joint, after resolving left/right
swaps per frame. "Position" compares raw positions; "aligned" first moves both hips to one point. The control scores
the same clip against five other sources of the same class, so a high score cannot come from all runners looking
alike. Confidence intervals bootstrap over people.

**Model C.** VideoMAE-Small (21.9 M parameters, Kinetics-400 initialisation), input 16 × 3 × 224 × 224. Recipe
identical for A, B and C: 400 AdamW updates, batch 8, learning rate 5e-5, cosine decay with 10% warm-up, weight decay
0.05, class-balanced sampling, bf16. C adds the 218 QC-accepted generated clips on top of B's RandAugment, random
crop, flip, temporal crop and MixUp. Validation runs every 50 updates; the best checkpoint is tested once.

---

## 11. Notes and limitations

- **Test set of model C.** Model C was trained and tested on the 942-clip split used by my pipeline (15 / 4 / 6
  people, 230 test clips). The team's baselines on slides 19–25 used a 1,200-clip split (432 test clips), so, as slide
  24 says, those numbers are descriptive and not a direct comparison. For reference, models A and B trained with the
  identical recipe on my split are in `results/training/results/main_results.csv` (A 92.0%, B 93.5%): on the same
  split, model C's mean (88.8%) is lower because of the seed 2 run.
- **Seed sensitivity.** Model C varies across seeds (SD 9.2 points); with only 150 validation clips, a 2-clip
  difference chose the weak seed 2 checkpoint.
- **Grey frames.** The pose check is harder on 160×120 grey frames than on colour frames (35 vs 7 one-sided
  failures, McNemar p < 0.001).
- **Not included:** the KTH videos (download in Part B), the full-size generated videos and the model weights. Every
  generated video can be rebuilt from `provenance.jsonl`.
- **Team parts:** the original clip selection and split (step 1, Milan) and the quality check `qc.csv` (step 4, Ziyi).
  Their outputs from our run are in `full_results.zip`; their scripts are in the
  [team repository](https://github.com/milandiaz/Generative-AI-class-project). Everything else here is my own work.

---

## 12. Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognised (Windows) | Reinstall Python and tick "Add python.exe to PATH", then open a new terminal. |
| PowerShell will not activate `.venv` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt. |
| `ModuleNotFoundError` | Activate the virtual environment (`(.venv)` in the prompt), then run the install commands again. |
| `results/outputs not found` / `real_clips.csv` not found | From the repository folder: `python -m zipfile -e results/full_results.zip results` |
| `KTH videos not found` | Put the videos in `data/walking`, `data/jogging`, `data/running` (Part B1), or set `data: root:` in `config.yaml`. |
| `torch.cuda.is_available()` is `False` | Reinstall PyTorch with the `--index-url .../cu128` command and update the NVIDIA driver. |
| `CUDA out of memory` | Close other programs using the GPU; generation needs about 7.5 GB. |
| `skip (already done)` when training | The saved run exists; add `--out ../results/training/runs_new`. |
| Step 2 seems to hang on Windows | Use fewer processes: `python extract_pose.py --workers 2`. |
| PowerShell blocks `run_pipeline.ps1` | Use `powershell -ExecutionPolicy Bypass -File run_pipeline.ps1`. |
| The first generation run is slow | The models (several GB) download once from Hugging Face and are reused afterwards. |
| MediaPipe model download fails | Check the internet connection; the model downloads once into `results/outputs/models/`. |
| `evaluate.py slides` shows FAIL | Unpack a fresh copy of `full_results.zip`; the check reads the saved files, which later runs can overwrite. |

---

## 13. References

- C. Schüldt, I. Laptev, B. Caputo. *Recognizing Human Actions: A Local SVM Approach.* ICPR 2004 (KTH dataset).
- R. Rombach et al. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022 (Stable Diffusion).
- L. Zhang, A. Rao, M. Agrawala. *Adding Conditional Control to Text-to-Image Diffusion Models.* ICCV 2023 (ControlNet).
- Y. Guo et al. *AnimateDiff: Animate Your Personalized Text-to-Image Diffusion Models without Specific Tuning.* ICLR 2024.
- F.-Y. Wang et al. *AnimateLCM: Computation-Efficient Personalized Style Video Generation without Personalized Video Data.* 2024.
- Z. Tong et al. *VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training.* NeurIPS 2022.
- C. Lugaresi et al. *MediaPipe: A Framework for Building Perception Pipelines.* 2019.

Models: [epiCRealism](https://huggingface.co/emilianJR/epiCRealism) ·
[ControlNet OpenPose](https://huggingface.co/lllyasviel/control_v11p_sd15_openpose) ·
[AnimateLCM](https://huggingface.co/wangfuyun/AnimateLCM) ·
[VideoMAE-Small](https://huggingface.co/MCG-NJU/videomae-small-finetuned-kinetics) ·
[MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
