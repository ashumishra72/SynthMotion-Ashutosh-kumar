# SynthMotion: Pose-Conditioned Video Generation (Ashutosh Kumar)

ECE 649 Generative AI, Fall 2026 — Dr. Willie McClinton

This repository is my individual part of our team project, SynthMotion (my slides: 8–16). I worked on pose
extraction, generating new training videos from those poses, checking that the motion is kept, and training model C.

![Original clip, skeleton and generated video](examples/running_original_pose_generated.gif)

## The idea

Action-recognition models trained on a small dataset like KTH tend to learn the background instead of the movement.
So I take a real KTH clip, extract the person's pose in every frame with MediaPipe, and turn it into an OpenPose
skeleton. Stable Diffusion 1.5 with ControlNet (OpenPose) and AnimateLCM then generates a new video that follows the
same skeleton, with a different person, place and lighting. Since the motion doesn't change, the label stays the same.
I then run MediaPipe again on each new video to check the motion really survived, and train VideoMAE (model C) on
the real clips plus the generated ones.

```
Real KTH clip ─► MediaPipe pose ─► OpenPose skeleton ─► SD 1.5 + ControlNet + AnimateLCM ─► new video
160×120 grey     33 landmarks      18 joints, 512×384    6 steps, guidance 1.5                16 frames
                                                                  │
                        pose check (PCK) ◄── re-detect pose ◄─────┴─► quality check ─► train model C
```

## Results

| What I measured | Result | Slide |
|---|---|---|
| Frames where a pose was found (walking / jogging / running) | 80.1% (85.7 / 82.9 / 71.9) | 10 |
| Videos generated · average time per video · peak GPU memory | 300 · 21.2 s · 7.52 GB | 12 |
| Same skeleton with 4 different prompts (aligned PCK) | 96.9% | 14 |
| Motion kept: aligned PCK, own source vs control | **91.5% vs 74.8%** | 15 |
| Clips that beat their control at the strict limit | 97.7% | 15 |
| Model C test accuracy, seeds 0 / 1 / 2 | 93.04 / 95.22 / 78.26% (mean 88.84 ± 9.23) | 16 |

**One skeleton, four scenes.** The prompt changes the person, clothes, place and light, while the body follows the
same skeleton:

![Same skeleton, four prompts](results/figures/fig3_same_pose_different_prompts.png)

**Does the motion survive?** I re-detect the pose in every generated video and count how many joints land close to
the source joint (PCK). As a control, I score the same video against a different source clip of the same action, so a
high score can't just come from "all runners look alike":

![Pose fidelity](results/figures/presentation/pose_fidelity_pck.png)

**Model C.** Most mistakes are between jogging and running, which mainly differ in speed. Each row shows where the
clips of one true action went, with the 3 seeds pooled; A_real and B_conv are the same recipe without generated
videos, trained on my split for reference:

![Confusion matrices](results/training/figures/confusion_matrices.png)

Seed 2 was the weak run: validation picked an early checkpoint (update 150, decided by just 2 of 150 validation clips)
that called 37 of 52 jogging clips "running". Training longer reached 93.0%. My takeaway was to fix the checkpoint
rule before looking at test results.

## What's in here

```
code/
  extract_pose.py      rebuilds the real clips and runs MediaPipe pose extraction
  generate_videos.py   generates the new videos (SD 1.5 + ControlNet + AnimateLCM)
  evaluate.py          pose check (PCK), tables, figures, and the slide check
  train_model_c.py     trains model C and summarises the runs
  common.py            shared helpers
  config.yaml          all settings in one place (prompts, generation, training)
  run_pipeline.ps1/.sh runs everything in order
examples/              GIFs and videos of the results
results/               tables, figures, training results, samples, and full_results.zip (all saved outputs)
```

## Setup

I used Python 3.11. Open a terminal in the repository folder:

```bash
python -m venv .venv
.venv\Scripts\activate          # on Linux/macOS: source .venv/bin/activate
pip install numpy pandas scipy matplotlib opencv-python "imageio[ffmpeg]" pyyaml tqdm
python -m zipfile -e results/full_results.zip results
```

The last line unpacks my saved outputs (poses, generation records, quality check, training runs).

## Checking my results (no GPU needed, ~5 minutes)

```bash
cd code
python evaluate.py slides
```

This recomputes every number on my slides from the saved files. You should see:

```
[PASS] slide 10  frames with a detected pose, all training clips    80.1%
[PASS] slide 12  generated clips                                     300
[PASS] slide 14  aligned PCK@0.5 on the 12 same-pose clips           96.9%
[PASS] slide 15  aligned PCK@0.5: own source vs control              91.5% vs 74.8%
[PASS] slide 15  clips that beat their control at the strict limit   97.7%
[PASS] slide 16  model C test accuracy, seeds 0 / 1 / 2              93.0 / 95.2 / 78.3
[PASS] slide 16  seed 2: jogging clips predicted as running          37/52
...
39 of 39 slide numbers match the saved results.
```

Then model C for each seed:

```bash
python train_model_c.py summary
```

```
 seed  test_clips  test_acc  macro_f1  recall_jogging  best_update
    0         230    0.9304    0.9196          0.8269          250
    1         230    0.9522    0.9478          0.9423          400
    2         230    0.7826    0.7066          0.2885          150

Mean ± sample SD over 3 seeds:  accuracy 88.84 ± 9.23 %   macro-F1 85.80 ± 13.19 %
```

And `python evaluate.py fidelity` recomputes the PCK scores from the saved re-detected poses, giving the same values.

## Looking at the outputs yourself

After unpacking, everything is plain `.npz`, `.npy`, `.csv` and `.jsonl` files. For example, from the `code` folder:

```python
import json
import numpy as np
import pandas as pd

# The pose MediaPipe found in a real clip: frames x 33 landmarks x (x, y, z, visibility)
pose = np.load("../results/outputs/pose/person04_running_d4_w2.npz")
print(pose["landmarks"].shape)

# How well each generated video kept its motion
fid = pd.read_csv("../results/outputs/synthetic/animatediff/pose_fidelity.csv")
print(fid.groupby("action")[["pck_aligned", "control_pck_aligned"]].mean())

# The record of one generated video: source clip, prompt and seed
record = json.loads(open("../results/outputs/synthetic/animatediff/provenance.jsonl").readline())
print(record["source_clip_id"], "|", record["prompt"], "| seed", record["seed"])
```

## Running the whole pipeline (NVIDIA GPU, 8 GB, ~2.5 hours)

I ran this on an RTX 5060 laptop GPU (8 GB). Install PyTorch with CUDA and the rest of the packages:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Download `walking.zip`, `jogging.zip` and `running.zip` from the [KTH dataset page](https://www.csc.kth.se/cvap/actions/)
and unzip them into `data/walking`, `data/jogging` and `data/running`. Then run everything:

```bash
cd code
powershell -ExecutionPolicy Bypass -File run_pipeline.ps1     # on Linux/macOS: bash run_pipeline.sh
```

Or one step at a time:

```bash
python extract_pose.py --make-clips          # 1. cut the real clips (same clips and split as my run)
python extract_pose.py                       # 2. MediaPipe pose extraction
python generate_videos.py                    # 3. generate the 300 videos (~1.8 h)
python generate_videos.py --same-pose-demo   # 3b. one skeleton, four prompts
python evaluate.py fidelity                  # 3c. check the motion (PCK)
python evaluate.py results                   # 3d. tables, figures and example videos
```

The models download automatically the first time. If something stops halfway, just run the same command again —
finished work is skipped. Every video is saved with its source clip, prompt and seed in `provenance.jsonl`, so the
same videos come out again (my check regenerated a clip bit-identically).

To try your own settings, change the actors, backgrounds or lighting in `code/config.yaml`, or make a new small set:

```bash
python generate_videos.py --budget 30 --tag new                         # 30 new videos
python generate_videos.py --budget 30 --conditioning-scale 0.5 --tag cs0.5    # weaker pose control
```

## Training model C (GPU)

```bash
python train_model_c.py train --seed 0 --out ../results/training/runs_new    # then --seed 1 and --seed 2
python train_model_c.py summary --runs ../results/training/runs_new
```

Model C uses the same recipe as models A and B (VideoMAE-Small, 400 AdamW updates, batch 8, lr 5e-5). The only
difference is the data: 562 real clips plus the 218 generated clips that passed the quality check. Each run takes
about 3 minutes. Retrained numbers can differ a little from mine because GPU training isn't fully deterministic.

## Applications

The same idea — keep the motion, change the appearance — is useful beyond this class project:

- **Data augmentation for small video datasets.** New labelled training videos without recording or labelling
  anything by hand, for gesture, sports or exercise recognition.
- **Reducing background bias.** Showing a model the same action in many scenes pushes it to learn the movement,
  not the setting it was recorded in.
- **Privacy.** A recorded person can be replaced by a generated one with the same motion, so a dataset can be shared
  without showing real people.
- **Fitness and rehabilitation.** One reference movement can be shown with many body types, clothes and places.
- **Testing robustness.** Generated scenes (night, snow, indoor) can test how a trained model behaves in conditions
  that are missing from the real data.
- **Motion check as a tool.** The PCK check works for any pose-conditioned generator, to measure whether it really
  follows the input motion.

## Limitations and next steps

- Model C was tested on 230 clips, while the team's baselines used 432, so the comparison on slide 24 is descriptive
  rather than direct. The next step is to test all models on the same clips.
- Model C changes a lot between seeds; more seeds and a fixed checkpoint rule would make it more reliable.
- The pose check is harder on the small grey frames than on the colour frames (35 vs 7 one-sided failures), and dark
  scenes and dark clothing make it harder too.

## Notes

- The quality check (`qc.csv`) was done by Ziyi and the original clip split by Milan. Their outputs are included in
  `full_results.zip` so my code runs on its own. Everything else here is my own work.
- The KTH videos and the model weights are not included; they are downloaded as described above.

## If something goes wrong

| Problem | What to do |
|---|---|
| `results/outputs not found` | Run `python -m zipfile -e results/full_results.zip results` from the repository folder |
| `ModuleNotFoundError` | Activate `.venv` and run the `pip install` commands again |
| `torch.cuda.is_available()` prints `False` | Reinstall PyTorch with the `cu128` command and update the NVIDIA driver |
| `CUDA out of memory` | Close other programs using the GPU; generation needs about 7.5 GB |
| Training says `skip (already done)` | Add `--out ../results/training/runs_new` |

## References

KTH dataset (Schüldt et al., ICPR 2004) · Stable Diffusion (Rombach et al., CVPR 2022) · ControlNet (Zhang et al.,
ICCV 2023) · AnimateDiff (Guo et al., ICLR 2024) · AnimateLCM (Wang et al., 2024) · VideoMAE (Tong et al., NeurIPS
2022) · MediaPipe (Lugaresi et al., 2019)
