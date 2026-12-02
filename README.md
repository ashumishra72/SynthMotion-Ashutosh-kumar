# SynthMotion: Making New Training Videos from Body Poses

**Ashutosh Kumar** · ECE 649 Generative AI, Fall 2026 · Dr. Willie McClinton

This is my part of our team project, SynthMotion (my slides: 8–16).
I made new training videos by copying the body movement from real videos and changing everything else.

![Original clip, stick figure and new video](examples/running_original_pose_generated.gif)

*Left: a real video. Middle: the stick figure I take from it. Right: the new video made from that stick figure.*

---

## In one minute

- **The problem:** an action-recognition model trained on a few videos often learns the background, not the movement.
- **My idea:** keep the movement, change the person, clothes, place and light. The action stays the same, so the
  label (walking, jogging, running) stays correct. No new labelling needed.
- **What I did:**
  1. Found the body in every frame of a real video with **MediaPipe**.
  2. Turned it into a **stick figure**.
  3. Made a new video that follows the stick figure with **Stable Diffusion + ControlNet + AnimateLCM**.
  4. **Checked** that the new video really moves the same way.
  5. **Trained model C** (VideoMAE) on the real videos plus the new ones.
- **Main result:** the new videos keep the movement. **91.5%** of body joints match the original, compared with
  74.8% for a different video of the same action.

```
Real video ─► find the body ─► stick figure ─► make a new video ─► check the movement ─► train model C
(KTH, grey)   (MediaPipe)      (18 joints)     (SD + ControlNet      (same joints?)        (VideoMAE)
                                                + AnimateLCM)
```

---

## Results

| What I measured | Result | Slide |
|---|---|---|
| Frames where the body was found (walking / jogging / running) | 80.1% (85.7 / 82.9 / 71.9) | 10 |
| New videos made · time per video · GPU memory | 300 · 21 seconds · 7.5 GB | 12 |
| Same stick figure with 4 different prompts: joints that match | 96.9% | 14 |
| Joints that match the original vs a different video | **91.5% vs 74.8%** | 15 |
| New videos closer to their own original than to a different one (strict check) | 97.7% | 15 |
| Model C accuracy, 3 training runs (seeds 0 / 1 / 2) | 93.0 / 95.2 / 78.3% (average 88.8%) | 16 |

### One stick figure, four scenes

The prompt changes the person, clothes, place and light. The body still follows the same stick figure.

![Same stick figure, four prompts](results/figures/fig3_same_pose_different_prompts.png)

### Does the movement stay the same?

I find the body again in every new video and count how many joints are close to the original (this is called
**PCK**). To be fair, I also compare each new video with a *different* video of the same action. The new videos match
their own original much better.

![Movement check](results/figures/presentation/pose_fidelity_pck.png)

### Model C

Most mistakes are between **jogging and running**, because they look almost the same; only the speed is different.
Each row shows where the videos of one action ended up (all 3 runs together). A_real and B_conv are the same model
without my new videos, for comparison.

![Confusion matrices](results/training/figures/confusion_matrices.png)

**What happened with run 3 (seed 2):** it stopped too early. The model picked a checkpoint at step 150, chosen by
only 2 validation videos, and it called 37 of 52 jogging videos "running". When I let it train longer, it reached
93.0%. **What I learned:** decide how to pick the checkpoint *before* looking at the test results.

---

## Key words in simple terms

| Word | What it means here |
|---|---|
| **MediaPipe** | A Google tool that finds 33 body points (head, shoulders, knees…) in a picture |
| **Stick figure / skeleton** | The body points joined by lines; it shows the pose without the person |
| **Stable Diffusion** | An AI that draws a realistic picture from a text prompt |
| **ControlNet** | An add-on that makes Stable Diffusion follow the stick figure, so the pose is copied |
| **AnimateLCM** | An add-on that keeps all frames consistent (same person, smooth movement) and makes it fast |
| **PCK** | The share of body joints in the new video that are close to the same joints in the original |
| **VideoMAE** | The video model that recognises the action (walking, jogging, running) |
| **Seed** | A number that controls the randomness; different seeds give slightly different runs |
| **Checkpoint** | A saved copy of the model during training |

---

## What's in this folder

```
code/
  extract_pose.py      cuts the real clips and finds the body (MediaPipe)
  generate_videos.py   makes the new videos
  evaluate.py          checks the movement, makes tables and figures, checks my slide numbers
  train_model_c.py     trains model C and shows its results
  common.py            small shared helpers
  config.yaml          all settings in one place (prompts, video settings, training)
  run_pipeline.ps1/.sh runs everything in order
examples/              GIFs and videos of the results
results/               tables, figures, training results, samples, full_results.zip (all saved outputs)
```

---

## Step 1 — Set up (once)

You need **Python 3.11**. Open a terminal in this folder and run:

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install numpy pandas scipy matplotlib opencv-python "imageio[ffmpeg]" pyyaml tqdm
python -m zipfile -e results/full_results.zip results
```

- Line 1 makes a clean Python environment for this project.
- Line 2 turns it on (you will see `(.venv)` in the terminal).
- Line 3 installs the packages.
- Line 4 unpacks my saved results.

---

## Step 2 — Check my results (no GPU, about 5 minutes)

```bash
cd code
python evaluate.py slides
```

This recalculates every number on my slides from the saved files. The end should look like this:

```
[PASS] slide 10  frames with a detected pose, all training clips    80.1%
[PASS] slide 12  generated clips                                     300
[PASS] slide 14  aligned PCK@0.5 on the 12 same-pose clips           96.9%
[PASS] slide 15  aligned PCK@0.5: own source vs control              91.5% vs 74.8%
[PASS] slide 16  model C test accuracy, seeds 0 / 1 / 2              93.0 / 95.2 / 78.3
[PASS] slide 16  seed 2: jogging clips predicted as running          37/52
...
39 of 39 slide numbers match the saved results.
```

To see model C's results for each run:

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

To recalculate the movement check: `python evaluate.py fidelity` (it gives the same numbers again).

---

## Step 3 — Look at the files yourself (optional)

All outputs are normal files (`.npz`, `.npy`, `.csv`, `.jsonl`). From the `code` folder:

```python
import json
import numpy as np
import pandas as pd

# Body points in a real video: frames x 33 points x (x, y, depth, visibility)
pose = np.load("../results/outputs/pose/person04_running_d4_w2.npz")
print(pose["landmarks"].shape)                       # (18, 33, 4)

# How well the new videos kept the movement, per action
fid = pd.read_csv("../results/outputs/synthetic/animatediff/pose_fidelity.csv")
print(fid.groupby("action")[["pck_aligned", "control_pck_aligned"]].mean())

# The recipe of one new video: which real video, which prompt, which seed
record = json.loads(open("../results/outputs/synthetic/animatediff/provenance.jsonl").readline())
print(record["source_clip_id"], "|", record["prompt"], "| seed", record["seed"])
```

---

## Step 4 — Run everything from the start (NVIDIA GPU, about 2.5 hours)

I used an **RTX 5060 laptop GPU (8 GB)**. First install PyTorch and the other packages:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Download `walking.zip`, `jogging.zip` and `running.zip` from the [KTH dataset page](https://www.csc.kth.se/cvap/actions/)
and unzip them into `data/walking`, `data/jogging` and `data/running`. Then run:

```bash
cd code
powershell -ExecutionPolicy Bypass -File run_pipeline.ps1     # Linux/macOS: bash run_pipeline.sh
```

Or one step at a time:

| Command | What it does | Time |
|---|---|---|
| `python extract_pose.py --make-clips` | cuts the real clips (same clips as my run) | ~2 min |
| `python extract_pose.py` | finds the body in every training clip | ~10 min |
| `python generate_videos.py` | makes the 300 new videos | ~1.8 h |
| `python generate_videos.py --same-pose-demo` | one stick figure, four prompts | ~5 min |
| `python evaluate.py fidelity` | checks the movement | ~1 min |
| `python evaluate.py results` | makes the tables, figures and example videos | ~3 min |

Good to know:
- The AI models **download by themselves** the first time.
- If something stops, **run the same command again**; finished work is skipped.
- Every new video is saved with its real video, prompt and seed, so **the same videos come out again**.
- To try your own ideas, change the people, places or lighting in `code/config.yaml`, or make a small new set:
  `python generate_videos.py --budget 30 --tag new`

---

## Step 5 — Train model C (GPU, about 3 minutes per run)

```bash
python train_model_c.py train --seed 0 --out ../results/training/runs_new     # then --seed 1 and --seed 2
python train_model_c.py summary --runs ../results/training/runs_new
```

Model C uses the **same training settings** as the team's models A and B. The only difference is the data:
562 real videos **plus 218 of my new videos** that passed the quality check. A new run can give slightly different
numbers, because GPU training is a little random.

---

## Where this can be useful

- **More training data for free:** new labelled videos without filming or labelling, e.g. for sports, gestures or
  exercise.
- **Less background bias:** the same action in many places teaches a model the movement, not the place.
- **Privacy:** replace a real person with a made-up one who moves the same way, so a dataset can be shared safely.
- **Fitness and physiotherapy:** show one exercise with many body types, clothes and places.
- **Testing models:** create hard conditions (night, snow, indoors) that are missing from real data.
- **The movement check itself:** PCK can test any pose-guided video generator.

---

## Limits and next steps

- Model C was tested on 230 videos, but the team's models A and B on 432, so the comparison on slide 24 is only a
  rough one. **Next:** test all models on the same videos.
- Model C changes a lot between runs. **Next:** more runs and a fixed rule for picking the checkpoint.
- Finding the body is harder in small grey frames, dark scenes and dark clothes. **Next:** check in colour or at a
  higher resolution.

---

## Notes

- The quality check (`qc.csv`) was done by my teammate Ziyi and the first clip split by Milan. Their results are
  included in `full_results.zip`, so my code runs on its own. Everything else here is my own work.
- The KTH videos and the AI model files are not included; they download as described above.

## If something goes wrong

| Problem | What to do |
|---|---|
| `results/outputs not found` | Run `python -m zipfile -e results/full_results.zip results` in the main folder |
| `ModuleNotFoundError` | Turn on `.venv` and run the `pip install` lines again |
| `torch.cuda.is_available()` says `False` | Reinstall PyTorch with the `cu128` line and update the NVIDIA driver |
| `CUDA out of memory` | Close other programs that use the GPU (it needs about 7.5 GB) |
| Training says `skip (already done)` | Add `--out ../results/training/runs_new` |

## References

KTH dataset (Schüldt et al., 2004) · Stable Diffusion (Rombach et al., 2022) · ControlNet (Zhang et al., 2023) ·
AnimateDiff (Guo et al., 2024) · AnimateLCM (Wang et al., 2024) · VideoMAE (Tong et al., 2022) · MediaPipe
(Lugaresi et al., 2019)
