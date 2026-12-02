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

## Results

| What I measured | Result | Slide |
|---|---|---|
| Frames where a pose was found (walking / jogging / running) | 80.1% (85.7 / 82.9 / 71.9) | 10 |
| Videos generated · average time per video · peak GPU memory | 300 · 21.2 s · 7.52 GB | 12 |
| Same skeleton with 4 different prompts (aligned PCK) | 96.9% | 14 |
| Motion kept: aligned PCK, own source vs control | **91.5% vs 74.8%** | 15 |
| Model C test accuracy, seeds 0 / 1 / 2 | 93.04 / 95.22 / 78.26% (mean 88.84 ± 9.23) | 16 |

Seed 2 was the weak run: validation picked an early checkpoint (update 150) that mixed up jogging and running
(37 of 52 jogging clips called running). Training longer reached 93.0%. My takeaway was to fix the checkpoint rule
before looking at test results.

All of these numbers can be recomputed from the saved files with one command (see below).

## What's in here

```
code/
  extract_pose.py      rebuilds the real clips and runs MediaPipe pose extraction
  generate_videos.py   generates the new videos (SD 1.5 + ControlNet + AnimateLCM)
  evaluate.py          pose check (PCK), tables, figures, and the slide check
  train_model_c.py     trains model C and summarises the runs
  common.py            shared helpers
  config.yaml          all settings in one place
  run_pipeline.ps1/.sh runs everything in order
examples/              GIFs and videos of the results
results/               tables, figures, training results, samples, and full_results.zip (all saved outputs)
```

## Setup

I used Python 3.11. From the repository folder:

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
python train_model_c.py summary
python evaluate.py fidelity
```

- `evaluate.py slides` recomputes every number on my slides and should end with **39 of 39 slide numbers match**.
- `train_model_c.py summary` prints model C for each seed and the seed 2 confusion matrix.
- `evaluate.py fidelity` recomputes the PCK scores and gives the same values as before.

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
same videos come out again.

## Training model C (GPU)

```bash
python train_model_c.py train --seed 0 --out ../results/training/runs_new    # then --seed 1 and --seed 2
python train_model_c.py summary --runs ../results/training/runs_new
```

Model C uses the same recipe as models A and B (VideoMAE-Small, 400 AdamW updates, batch 8, lr 5e-5). The only
difference is the data: 562 real clips plus the 218 generated clips that passed the quality check. Retrained numbers
can differ a little from mine because GPU training isn't fully deterministic.

## Notes

- Model C was tested on 230 clips, while the team's baselines used 432, so the comparison on slide 24 is descriptive
  rather than direct.
- The quality check (`qc.csv`) was done by Ziyi and the original clip split by Milan. Their outputs are included in
  `full_results.zip` so my code runs on its own. Everything else here is my own work.
- The KTH videos and the model weights are not included; they are downloaded as described above.

## If something goes wrong

| Problem | What to do |
|---|---|
| `results/outputs not found` | Run `python -m zipfile -e results/full_results.zip results` from the repository folder |
| `ModuleNotFoundError` | Activate `.venv` and run the `pip install` commands again |
| `torch.cuda.is_available()` prints `False` | Reinstall PyTorch with the `cu128` command and update the NVIDIA driver |
| Training says `skip (already done)` | Add `--out ../results/training/runs_new` |
