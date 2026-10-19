# ASENA-VLN

ASENA-VLN is a vision-language navigation model built on Qwen3-VL-4B-Instruct. It reads a
navigation instruction and the RGB frames of the episode so far. It predicts the route ahead as
metric waypoints in the agent's body frame, and it predicts whether the route ends inside the
predicted window. This folder holds the inference code: the prompt, the decoding of the output, the
walker that turns waypoints into discrete actions, and a script that runs one R2R episode in
Habitat.

The weights are on the Hugging Face Hub as [`a8cheng/asenavln-4b`](https://huggingface.co/a8cheng/asenavln-4b).

## Installation

The R2R script needs Habitat-sim 0.2.4, which runs on Python 3.9. Use a separate environment
from the robot stack (the `asena` package needs Python 3.12):

```bash
conda create -n asena-vln -c conda-forge -c aihabitat python=3.9 habitat-sim=0.2.4 withbullet headless
conda activate asena-vln
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r asena_vln/requirements.txt
```

The Python API and `predict_frames.py` do not need Habitat-sim: any Python 3.9 or later with
`asena_vln/requirements.txt` works.

The model runs in bfloat16 on one GPU and needs about 10 GB of its memory.

## Use it from Python

Run the code from the root of the repository, so that `asena_vln` is importable.

```python
from PIL import Image
from asena_vln import ASENAVLN, waypoints_to_actions

model = ASENAVLN.from_pretrained("a8cheng/asenavln-4b")

frames = [Image.open(p) for p in frame_paths]   # every frame of the episode so far, start first
pred = model.predict(frames, "Walk out of the bedroom, turn left and stop by the couch.")

pred.waypoints   # (K, 3): x forward (m), y left (m), theta left turn (rad), cumulative from now
pred.stop        # True if the route ends inside the predicted window
pred.head        # the pixel-goal head: {"kind": "goal", "u", "v", "yaw_deg", ...}, "none" or "stop"
waypoints_to_actions(pred.waypoints, pred.stop)  # up to 4 actions; [] means STOP
```

Pass the whole history: the model picks its own frames from it. Frames can be any size; the model
was trained on a 720x720 view with a 120-degree field of view, 0.88 m above the floor.

## Run one R2R episode

Get the data:

- The R2R episodes of VLN-CE: `R2R_VLNCE_v1-3_preprocessed.zip` from the
  [VLN-CE repository](https://github.com/jacobkrantz/VLN-CE#data). Unzip it under `data/`.
- The Matterport3D scenes for Habitat (`mp3d/<scene>/<scene>.glb` and `.navmesh`), from
  [Matterport3D](https://niessner.github.io/Matterport/) under its terms of use. Put them in
  `data/scene_datasets/`.

Then run:

```bash
python -m asena_vln.run_r2r_episode \
    --episodes data/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz \
    --scenes data/scene_datasets \
    --episode-id 1 \
    --video episode_1.mp4 --log episode_1.json
```

The script prints one line per query (the head, the number of waypoints, the stop flag, the
actions and the distance to the goal). At the end it prints the outcome of the episode.
`--log` writes every query; `--video` writes the agent's view. Without `--episode-id`, it runs
the first episode of the file.

The loop:

1. The model reads the instruction and the frames so far.
2. The walker turns the predicted waypoints into at most four actions: 0.25 m forward, or a
   15-degree turn. A predicted stop within those four actions runs them, then STOP.
3. The actions run, each adds a frame, and the model is queried again.

The episode ends at STOP, after 200 actions, or after six queries in a row that leave the agent
where it was. It succeeds if the agent stops within 3 m of the goal, measured along the navmesh.

## Run it on your own frames

```bash
python -m asena_vln.predict_frames --frames path/to/frames \
    --instruction "Go through the door on the left and stop at the stairs."
```

The folder holds the frames of the episode so far, in name order; the last is the current view.

## The code

| File | What |
|---|---|
| `model.py` | `ASENAVLN`: loads the checkpoint, builds the inputs for a step, generates and decodes |
| `prompt.py` | Which frames the model sees, how many visual tokens each gets, and the chat text |
| `tokens.py` | The 1343 navigation tokens and their decoding: the trajectory block and the pixel-goal head |
| `walker.py` | Waypoints to discrete actions |
| `run_r2r_episode.py` | One R2R episode in Habitat-sim |
| `predict_frames.py` | One prediction on a folder of frames |

The output of the model is one token sequence with two blocks:

```
<pixel-goal head> <traj_future_start> x1 y1 θ1 ... xK yK θK [<stop>] <traj_future_end>
```

The head comes first. It holds the goal pixel in the current view (u and v in 0..1000 of the
width and height), the heading there, and whether that is the last goal. When no goal is in view,
it holds a short run of actions instead. On arrival, it holds a single `<pg_stop>`. The trajectory
block follows: up to eight cumulative (x, y, θ) poses, each from its own bin vocabulary. The
scripts drive the agent on the trajectory block.
