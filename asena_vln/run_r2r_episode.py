# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run ASENA-VLN on one R2R episode in Habitat (VLN-CE on Matterport3D).

    python -m asena_vln.run_r2r_episode --model path/to/asenavln-4b \\
        --episodes data/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz \\
        --scenes data/scene_datasets --episode-id 1 --video episode_1.mp4

The camera is a 720x720 RGB view with a 120-degree field of view, 0.88 m above the floor. An
action moves 0.25 m forward or turns 15 degrees, for at most 200 actions. The model is queried,
the walker runs up to four actions, and the loop repeats until the model stops. The episode
succeeds if the agent stops within 3 m of the goal, measured along the navmesh.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image

from asena_vln import ASENAVLN, waypoints_to_actions
from asena_vln.tokens import ACT_STOP, ACTION_NAMES

SIM_ACTIONS = {1: "move_forward", 2: "turn_left", 3: "turn_right"}
SENSOR_SIZE, SENSOR_HFOV, CAMERA_HEIGHT = 720, 120.0, 0.88
FORWARD_M, TURN_DEG = 0.25, 15.0
MAX_ACTIONS = 200
SUCCESS_M = 3.0
# Stop after this many queries in a row that leave the agent where it was (turning in place).
STUCK_QUERIES = 5


def load_episode(path: str, episode_id: int | None) -> dict:
    with gzip.open(path, "rt") as f:
        episodes = json.load(f)["episodes"]
    for ep in episodes:
        if episode_id is None or int(ep["episode_id"]) == episode_id:
            return ep
    raise SystemExit(f"episode {episode_id} is not in {path}")


def make_sim(scene: str, gpu: int):
    import habitat_sim
    import magnum as mn

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = scene
    sim_cfg.gpu_device_id = gpu
    sim_cfg.allow_sliding = True

    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.resolution = [SENSOR_SIZE, SENSOR_SIZE]
    rgb.hfov = mn.Deg(SENSOR_HFOV)
    rgb.position = [0.0, CAMERA_HEIGHT, 0.0]

    act = habitat_sim.agent.ActionSpec
    amount = habitat_sim.agent.ActuationSpec
    agent = habitat_sim.agent.AgentConfiguration(height=1.5, radius=0.1)
    agent.sensor_specifications = [rgb]
    agent.action_space = {
        "move_forward": act("move_forward", amount(amount=FORWARD_M)),
        "turn_left": act("turn_left", amount(amount=TURN_DEG)),
        "turn_right": act("turn_right", amount(amount=TURN_DEG)),
    }
    return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent]))


def geodesic(sim, a, b) -> float:
    import habitat_sim

    path = habitat_sim.ShortestPath()
    path.requested_start = np.asarray(a, dtype=np.float32)
    path.requested_end = np.asarray(b, dtype=np.float32)
    sim.pathfinder.find_path(path)
    return float(path.geodesic_distance)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="the checkpoint directory")
    ap.add_argument("--episodes", required=True, help="VLN-CE R2R split, e.g. val_unseen.json.gz")
    ap.add_argument("--scenes", required=True, help="directory that holds mp3d/<scene>/<scene>.glb")
    ap.add_argument("--episode-id", type=int, default=None, help="default: the first episode")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--video", default=None, help="write the agent's view to this .mp4")
    ap.add_argument("--log", default=None, help="write every query and its actions to this .json")
    args = ap.parse_args()

    import habitat_sim

    ep = load_episode(args.episodes, args.episode_id)
    instruction = ep["instruction"]["instruction_text"]
    goal = ep["goals"][0]["position"]
    print(f"episode {ep['episode_id']}  scene {ep['scene_id']}")
    print(f"instruction: {instruction.strip()}")

    model = ASENAVLN.from_pretrained(args.model, device=f"cuda:{args.gpu}")
    sim = make_sim(str(Path(args.scenes) / ep["scene_id"]), args.gpu)
    agent = sim.initialize_agent(0)
    state = habitat_sim.AgentState()
    state.position = np.asarray(ep["start_position"], dtype=np.float32)
    state.rotation = habitat_sim.utils.common.quat_from_coeffs(ep["start_rotation"])
    agent.set_state(state)

    frames = [Image.fromarray(sim.get_sensor_observations()["rgb"][..., :3])]
    positions = [agent.get_state().position.copy()]
    start_dist = geodesic(sim, positions[0], goal)
    log, called_stop, still, last_pos = [], False, 0, None

    while len(frames) - 1 < MAX_ACTIONS and not called_stop:
        pred = model.predict(frames, instruction)
        actions = waypoints_to_actions(pred.waypoints, pred.stop)
        step = len(frames) - 1
        dist = geodesic(sim, positions[-1], goal)
        head = pred.head.get("kind", "invalid")
        names = " ".join(ACTION_NAMES[a] for a in actions) or "STOP"
        print(f"step {step:3d}  head={head:<5s} waypoints={len(pred.waypoints)} "
              f"stop={pred.stop!s:<5s} -> {names:<32s} to goal {dist:5.2f} m")
        log.append({"step": step, "frame_ids": pred.frame_ids, "head": pred.head,
                    "waypoints": pred.waypoints.tolist(), "stop": pred.stop,
                    "actions": actions, "dist_to_goal": dist})

        if last_pos is not None and np.linalg.norm(positions[-1] - last_pos) < 1e-3:
            still += 1
        else:
            still, last_pos = 0, positions[-1]
        if not actions or still > STUCK_QUERIES:
            called_stop = True
            break
        for a in actions:
            if len(frames) - 1 >= MAX_ACTIONS:
                break
            if a == ACT_STOP:
                called_stop = True
                break
            obs = sim.step(SIM_ACTIONS[a])
            frames.append(Image.fromarray(obs["rgb"][..., :3]))
            positions.append(agent.get_state().position.copy())

    final_dist = geodesic(sim, positions[-1], goal)
    path_len = float(sum(np.linalg.norm(b - a) for a, b in zip(positions, positions[1:])))
    success = called_stop and final_dist < SUCCESS_M
    oracle = min(geodesic(sim, p, goal) for p in positions) < SUCCESS_M
    spl = float(success) * start_dist / max(start_dist, path_len)
    result = {"episode_id": ep["episode_id"], "scene_id": ep["scene_id"],
              "actions": len(frames) - 1, "called_stop": called_stop,
              "distance_to_goal": final_dist, "success": success, "oracle_success": oracle,
              "spl": spl, "path_length": path_len}
    print(json.dumps(result, indent=2))

    if args.log:
        Path(args.log).write_text(json.dumps({"result": result, "instruction": instruction,
                                              "queries": log}, indent=1))
    if args.video:
        import imageio.v2 as imageio

        imageio.mimwrite(args.video, [np.asarray(f) for f in frames], fps=4)
        print(f"wrote {args.video}")
    sim.close()


if __name__ == "__main__":
    main()
