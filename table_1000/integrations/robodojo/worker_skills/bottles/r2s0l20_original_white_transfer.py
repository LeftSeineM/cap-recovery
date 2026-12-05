"""Carry the inherited White60 with its original supported right-hand trajectory."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tower_cap.finish_primitives import pose, transform
from tower_cap.legal_joint_representative import nearest_legal
from tower_cap.rightmost_target import arr
from tower_cap.style import qdist


AUDIT = "R2S0L20_ORIGINAL_WHITE60_STATIONARY_HANDOVER_AUDIT.json"


def acquire(env, cell, binding, last, obj, emit, motion, guard, deposited, record):
    proof = json.loads(Path(__file__).with_name(AUDIT).read_bytes())
    assert binding["annotation_id"] == proof["case"] == "clean2_put_bottles_into_dustbin_s0_l20"
    assert binding["source_sha256"] == proof["source_sha256"] and binding["state_sha256"] == proof["state_sha256"]
    assert (binding["original_E"], binding["T"], binding["native_step_limit"]) == (309, 284, 700)
    target = "bottle0"
    assert binding["held_label"] == target and binding["held_arm"] == "right"
    assert binding["expected_categories"][target] == 60 and deposited == {"bottle1", "bottle2"}
    left, right = motion("left"), motion("right")
    grasp = np.linalg.inv(transform(right.tool())) @ transform(obj(target))
    before = obj(target)

    def right_hold():
        guard()
        expected = transform(right.tool()) @ grasp
        actual = transform(obj(target))
        distance = float(np.linalg.norm(expected[:3, 3] - actual[:3, 3]))
        angle = float(np.degrees(Rotation.from_matrix(expected[:3, :3].T @ actual[:3, :3]).magnitude()))
        record("right_route_held_guard", arm="right", position_error_m=distance, angle_error_deg=angle)
        assert distance <= .012 and angle <= 12

    cell = Path(cell)
    with np.load(cell / "objstate.npz") as raw, np.load(cell / "traj.npz") as trajectory:
        for step in range(285, 335):
            assert int(env.take_action_cnt[0]) == step - 1
            idx, = np.flatnonzero(raw["step_idx"] == step)
            action = {key.removeprefix("action_"): trajectory[key][idx].tolist()
                      for key in trajectory.files if key.startswith("action_")}
            for arm in (left, right):
                current = arr(arm.rm.get_joint(arm.arm, [0])[0]).reshape(-1)
                representative, _ = nearest_legal(np.asarray(action[arm.arm_key]), current, *arm.limits)
                assert np.max(abs(representative - current)) <= .20
                grip = np.asarray(action[arm.grip_key])
                assert np.all(np.isfinite(grip)) and np.all((-.005 <= grip) & (grip <= 1.005))
                action[arm.arm_key] = representative.tolist()
                action[arm.grip_key] = np.clip(grip, 0., 1.).tolist()
            assert float(action[left.grip_key][0]) > .99
            assert emit(action, {"stage": "S2_r2s0l20_original_white60_right_carry", "original_source_step": step})
            right_hold()
            for side, arm in (("left", left), ("right", right)):
                actual, expected = arm.tool(), trajectory[f"ee_{side}_arm_joint_state"][idx]
                assert np.linalg.norm(actual[:3] - expected[:3]) <= .015 and qdist(actual[3:], expected[3:]) <= 15
            if step == 305:
                rise = float(obj(target)[2] - before[2])
                assert rise > .16
                record("S2_original_right_grasp_verified", target=target, actual_lift_m=rise, fixed_right_grasp=grasp.tolist())

    m = motion("left")
    tool, body = transform(m.tool()), transform(obj(target))
    local = (np.linalg.inv(tool) @ body)[:3, 3]
    assert .123 < local[0] < .160 and abs(local[1]) < .029 and .024 < local[2] < .048
    center = np.asarray(proof["left_receiver_local_xyz"])
    tool[:3, 3] = body[:3, 3] - tool[:3, :3] @ center
    m.guard = right_hold
    m.move(pose(tool), "S2_r2s0l20_center_white60_receiver", spacing=.004, degrees=4)
    assert np.linalg.norm((np.linalg.inv(transform(left.tool())) @ transform(obj(target)))[:3, 3] - center) < .009
    for grip in (.89, .79, .70, .61, .55, .50, .46, .46):
        m = motion("left")
        m.guard = right_hold
        m.cmd[m.grip_key] = [grip]
        m.send("S2_r2s0l20_stationary_white60_receiver_close")
    reference = np.linalg.inv(transform(left.tool())) @ transform(obj(target))
    for grip in (.64, .83, 1.):
        m = motion("left", reference)
        m.cmd[right.grip_key] = [grip]
        m.send("S2_r2s0l20_open_white60_donor")

    def left_hold():
        motion("left", reference).guard()

    m = motion("right")
    m.guard = left_hold
    tool = transform(m.tool())
    away = -.084 * tool[:3, 0]
    assert away[0] > .045
    tool[:3, 3] += away
    m.move(pose(tool), "S2_r2s0l20_white60_axial_donor_withdrawal", spacing=.010, degrees=5)
    before = obj(target)
    m = motion("left", reference)
    high = m.tool()
    high[2] += .025
    m.move(high, "S2_r2s0l20_white60_independent_left_lift", spacing=.004, degrees=5)
    rise = float(obj(target)[2] - before[2])
    assert rise >= .015
    record("S2_right_pickup_handover_verified", target=target, actual_lift_m=rise, left_relative=reference.tolist())
    m = motion("right")
    m.guard = left_hold
    home = np.asarray(env.reward_manager.func_parser.robot_origin_endpose[0]["right_arm"], dtype=float).copy()
    home[2] = max(home[2], 1.02)
    m.move(home, "S2_r2s0l20_white60_empty_right_home", spacing=.016, degrees=5)
    return reference
