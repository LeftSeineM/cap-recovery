"""Subdivide the screened approach and pour while retaining the withdrawal."""

PACE_SUBSTEPS = 4
MAX_MODELED_TILT_STEP_DEG = 2.
MAX_OBSERVED_TILT_STEP_DEG = 4.
MAX_DWELL_TILT_DRIFT_DEG = 2.


def paced_commands(start, targets):
    commands = []
    for end in targets:
        for subdivision in range(1, PACE_SUBSTEPS):
            fraction = subdivision / PACE_SUBSTEPS
            commands.append([a+(b-a)*fraction for a,b in zip(start,end,strict=True)])
        commands.append(end)
        start = end
    return commands


def paced_stages(source_joints, stages):
    start = source_joints
    paced = []
    for section in stages[:2]:
        commands = paced_commands(start, section["joint_commands_rad"])
        if commands:
            start = commands[-1]
        paced.append({**section, "joint_commands_rad":commands})
    return [*paced,stages[2]]
