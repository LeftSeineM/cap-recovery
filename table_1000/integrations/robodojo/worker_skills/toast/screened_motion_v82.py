"""Fail-closed reuse of a successful joint trajectory; native action executor only."""
import numpy as np


def validate_replay(current, screened, result):
    current,screened=np.asarray(current),np.asarray(screened)
    trajectory=np.asarray(result.get('position'))
    if (result.get('status')!='Success' or current.shape!=(6,) or screened.shape!=(6,)
        or not np.isfinite(current).all() or not np.isfinite(screened).all()
        or trajectory.ndim!=2 or trajectory.shape[1]!=6
        or not 1<=len(trajectory)<=1400 or not np.isfinite(trajectory).all()):
        raise RuntimeError('live_screen_replay_invalid')
    drift=float(np.max(np.abs(current-screened)))
    first=float(np.max(np.abs(trajectory[0]-current)))
    if drift>.001 or first>.05:raise RuntimeError('live_screen_replay_start_mismatch')
    return drift,first


def execute_replay(expert,robot,target,result,start,stage):
    drift,first=validate_replay(expert.rm.get_joint(robot)[0],start,result)
    expert.record('live_screen_replay_v82',skill=stage,target=target,
        screened_start=start,start_drift=drift,first_waypoint_delta=first,
        trajectory=result['position'],replanned=False,collision_clearance_certified=False)
    expert.execute(list(expert.rm.plan_ee(0,robot.arm_name,result=result)))
    for i in range(41):
        actual=expert.tool_pose(robot)
        position=float(np.linalg.norm(target[:3,3]-actual[:3,3]))
        angle=float(np.arccos(np.clip((np.trace(target[:3,:3].T@actual[:3,:3])-1)/2,-1,1)))
        if not np.isfinite([position,angle]).all():raise RuntimeError('live_screen_tracking_nonfinite')
        expert.record('live_screen_tracking_v82',skill=stage,wait_actions=i,
            position_error=position,angle_error=angle,target=target,actual=actual)
        if position<.005 and angle<.06:return
        if i==40:raise RuntimeError('live_screen_tracking_failed')
        expert.execute([{} for _ in range(10)])
