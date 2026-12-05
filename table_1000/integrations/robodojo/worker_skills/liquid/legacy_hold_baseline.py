"""Measured inherited-grasp baseline using the frozen previous native S0.

No existing frozen full Liquid S2 recipe was found; do not call this a full-task solver.
"""
import pathlib,json,hashlib,numpy as np
def run(env,emit,last,out):
 from tower_cap.motion import Motion
 import tower_cap
 out=pathlib.Path(out);root=pathlib.Path(tower_cap.__file__).parent
 files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.py')}
 motion=Motion(env,emit,last,'right_arm')
 lm=env.scene_manager.layout_manager
 def bottle():
  p,q=lm.get_instance_pose(inst_name=lm.get_instance_name(env_idx=0,label='bottle'),env_idx=0)
  return np.asarray([*p,*q],dtype=float)
 initial=bottle();start=int(env.take_action_cnt[0]);measurements=[]
 def guard():
  actual=bottle();measurements.append({'native_step':int(env.take_action_cnt[0]),'bottle_pose':actual.tolist(),'tool_pose':motion.tool().tolist(),'information':'oracle object pose, read only'})
 motion.guard=guard
 for i in range(10):motion.send('legacy_frozen_s0_inherited_hold')
 result={'baseline':'frozen previous S0 Motion.send inherited hold for10 actions','entry':'tower_cap.motion.Motion.send','frozen_files_sha256':files,'start_step':start,'end_step':int(env.take_action_cnt[0]),'actions_used':int(env.take_action_cnt[0])-start,'initial_bottle_pose':initial.tolist(),'measurements':measurements,'legacy_full_liquid_s2_recipe_available':False,'full_task_recovery_claimed':False,'next_missing_capabilities':['bottle-mouth/cup alignment','controlled tilt and flow stop','upright completion'],'native_end_flag':bool(env.end_flag[0]),'native_success':bool(env.success[0]),'counts_as_success':False}
 (out/'legacy_baseline.json').write_text(json.dumps(result,indent=2));return result
