"""Same-asset right pickup and measured handover using the caller's sole recorder."""
import json,pathlib
import numpy as np
from scipy.spatial.transform import Rotation
from tower_cap.motion import Motion
from tower_cap.finish_primitives import transform,pose
from tower_cap.style import interp

def acquire(env,emit,get_last,obj,target,guard,record,binding):
 B=pathlib.Path(__file__).parent
 packet=json.loads((B/binding.get('right_pickup_reference','RIGHT_PICKUP_REFERENCE.json')).read_bytes());ref=packet['selected']
 hand=json.loads((B/binding.get('right_handover_reference','RIGHT_HANDOVER_REFERENCE.json')).read_bytes());rows={r['step']:r for r in hand['rows']}
 raw_close_source_pose=dict(rows[hand['closure_end']])
 reference_limit=float(binding.get('right_reference_max_rotation_deg',12));assert 12<=reference_limit<=65
 adopt_original=bool(binding.get('adopt_original_right_grasp',False))
 assert ref['arm']=='right' and packet['target_label']==target and packet['target_asset']==binding['expected_categories'][target]==hand['asset'] and ref['source']==hand['source']
 if not adopt_original:
  assert ref['rotation_delta_deg']<reference_limit
  if ref['rotation_delta_deg']>=12:assert ref.get('alignment_z',0)>.995,'Large reference rotation requires gravity-preserving matched pickup/handover family'
 preload_limit=float(binding.get('right_preload_limit',.45));hold_limit=float(binding.get('right_hold_limit',.45));assert .35<=preload_limit<=.52 and .35<=hold_limit<=.85
 if adopt_original:
  assert binding.get('skip_empty_left_clearance') is True,'Inherited right grasp must be captured before any clearance action'
  left=Motion(env,emit,get_last(),'left_arm');assert float(np.asarray(left.cmd[left.grip_key]).reshape(-1)[0])>.90,'Inherited right adoption expects original left hand open'
 def motion(side,held=None):
  m=Motion(env,emit,get_last(),side+'_arm')
  def check():
   guard()
   if held is not None:
    hs,reference=held;hm=Motion(env,emit,get_last(),hs+'_arm');expected=transform(hm.tool())@reference;actual=transform(obj(target));dp=float(np.linalg.norm(expected[:3,3]-actual[:3,3]));da=float(np.degrees(Rotation.from_matrix(expected[:3,:3].T@actual[:3,:3]).magnitude()));record('right_route_held_guard',arm=hs,position_error_m=dp,angle_error_deg=da);assert dp<=.012 and da<=12,'Right route held pose drift'
  m.guard=check;m.diagnose=lambda data:record('right_route_IK',detail=data);return m
 def carry(side,desired,reference,name,spacing=.012):motion(side,(side,reference)).move(pose(transform(desired)@np.linalg.inv(reference)),name,spacing=spacing,degrees=6)
 # Clear the open left tool vertically; acquisition itself remains source-relative.
 if not binding.get('skip_empty_left_clearance'):
  m=motion('left');up=m.tool();up[2]=max(up[2],1.02);m.move(up,'S2_clear_open_left',spacing=.01,degrees=6)
 b0=obj(target);delta=transform(b0)@np.linalg.inv(transform(ref['source_initial_bottle']));samples=ref['rows'];anchor=pose(delta@transform(samples[0]['tool']))
 if adopt_original:
  assert binding.get('held_arm')=='right' and target==binding['held_label']
  m=motion('right');original_grip=float(np.asarray(m.cmd[m.grip_key]).reshape(-1)[0]);assert 0<=original_grip<.85
  if binding.get('original_right_keep_grip_ceiling',True):hold_limit=min(hold_limit,original_grip,preload_limit)
  grasp=np.linalg.inv(transform(m.tool()))@transform(obj(target))
  for fraction in (.25,.5,.75,1.,1.,1.):
   m=motion('right',('right',grasp));m.cmd[m.grip_key]=[original_grip+fraction*(min(original_grip,preload_limit)-original_grip)];m.send('S2_original_right_bounded_preload')
  before=obj(target);raised=before.copy();raised[2]+=.03;carry('right',raised,grasp,'S2_verify_original_right_coupled_lift',spacing=.004);actual_lift=float(obj(target)[2]-before[2]);assert actual_lift>=.02,'Original right grasp not physically coupled'
  record('S2_original_right_grasp_verified',target=target,actual_lift_m=actual_lift,fixed_source_entry_grasp=grasp.tolist(),scope='Original source right grip retained; reference captured before bounded preload, never recalibrated; all actions use original native budget and full12mm12deg guard')
 else:
  m=motion('right');m.cmd[m.grip_key]=[1.];m.send('S2_open_right_before_pickup')
  retract=float(binding.get('right_open_retract_away_from_target_m_by_label',{}).get(target,0.));assert 0<=retract<=.08
  if retract:
   original_tool=m.tool();direction=original_tool[:3]-b0[:3];distance=float(np.linalg.norm(direction));assert .05<distance<.30 and float(np.asarray(get_last()[m.grip_key]).reshape(-1)[0])>.99
   goal=original_tool.copy();goal[:3]+=retract*direction/distance
   record('S2_open_right_retract_away_from_target_goal',target=target,original_tool=original_tool.tolist(),goal=goal.tolist(),baseline_bottle=b0.tolist(),initial_tool_bottle_distance_m=distance,retreat_m=retract,scope='Fully open hand moves away from original target center before reorientation/approach. Same original preclosure bottle baseline and raw source anchor retained; no intentional target release/settle reclassification, target pose write or baseline reset. Original tracking/joint/idle/native guards remain.')
   m.move(goal,'S2_open_right_retract_away_from_target',spacing=.008,degrees=5)
   displacement=float(np.linalg.norm(obj(target)[:3]-b0[:3]));angle=float(np.degrees(Rotation.from_matrix(transform(b0)[:3,:3].T@transform(obj(target))[:3,:3]).magnitude()));record('S2_open_right_retract_target_observation',target=target,position_change_m=displacement,angle_change_deg=angle);assert displacement<.008,'Bottle moved during open right retraction'
   if binding.get('right_preclosure_orientation_limit_deg') is not None:assert angle<=float(binding['right_preclosure_orientation_limit_deg']),'Right target rotated during open retraction'
  high=anchor.copy()
  vertical_clearance=float(binding.get('right_open_approach_vertical_clearance_m_by_label',{}).get(target,binding.get('right_open_approach_vertical_clearance_m',0.)));assert 0<=vertical_clearance<=.10;high[2]+=vertical_clearance
  approach_spacing=float(binding.get('right_open_approach_spacing_m',.008));assert .004<=approach_spacing<=.016
  if approach_spacing>.008:assert vertical_clearance>=.04,'Faster empty approach requires above-contact clearance'
  relax=float(binding.get('right_open_approach_local_y_relax_deg_by_label',{}).get(target,0.));assert -75<=relax<=0
  if relax:
   assert vertical_clearance>=.04 and float(np.asarray(get_last()[m.grip_key]).reshape(-1)[0])>.99,'Right approach pitch detour requires fully open hand and above-contact clearance'
   high_matrix=transform(high);high_matrix[:3,:3]=high_matrix[:3,:3]@Rotation.from_euler('y',relax,degrees=True).as_matrix();high=pose(high_matrix)
   record('S2_right_open_approach_pitch_relaxation',target=target,local_y_deg=relax,high_tool=high.tolist(),raw_source_open_anchor=anchor.tolist(),scope='Open right hand tilts about its local jaw-width axis for high approach only, then descends to the unchanged raw source open anchor. Original IK/tracking/joint/idle/preclosure and later grasp/native guards remain. No source/target state changes.')
  motion('right').move(high,'S2_right_high_approach',spacing=approach_spacing,degrees=5);motion('right').move(anchor,'S2_right_descend_open',spacing=.004)
  assert np.linalg.norm(obj(target)[:3]-b0[:3])<.008,'Bottle moved before right closure'
  preclosure_angle=float(np.degrees(Rotation.from_matrix(transform(b0)[:3,:3].T@transform(obj(target))[:3,:3]).magnitude()));record('S2_right_preclosure_target_observation',target=target,position_change_m=float(np.linalg.norm(obj(target)[:3]-b0[:3])),angle_change_deg=preclosure_angle,vertical_clearance_m=vertical_clearance)
  if binding.get('right_preclosure_orientation_limit_deg') is not None:
   limit=float(binding['right_preclosure_orientation_limit_deg']);assert 0<limit<=12 and preclosure_angle<=limit,'Right target rotated before closure'
  for sample in samples[1:]:
   m=motion('right');m.cmd[m.grip_key]=[float(np.clip(sample['grip'],0,1))];m.move(pose(delta@transform(sample['tool'])),'S2_right_demo_close_lift',spacing=.005,degrees=3)
  assert obj(target)[2]-b0[2]>=.03,'Right pickup did not physically lift'
  m=motion('right');grasp=np.linalg.inv(transform(m.tool()))@transform(obj(target))
  for _ in range(2):
   m=motion('right',('right',grasp));m.cmd[m.grip_key]=[min(float(np.asarray(m.cmd[m.grip_key]).reshape(-1)[0]),preload_limit)];m.send('S2_right_bounded_hold_preload')
  if binding.get('right_calibrate_after_final_preload'):
   temporary_grasp=grasp.copy();m=motion('right');grasp=np.linalg.inv(transform(m.tool()))@transform(obj(target));record('S2_right_grasp_calibration_after_final_grip',target=target,grip=float(np.asarray(m.cmd[m.grip_key]).reshape(-1)[0]),temporary_preload_reference=temporary_grasp.tolist(),transport_reference=grasp.tolist(),scope='New table acquisition only: temporary full12mm12deg guard applied during the two bounded preload actions, then one calibration after final grip change. Independent25mm/15mm lift and all following source transport/handover keep this reference immutable. Original-right adoption is excluded.')
  before=obj(target);raised=before.copy();raised[2]+=.025
  if target in binding.get('right_independent_lift_stop_when_verified_labels',[]):
   for index in range(1,8):
    waypoint=before.copy();waypoint[2]+=.025*index/7;carry('right',waypoint,grasp,'S2_right_verify_coupled_lift',spacing=.004)
    observed_rise=float(obj(target)[2]-before[2]);record('S2_right_independent_lift_waypoint_observation',target=target,waypoint_index=index,maximum_requested_rise_m=.025,minimum_body_rise_m=.015,actual_body_rise_m=observed_rise,fixed_before_pose=before.tolist(),immutable_grasp=grasp.tolist(),scope='Cumulative waypoints from one fixed pre-lift baseline. Carry returns only after original full held, joint and tracking checks; stop only after the existing actual15mm minimum. No reference/baseline reset, no threshold or native budget change.')
    if observed_rise>=.015:break
  else:carry('right',raised,grasp,'S2_right_verify_coupled_lift',spacing=.004)
  assert obj(target)[2]-before[2]>=.015
 if binding.get('right_transport_preserve_acquired_axial_twist'):
  assert hand.get('transport_start') is not None and hand['source']==ref['source'] and binding['right_axial_twist_asset']==packet['target_asset']
  expected=delta@transform(samples[-1]['bottle']);actual=transform(obj(target));relative=expected[:3,:3].T@actual[:3,:3];axis_error=float(np.degrees(np.arccos(np.clip(relative[2,2],-1,1))));assert axis_error<=12,'Source and acquired longitudinal axes differ too much for axial reference retarget'
  twist=float(np.arctan2(relative[1,0]-relative[0,1],relative[0,0]+relative[1,1]));offset=np.eye(4);offset[:3,:3]=Rotation.from_euler('z',twist).as_matrix()
  consistent_left=bool(binding.get('right_axial_retarget_left_tool_consistently',False))
  for sample in rows.values():
   source_body=transform(sample['bottle'])
   if consistent_left:
    source_left=transform(sample['left_tool']);adjusted_left=source_body@offset@np.linalg.inv(source_body)@source_left
    assert np.max(np.abs(np.linalg.inv(adjusted_left)@(source_body@offset)-np.linalg.inv(source_left)@source_body))<1e-8,'Axial retarget changed source left-tool/body relation'
    sample['left_tool']=pose(adjusted_left).tolist()
   sample['bottle']=pose(source_body@offset).tolist()
  if consistent_left:record('S2_axial_source_left_geometry_preserved',asset=packet['target_asset'],rows=len(rows),twist_deg=float(np.degrees(twist)),scope='Apply the same body-local axial reference change to source left tools about each source bottle pose, preserving inverse(left_tool)@bottle exactly; no target-state writes or grasp recalibration. All native held/tracking/joint guards remain unchanged.')
  record('S2_preserve_acquired_axial_orientation_in_source_goals',asset=packet['target_asset'],twist_deg=float(np.degrees(twist)),longitudinal_axis_error_deg=axis_error,source_body_offset=offset.tolist(),scope='One-time reference trajectory transform after independently verified acquisition; no target state writes, no grasp recalibration, full12mm/12deg held guards remain active throughout transport and handover')
 mature_tool_review=binding.get('left_handover_mature_tool_reference_by_label',{}).get(target)
 if mature_tool_review:
  if packet['target_asset']==50:
   assert mature_tool_review=='R2S1L26_LEFT_MATURE_GRASP_TOOL_AUDIT.json' and adopt_original and binding['held_label']==target and not binding.get('right_transport_preserve_acquired_axial_twist',False);close_step=222;mature_step=230
  else:
   assert packet['target_asset']==55 and mature_tool_review=='R2S0L22_WHITE55_LEFT_MATURE_TOOL_AUDIT.json' and not adopt_original and binding['held_label']!=target
   assert not binding.get('right_transport_preserve_acquired_axial_twist',False) or binding.get('right_axial_retarget_left_tool_consistently',False);close_step=352;mature_step=362
  review=json.loads((B/mature_tool_review).read_bytes());assert review['case']==binding['annotation_id'] and review['state_sha256']==binding['state_sha256'] and review['source']==ref['source'] and review['source_sha256']==ref['source_sha256'] and review['close_step']==hand['closure_end']==close_step and review['mature_step']==mature_step
  raw_close=raw_close_source_pose;assert np.max(np.abs(np.asarray(raw_close['left_tool'])-review['raw_close_left_tool']))<1e-7 and np.max(np.abs(np.asarray(raw_close['bottle'])-review['raw_close_bottle']))<1e-7
  offset=np.linalg.inv(transform(review['raw_close_left_tool']))@transform(review['raw_close_bottle'])@np.linalg.inv(transform(review['raw_mature_bottle']))@transform(review['raw_mature_left_tool'])
  dp=float(np.linalg.norm(offset[:3,3]));da=float(np.degrees(Rotation.from_matrix(offset[:3,:3]).magnitude()));assert dp<=.015 and da<=10 and np.max(np.abs(offset-np.asarray(review['local_tool_offset'])))<1e-7
  for sample in rows.values():sample['left_tool']=pose(transform(sample['left_tool'])@offset).tolist()
  record('S2_synthetic_mature_left_grasp_tool_goals',target=target,source=ref['source'],source_close_step=close_step,source_mature_step=mature_step,local_tool_offset=offset.tolist(),tool_offset_position_m=dp,tool_offset_angle_deg=da,scope='Explicit synthetic left-tool planning from the same successful source mature grasp geometry. Raw source arrays/body/right-tool/grip files stay unchanged; source left-tool goals receive one declared local offset before approach/closure. Raw close audit uses the pre-retarget snapshot; local right multiplication commutes with the common world-side axial left-tool transform. No target state writes, contact equivalence or grasp stability inferred. Original immutable right grasp remains guarded; actual left grasp captured once only after physical closure, before right release, then fixed through withdrawal/25mm-min15mm lift/carry with unchanged12mm12deg/15mm15deg/.20rad/table6mm/native guards.')
 if hand.get('transport_start') is not None:
  transport_spacing=float(binding.get('right_body_transport_spacing_m',.012));assert .004<=transport_spacing<=.012
  record('S2_source_transport_interpolation_config',target=target,adopt_original_right=adopt_original,spacing_m=transport_spacing,right_preload_limit=preload_limit,right_hold_limit=hold_limit,source=hand['source'],scope='Observed effective transport configuration before physical actions; initial and table acquisition routes must be interpreted separately.')
  transport=[rows[s] for s in sorted(rows) if hand['transport_start']<=s<=hand['anchor']];initial_delta=transform(obj(target))@np.linalg.inv(transform(transport[0]['bottle']));corrections=interp(pose(initial_delta),np.array([0.,0.,0.,1.,0.,0.,0.]),len(transport))
  stride=binding.get('right_source_transport_stride',1);assert isinstance(stride,int) and not isinstance(stride,bool) and 1<=stride<=4
  transport_steps=list(zip(transport,corrections));indices=set(range(0,len(transport_steps),stride));indices.add(len(transport_steps)-1)
  if binding.get('paired_transport_and_left_approach'):
   indices.add(next(i for i,(sample,_) in enumerate(transport_steps) if sample['step']>=hand['left_approach_start']))
  if target==binding.get('r2s0l20_early_sprite_receiver_label'):
   indices={index for index in indices if transport_steps[index][0]['step']<=437}
   assert max(transport_steps[index][0]['step'] for index in indices)==437 and hand['anchor']==440
   record('S2_r2s0l20_earlier_sprite_receiver_checkpoint_bound',target=target,source_step=437)
  if stride>1:record('S2_source_transport_reference_resampling',source=hand['source'],stride=stride,original_samples=len(transport_steps),retained_source_steps=[transport_steps[i][0]['step'] for i in sorted(indices)],scope='Retain original world correction at every selected source sample and exact approach-start/anchor endpoints. Motion still inserts Cartesian/rotation interpolation and bounded IK subdivisions; every physical action retains native budget and immutable held/tracking/joint/idle checks. Source closure rows unchanged; no target-state writes.')
  for sample,correction in (transport_steps[i] for i in sorted(indices)):
   desired=pose(transform(correction)@transform(sample['bottle']));m=motion('right',('right',grasp));m.cmd[m.grip_key]=[min(float(np.clip(sample['right_grip'],0,1)),hold_limit)];record('S2_matched_source_transport',source_step=sample['step'],desired_bottle=desired.tolist())
   if binding.get('paired_transport_and_left_approach') and sample['step']>=hand['left_approach_start']:
    assert hand.get('left_alignment')=='source_absolute'
    from tower_cap.paired_motion import PairedMotion
    paired=PairedMotion(env,emit,get_last());paired.guard=motion('right',('right',grasp)).guard;paired.diagnose=lambda data:record('S2_paired_transport_IK',detail=data);paired.cmd[m.grip_key]=m.cmd[m.grip_key];paired.cmd[motion('left').grip_key]=[1.]
    paired.move({'left_arm':pose(transform(correction)@transform(sample['left_tool'])), 'right_arm':pose(transform(desired)@np.linalg.inv(grasp))},'S2_paired_source_transport_left_open_approach',spacing=transport_spacing,degrees=5)
    record('S2_paired_transport_left_open_approach_completed',source_step=sample['step'],target=target,scope='Same-source simultaneous open-left approach and right-body transport, sole emitter/original budget, immutable measured right grasp and all physical guards retained')
   else:m.move(pose(transform(desired)@np.linalg.inv(grasp)),'S2_matched_demo_transport',spacing=transport_spacing,degrees=6)
 else:
  current=obj(target);staging=current.copy();staging[0]=min(staging[0],.12);staging[1]=min(staging[1],-.20);carry('right',staging,grasp,'S2_right_carry_inward_before_raise')
  high=obj(target);high[2]=max(high[2],1.08);carry('right',high,grasp,'S2_right_raise_handover');hand_pose=np.asarray(rows[hand['anchor']]['bottle']);above=hand_pose.copy();above[2]=max(1.08,above[2]);carry('right',above,grasp,'S2_right_center_handover');carry('right',hand_pose,grasp,'S2_right_handover_anchor')
 approach=[s for s in sorted(rows) if hand.get('left_approach_start',min(rows))<=s<=hand['anchor']][::2]
 if approach[-1]!=hand['anchor']:approach.append(hand['anchor'])
 if binding.get('paired_transport_and_left_approach'):
  assert hand.get('transport_start') is not None and hand.get('left_alignment')=='source_absolute'
  approach=[]
 for step in approach:
  m=motion('left',('right',grasp));m.cmd[m.grip_key]=[1.];adjusted=transform(rows[step]['left_tool']) if hand.get('left_alignment')=='source_absolute' else transform(obj(target))@np.linalg.inv(transform(rows[hand['anchor']]['bottle']))@transform(rows[step]['left_tool']);m.move(pose(adjusted),'S2_left_open_handover_approach',spacing=.012,degrees=5)
 if target==binding.get('r2s0l20_stationary_sprite_label'):
  assert binding['annotation_id']=='clean2_put_bottles_into_dustbin_s0_l20' and target=='bottle3' and hand['anchor']==440
  proof=json.loads((B/'R2S0L20_ORIGINAL_WHITE60_STATIONARY_HANDOVER_AUDIT.json').read_bytes())
  assert proof['case']==binding['annotation_id'] and proof['state_sha256']==binding['state_sha256']
  m=motion('left',('right',grasp));tool=transform(m.tool())
  assert float(np.asarray(m.cmd[m.grip_key]).reshape(-1)[0])>.99
  body=transform(obj(target));local=(np.linalg.inv(tool)@body)[:3,3]
  assert .106<local[0]<.139 and abs(local[1])<.023 and .032<local[2]<.062
  record('S2_r2s0l20_stationary_sprite_receiver_ready',target=target,center=local.tolist())
  if target==binding.get('r2s0l20_early_sprite_receiver_label'):
   checkpoint=json.loads((B/'R2S0L20_EARLY_SPRITE_RECEIVER_AUDIT.json').read_bytes())
   assert checkpoint['case']==binding['annotation_id'] and checkpoint['state_sha256']==binding['state_sha256']
   assert np.linalg.norm(local-np.asarray(checkpoint['local_at_open_checkpoint_m']))<.012
  for grip in (.94,.89,.84,.79,.72,.66,.59,.53,.49,.49):
   m=motion('left',('right',grasp));m.cmd[m.grip_key]=[grip]
   m.send('S2_r2s0l20_stationary_sprite_receiver_close')
 else:
  for step in range(hand['anchor']+1,hand['closure_end']+1):
   if binding.get('paired_handover_closure'):
    from tower_cap.paired_motion import PairedMotion
    r=rows[step];record('S2_handover_reference_sample',source_step=step,left_grip=r['left_grip'],right_grip=r['right_grip'],synchronized=True);paired=PairedMotion(env,emit,get_last());paired.guard=motion('right',('right',grasp)).guard;paired.diagnose=lambda data:record('S2_paired_IK',detail=data)
    paired.cmd[motion('left').grip_key]=[float(np.clip(r['left_grip'],0,1))];paired.cmd[motion('right').grip_key]=[min(float(np.clip(r['right_grip'],0,1)),hold_limit)];adjusted=transform(r['left_tool']) if hand.get('left_alignment')=='source_absolute' else transform(obj(target))@np.linalg.inv(transform(r['bottle']))@transform(r['left_tool']);paired.move({'left_arm':pose(adjusted),'right_arm':pose(transform(r['bottle'])@np.linalg.inv(grasp))},'S2_paired_source_handover_closure',spacing=.005,degrees=3)
    continue
   r=rows[step];record('S2_handover_reference_sample',source_step=step,left_grip=r['left_grip'],right_grip=r['right_grip']);m=motion('right',('right',grasp));m.cmd[m.grip_key]=[min(float(np.clip(r['right_grip'],0,1)),hold_limit)];m.move(pose(transform(r['bottle'])@np.linalg.inv(grasp)),'S2_right_follow_handover',spacing=.006,degrees=5)
   m=motion('left',('right',grasp));m.cmd[m.grip_key]=[float(np.clip(r['left_grip'],0,1))];adjusted=transform(r['left_tool']) if hand.get('left_alignment')=='source_absolute' else transform(obj(target))@np.linalg.inv(transform(r['bottle']))@transform(r['left_tool']);m.move(pose(adjusted),'S2_left_close_handover',spacing=.005,degrees=3)
 if binding.get('handover_left_preload_grip') is not None:
  m=motion('left');original_left_grip=float(np.asarray(m.cmd[m.grip_key]).reshape(-1)[0]);requested=float(binding['handover_left_preload_grip']);assert .35<=requested<=.52;closed=min(original_left_grip,requested)
  if closed<original_left_grip:
   for fraction in (.25,.5,.75,1.,1.,1.):
    m=motion('left',('right',grasp));m.cmd[m.grip_key]=[original_left_grip+fraction*(closed-original_left_grip)];m.send('S2_left_handover_bounded_preload_before_reference')
  record('S2_left_handover_final_grip_before_reference',target=target,original_grip=original_left_grip,final_grip=closed,scope='Bounded final acquisition closure while immutable right grasp/full12mm12deg guard remains active. Left reference will be captured once after final grip, before right release, and never reset during following lift/carry.')
 m=motion('left');left_ref=np.linalg.inv(transform(m.tool()))@transform(obj(target));before=obj(target)
 right_key=env.robot_manager.process_name(env.robot_manager.get_robot_by_arm_name('right_arm').gripper_name)
 for grip in (.65,.80,1.):
  m=motion('left',('left',left_ref));m.cmd[right_key]=[grip];m.send('S2_release_right_after_left_close')
 right_withdrawn=False
 if binding.get('withdraw_right_before_left_lift'):
  vertical=float(binding.get('right_empty_withdraw_vertical_m_by_label',{}).get(target,.05));assert 0<=vertical<=.05
  m=motion('right',('left',left_ref));assert float(np.asarray(m.cmd[m.grip_key]).reshape(-1)[0])>.99,'Right withdrawal requires fully open gripper'
  away=m.tool();away[0]+=.08;away[2]+=vertical;record('S2_open_right_withdraw_goal',target=target,vertical_m=vertical,horizontal_m=.08,goal=away.tolist(),scope='Open-hand path only. Fixed pre-release left grasp remains guarded throughout withdrawal; unchanged25mm/min15mm independent left lift follows. No target state, grasp reference, counter or physical/native threshold changes.')
  if target==binding.get('r2s0l20_stationary_sprite_label'):
   tool=transform(m.tool());direction=-.084*tool[:3,0];assert direction[0]>.065
   tool[:3,3]+=direction
   m.move(pose(tool),'S2_r2s0l20_sprite_open_axial_retreat',spacing=.010,degrees=5)
  elif adopt_original and target==binding.get('r2s0l20_donor_withdraw_label'):
   assert binding['annotation_id']=='clean2_put_bottles_into_dustbin_s0_l20' and binding['T']==284 and target=='bottle0'
   proof=json.loads((B/'R2S0L20_ORIGINAL_RIGHT_DONOR_WITHDRAWAL_AUDIT.json').read_bytes())
   assert proof['case']==binding['annotation_id'] and proof['state_sha256']==binding['state_sha256'] and proof['donor']==hand['source'] and proof['donor_sha256']==hand['source_sha256']
   path=proof['rows'];assert [r['step'] for r in path]==[477,480,483,486,489] and all(r['open_grip']>.95 for r in path)
   correction=transform(m.tool())@np.linalg.inv(transform(path[0]['wrist']))
   corrections=interp(pose(correction),np.array([0.,0.,0.,1.,0.,0.,0.]),len(path)-1)
   for row,offset in zip(path[1:],corrections):
    m=motion('right',('left',left_ref));assert float(np.asarray(m.cmd[m.grip_key]).reshape(-1)[0])>.99
    m.move(pose(transform(offset)@transform(row['wrist'])),'S2_r2s0l20_original_donor_open_withdraw',spacing=.012,degrees=5)
   separation=float(np.linalg.norm(motion('right').tool()[:3]-obj(target)[:3]))
   assert separation>.23,'Open right tool did not separate before independent left lift'
   record('S2_r2s0l20_original_donor_open_withdraw_verified',target=target,tool_body_separation_m=separation)
  else:
   m.move(away,'S2_right_withdraw_before_independent_left_lift',spacing=.008,degrees=5)
  right_withdrawn=True
  record('S2_right_withdrawn_before_independent_left_lift',target=target,bottle=obj(target).tolist(),scope='Separate the open right fingers/palm before independent left lift; immutable left grasp and full12mm12deg held guards active at every action')
 before=obj(target);raised=before.copy();raised[2]+=.025
 for attempt in range(3):
  carry('left',raised,left_ref,'S2_verify_left_coupled_lift',spacing=.004);actual_lift=float(obj(target)[2]-before[2]);record('S2_left_independent_lift_attempt',attempt=attempt+1,requested_lift_m=.025,actual_lift_m=actual_lift,minimum_lift_m=.015,fixed_body_goal=raised.tolist(),scope='Same post-release baseline, same fixed25mm goal, immutable pre-release left grasp; all actions consume original native budget and retain full held/tracking/joint guards')
  if actual_lift>=.015:break
 assert actual_lift>=.015,'Left independent lift did not reach15mm after bounded completion attempts'
 record('S2_right_pickup_handover_verified',target=target,bottle=obj(target).tolist(),left_relative=left_ref.tolist(),source=hand['source'])
 if target==binding.get('r2s0l20_sprite_direct_bin_label'):
  assert target=='bottle3' and packet['target_asset']==2 and right_withdrawn and actual_lift>=.015
  proof=json.loads((B/'R2S0L20_SPRITE_DIRECT_BIN_AUDIT.json').read_bytes())
  assert proof['case']==binding['annotation_id'] and proof['state_sha256']==binding['state_sha256']
  gripper=motion('left');initial=float(np.asarray(gripper.cmd[gripper.grip_key]).reshape(-1)[0])
  assert .47<initial<.51
  for fraction in (.25,.50,.75,1.,1.):
   left=motion('left',('left',left_ref))
   left.cmd[left.grip_key]=[initial+fraction*(proof['stable_carry_preload']-initial)]
   left.send('S2_r2s0l20_sprite_bounded_preload_after_independent_lift')
  record('S2_verified_left_bounded_tightening_completed',target=target,original_grip=initial,final_grip=proof['stable_carry_preload'],independent_lift_m=actual_lift,fixed_pre_release_left_relative=left_ref.tolist())
  from tower_cap.paired_motion import PairedMotion
  lm=env.scene_manager.layout_manager
  def vertices(label):
   name=lm.get_instance_name(env_idx=0,label=label)
   return np.asarray(lm.get_instance_bbox_vertices(inst_name=name,env_idx=0)).reshape(-1,3)
  right=motion('right');right_home=np.asarray(env.reward_manager.func_parser.robot_origin_endpose[0][right.arm.arm_name],dtype=float).copy()
  right_home[2]=max(1.02,right_home[2])
  left=motion('left',('left',left_ref));nominal=transform(left.tool())@left_ref;actual=transform(obj(target))
  rim=transform(obj('dustbin'));world=vertices('dustbin')@rim[:3,:3].T+rim[:3,3]
  bbox=vertices(target);yaw=Rotation.from_euler('z',proof['body_yaw_deg'],degrees=True).as_matrix()
  rotated=np.concatenate([bbox@(yaw@nominal[:3,:3]).T,bbox@(yaw@actual[:3,:3]).T])
  goal=nominal.copy();goal[:3,:3]=yaw@nominal[:3,:3]
  goal[:3,3]=[world[:,0].max()-rotated[:,0].max()-proof['body_inboard_margin_m'],proof['body_y_m'],proof['body_z_m']]
  assert goal[2,3]+rotated[:,2].min()>.79
  pair=PairedMotion(env,emit,get_last())
  def verify():
   left.guard()
   measured=transform(obj(target))
   assert (bbox@measured[:3,:3].T+measured[:3,3])[:,2].min()>.775
   assert np.linalg.norm(right.tool()[:3]-measured[:3,3])>.19
  pair.guard=verify;pair.diagnose=lambda data:record('S2_paired_IK',detail=data)
  record('S2_r2s0l20_sprite_direct_bin_goal',target=target,body_goal=pose(goal).tolist())
  pair.move({'left_arm':pose(goal@np.linalg.inv(left_ref)),'right_arm':right_home},'S2_r2s0l20_sprite_direct_bin_carry',spacing=proof['stable_carry_spacing_m'],degrees=5)
  return left_ref
 if not right_withdrawn:
  m=motion('right',('left',left_ref));away=m.tool();away[0]+=.08;away[2]+=.05;m.move(away,'S2_right_withdraw_handover',spacing=.008,degrees=5)
 if target in binding.get('verified_left_post_transfer_preload_grip_by_label',{}):
  assert not adopt_original and binding['expected_categories'][target]==55 and actual_lift>=.015,'Late closure requires new55 and completed independent left lift'
  requested=float(binding['verified_left_post_transfer_preload_grip_by_label'][target]);assert .35<=requested<=.52
  m=motion('left',('left',left_ref));assert float(np.asarray(m.cmd[right_key]).reshape(-1)[0])>.99,'Late left closure requires fully open right'
  original_left_grip=float(np.asarray(m.cmd[m.grip_key]).reshape(-1)[0]);closed=min(original_left_grip,requested)
  if closed<original_left_grip:
   for fraction in (.25,.5,.75,1.,1.,1.):
    m=motion('left',('left',left_ref));m.cmd[m.grip_key]=[original_left_grip+fraction*(closed-original_left_grip)];m.send('S2_verified_left_bounded_tightening_fixed_reference')
  record('S2_verified_left_bounded_tightening_completed',target=target,original_grip=original_left_grip,final_grip=closed,independent_lift_m=actual_lift,fixed_pre_release_left_relative=left_ref.tolist(),scope='Optional new55 only, after measured15mm independent lift and physical right release/withdrawal. Every tightening action uses the original pre-release immutable left G/full12mm12deg guard; no recapture or tolerance/state/counter change.')
 # Return the unloaded right arm while continuously checking the left hold.
 m=motion('right',('left',left_ref));home=np.asarray(env.reward_manager.func_parser.robot_origin_endpose[0][m.arm.arm_name],dtype=float);above=home.copy();above[2]=max(above[2],1.02)
 if binding.get('paired_home_and_left_prestage'):
  from tower_cap.paired_motion import PairedMotion
  staging=obj(target);staging[0]=min(staging[0],-.18);staging[1]=min(staging[1],-.18);paired=PairedMotion(env,emit,get_last());paired.guard=motion('left',('left',left_ref)).guard;paired.diagnose=lambda data:record('S2_paired_IK',detail=data);paired.move({'left_arm':pose(transform(staging)@np.linalg.inv(left_ref)),'right_arm':above},'S2_pair_right_home_left_prestage',spacing=.012,degrees=6)
 else:m.move(above,'S2_right_above_home',spacing=.01,degrees=6)
 if binding.get('right_native_home_stop_when_satisfied',False):
  value=float(env.reward_manager.func_parser.is_robot_back_to_origin(dict(env_idx=0,arm_tag=m.arm.arm_name,pos_threshold=.15,rot_threshold=20)))
  record('S2_right_original_native_home_observation',target=target,value=value,pos_threshold=.15,rot_threshold=20,scope='Read unchanged deployed per-arm native home predicate with the task original defaults. Skip only the additional exact-home descent when this native predicate already passes; left immutable grasp and every previous physical action guard remain unchanged.')
  if value>=1.:
   motion('left',('left',left_ref)).guard();return left_ref
 motion('right',('left',left_ref)).move(home,'S2_right_native_home',spacing=.008,degrees=5)
 return left_ref
