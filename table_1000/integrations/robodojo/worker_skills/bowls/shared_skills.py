"""Finite rim pick -> nested release skills adapted to native RoboDojo primitives.
Privileged geometry. Not a Table1000 runtime import or a full collision planner.
"""
import json
import hashlib
import copy
import time
from pathlib import Path
import numpy as np
from transforms3d.quaternions import quat2mat, mat2quat
from rim_frames import wall_aligned_rotation
from bounded_release import live_candidate,released_hand_evidence
from approach_geometry import load_hand_geometry,CandidateGeometryError,HAND_GEOMETRY_SHA256
from trajectory_pregrasp import load_fk_model,derive_trajectory_pregrasp


def array(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)

def matrix(pose):
    pose = array(pose)
    result = np.eye(4)
    result[:3, :3] = quat2mat(pose[3:])
    result[:3, 3] = pose[:3]
    return result


# K1: retain original native-endpoint timing; K4 was not a calibrated necessity.
# This one bounded experiment tests all three transfers within unchanged native800.
HELD_TRANSPORT_TIME_FACTOR = 1

def stretch_native_polyline(updates, commanded, interval, factor=HELD_TRANSPORT_TIME_FACTOR):
    """Stretch the actual native-endpoint joint polyline, not planner dt.

    NativeAdapter consumes one block of `interval` controls per native action.
    Each returned endpoint is represented by such a block; no endpoint is
    dispatched twice merely to wait. Start is commanded, never measured q.
    """
    if not isinstance(factor, int) or factor != HELD_TRANSPORT_TIME_FACTOR or interval <= 0:
        raise ValueError('this bounded experiment requires exactly fixed factor1')
    updates = list(updates)
    source = copy.deepcopy(commanded)
    endpoints = []
    channels = set().union(*(set(update) for update in updates)) if updates else set()
    if not channels.issubset(commanded):
        raise ValueError('unknown target channel in timed trajectory')
    previous = {key: np.asarray(commanded[key]['position'], dtype=float).copy() for key in sorted(channels)}
    source_start = {key: value.tolist() for key, value in previous.items()}
    for start in range(0, len(updates), interval):
        for update in updates[start:start+interval]:
            source.update(copy.deepcopy(update))
        endpoints.append({key: np.asarray(source[key]['position'], dtype=float).copy() for key in sorted(channels)})
    expanded = []
    for endpoint in endpoints:
        for subdivision in range(1, factor+1):
            alpha = subdivision/factor
            command = {key: {'position': ((1-alpha)*previous[key]+alpha*endpoint[key]).tolist()}
                for key in sorted(channels)}
            expanded.extend(copy.deepcopy(command) for _ in range(interval))
        previous = endpoint
    payload = dict(start=source_start, endpoints=[{key:value.tolist() for key,value in e.items()} for e in endpoints])
    return expanded, dict(factor=factor, source_native_actions=len(endpoints),
        retimed_native_actions=len(endpoints)*factor,
        source_physics_rows=len(updates), retimed_physics_rows=len(expanded),
        source_polyline_sha256=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),
        start_source='current_commanded_targets', interpolation='linear on original native endpoint segments',
        path_preserved='same native joint polyline and endpoints; no new IK/planner search')

def transport_axis_proxy(source_origin, grasp_point, closing_axis, support_origin):
    """Unit horizontal-load moment arm; asset origin is NOT a known COM."""
    c, p, y, target = [np.asarray(v, dtype=float).copy() for v in
        (source_origin, grasp_point, closing_axis, support_origin)]
    y = y/np.linalg.norm(y)
    d = target-c
    d[2] = 0.
    norm = float(np.linalg.norm(d))
    degenerate = norm <= np.finfo(float).eps
    if degenerate:
        d[:] = 0.
    else:
        d /= norm
    primary = 0. if degenerate else float(abs(np.dot(np.cross(c-p,d),y)))
    gravity = float(abs(np.dot(np.cross(c-p,np.array([0.,0.,-1.])),y)))
    return dict(primary_axis_moment_arm_m=primary, gravity_axis_moment_arm_log_m=gravity,
        source_origin=c, grasp_point=p, closing_axis_unit=y, horizontal_direction_unit=d,
        horizontal_transfer_distance_m=norm, degenerate_horizontal_transfer=degenerate,
        mass_center_source='asset_origin_proxy; actual COM unknown',
        proxy_meaning='moment arm per unit horizontal force; not measured torque or grip capacity')

def source_pair_normal_redirection(inner_normal, outer_normal, closing_axis):
    """Local two-source-sample geometric proxy, not measured contact capacity."""
    vectors = [np.asarray(v,dtype=float) for v in (inner_normal,outer_normal,closing_axis)]
    for vector in vectors:
        if vector.shape != (3,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector),1.,rtol=0.,atol=1e-6):
            raise ValueError('source normal/closing axis must be finite unit3')
    inner, outer, closing = vectors
    cosine = float(np.clip(min(abs(np.dot(inner,closing)),abs(np.dot(outer,closing))),0.,1.))
    value = float(np.sqrt(max(0.,1.-cosine*cosine))/cosine) if cosine else float('inf')
    return dict(source_pair_normal_redirection_proxy=value,
        source_pair_normal_cosine=cosine,
        source_pair_normal_redirection_angle_rad=float(np.arccos(cosine)),
        source_pair_nonopposition_angle_rad=float(np.arccos(np.clip(-np.dot(inner,outer),-1.,1.))))

class SharedSkills:
    def __init__(self, env, output, deadline, execute):
        self.env, self.rm = env, env.robot_manager
        self.lm = env.scene_manager.layout_manager
        self.out, self.deadline, self.execute = Path(output), deadline, execute
        self.home = {r.arm_name: array(self.rm.get_joint(r)[0]).copy() for r in self.rm.robot_list}
        self.home_tool = {r.arm_name: self.tool_pose(r).copy() for r in self.rm.robot_list}
        geometry = env.bowls_case_selection
        self.geometry_model_id = geometry['geometry_model_id']
        profile_path = Path(__file__).with_name(geometry['rim_profile_file'])
        self.rim_profiles = json.loads(profile_path.read_text(encoding='utf8'))
        asset_path = Path(geometry['asset_relative_path'])
        if hashlib.sha256(asset_path.read_bytes()).hexdigest() != self.rim_profiles['asset_sha256'] or self.rim_profiles['asset_sha256'] != geometry['asset_sha256']:
            raise RuntimeError('rim normal cache asset SHA mismatch')
        if self.rim_profiles['profile_z_m'] != geometry['profile_z_m'] or len(self.rim_profiles['profiles']) != 4:
            raise RuntimeError('rim normal cache profile scope mismatch')
        self.approach_hand_geometry = load_hand_geometry()
        self.approach_object_geometry = json.loads(Path(__file__).with_name(geometry['relocation_geometry_file']).read_bytes())
        if self.approach_object_geometry['asset_sha256'] != geometry['asset_sha256']:
            raise RuntimeError('pregrasp source asset geometry SHA mismatch')
        self.trajectory_fk_model = load_fk_model(geometry['verified_fk_urdf'], self.approach_hand_geometry['urdf_sha256'])
        self.native_plan_serial = 0
        self.reference = None
        self.held_label = self.held_robot = None

    def record(self, stage, **fields):
        with (self.out/'stages.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(stage=stage, monotonic=time.monotonic(),
                native_actions=int(self.env.take_action_cnt[0]), **fields),
                default=lambda x: array(x).tolist())+'\n')
        recorder = getattr(self, 'checkpoint_recorder', None)
        if recorder is not None:
            recorder.event(stage, fields)
        if time.monotonic() >= self.deadline:
            raise TimeoutError('finite skill wall deadline')

    def object_pose(self, label):
        pos, quat = self.lm.get_instance_pose(0, label=label)
        return matrix(np.r_[array(pos), array(quat)])

    def tool_pose(self, robot):
        return matrix(self.rm.get_real_endpose(robot, env_idx_list=[0], is_relative=True)[0])

    def plan(self, robot, target, stage, joints=None):
        q_input = array(self.rm.get_joint(robot)[0] if joints is None else joints).copy()
        pose_input = list(target[:3, 3])+list(mat2quat(target[:3, :3]))
        origin_input = array(robot.entity_origin_pose).copy()
        self.record('plan_input', operation=stage, arm=robot.arm_name, target=target,
            native_q_input=q_input,
            q_source=('actual_joint_state' if joints is None else 'candidate_previous_planned_endpoint'),
            native_target_pose7=pose_input, entity_origin_pose=origin_input,
            native_constraint_pose=None)
        before = time.monotonic()
        result = self.rm.planner[robot.robot_name].plan_path(q_input, pose_input, origin_input)
        raw_path=self.save_native_result(stage,robot,result)
        self.validate_native_result(robot,result)
        self.record('plan_result', operation=stage, status=result.get('status'),
            wall_seconds=time.monotonic()-before, native_result_keys=sorted(result),native_full_result=raw_path,
            native_result_fields={key:value for key,value in result.items()
                if key not in ('position','velocity','acceleration')},
            native_position_shape=(list(np.shape(result['position'])) if 'position' in result else None),
            native_final_q=(array(result['position'][-1]).copy() if 'position' in result and len(result['position']) else None),
            reason_source='only existing native return fields; Fail does not expose IK/opt/collision cause',
            meaning='native planner result; not a physical reachability or collision proof')
        return result

    def validate_native_result(self,robot,result):
        if not isinstance(result,dict) or result.get('status') not in ('Success','Fail'):
            raise RuntimeError('native_interface_unknown_result')
        if result['status']=='Success':
            names=list(self.rm.planner[robot.robot_name].active_joints_name)
            if len(names)!=len(set(names)) or names!=['joint'+str(i) for i in range(1,7)]:raise RuntimeError('native_active_order_drift')
            position=array(result['position'])
            if position.ndim!=2 or position.shape[0]<1 or position.shape[1]!=len(names) or not np.isfinite(position).all():raise RuntimeError('native_interface_position_shape_or_nonfinite')
            for key in ('velocity','acceleration'):
                if key=='acceleration' and key not in result:continue
                values=array(result[key])
                if values.shape!=position.shape or not np.isfinite(values).all():raise RuntimeError('native_interface_'+key)

    def save_native_result(self,stage,robot,result):
        self.native_plan_serial+=1
        name='原生规划轨迹_'+str(self.native_plan_serial).zfill(4)+'_'+stage+'.json'
        payload=dict(stage=stage,arm=robot.arm_name,joint_names=list(self.rm.planner[robot.robot_name].active_joints_name),result=result)
        raw=json.dumps(payload,default=lambda x:array(x).tolist(),allow_nan=True).encode('utf8')
        with (self.out/name).open('xb') as stream:stream.write(raw)
        return dict(path=name,sha256=hashlib.sha256(raw).hexdigest(),native_rows=(len(result['position']) if isinstance(result,dict) and 'position' in result and np.ndim(result['position'])>0 else None))

    def joint_plan(self,robot,goal,stage,joints=None):
        actual=array(self.rm.get_joint(robot)[0] if joints is None else joints).copy();goal=array(goal).copy()
        self.record('plan_input',operation=stage,arm=robot.arm_name,native_q_input=actual,native_goal_q=goal,
            joint_names=list(self.rm.planner[robot.robot_name].active_joints_name),q_source='actual_joint_state' if joints is None else 'candidate_previous_planned_endpoint',method='plan_joint')
        before=time.monotonic();result=self.rm.planner[robot.robot_name].plan_joint(actual,goal)
        raw=self.save_native_result(stage,robot,result);self.validate_native_result(robot,result)
        self.record('plan_result',operation=stage,status=result['status'],method='plan_joint',wall_seconds=time.monotonic()-before,
            native_full_result=raw,native_final_q=(array(result['position'][-1]).copy() if result['status']=='Success' else None),meaning='native joint plan; not physical execution')
        return result

    def preview_trajectory_candidate(self,robot,grasp,above,release,retreat,identity):
        # Eight finite wrapper calls: live proposal, joint connection, grasp/probe/lift/above/release/retreat.
        proposal=self.plan(robot,grasp,'candidate_live_grasp_proposal')
        if proposal['status']!='Success':
            self.record('candidate_reject',candidate=identity,layer='native_motion',operation='live_grasp_proposal',reason='Fail',executed=False);return None
        case=self.env.bowls_case_selection
        table=json.loads(Path(self.env.seed_manager.seed_info[case['layout_index']]['scene_layout']).read_bytes())['Table']
        poses={label:self.object_pose(label) for label in ('bowl0','bowl1','bowl2')}
        try:
            qpre,prepose,audit=derive_trajectory_pregrasp(proposal['position'],self.rm.planner[robot.robot_name].active_joints_name,
                array(robot.entity_origin_pose),poses,self.approach_object_geometry['mesh_bbox_m'],table,self.approach_hand_geometry,self.trajectory_fk_model)
        except CandidateGeometryError as error:
            self.record('candidate_reject',candidate=identity,layer='trajectory_pregrasp_geometry',operation='derive_existing_waypoint',reason=str(error),executed=False);return None
        self.record('trajectory_pregrasp_selected',candidate=identity,original_grasp=grasp,actual_object_poses=poses,
            source_asset_sha256=case['asset_sha256'],source_hand_geometry_sha256=HAND_GEOMETRY_SHA256,source_urdf_sha256=self.approach_hand_geometry['urdf_sha256'],audit=audit)
        plan=self.joint_plan(robot,qpre,'candidate_pregrasp_joint')
        if plan['status']!='Success':
            self.record('candidate_reject',candidate=identity,layer='native_motion',operation='pregrasp_joint',reason='Fail',executed=False);return None
        q=array(plan['position'][-1]).copy()
        light_lift_probe=grasp.copy();light_lift_probe[2,3]+=.02
        light_lift=grasp.copy();light_lift[2,3]+=.04
        for stage,target in (('grasp',grasp),('light_lift_probe',light_lift_probe),('light_lift',light_lift),('transfer_above',above),('release',release),('retreat',retreat)):
            plan=self.plan(robot,target,'candidate_'+stage,q)
            if plan['status']!='Success':
                self.record('candidate_reject',candidate=identity,layer='native_motion',operation=stage,reason='Fail',executed=False);return None
            q=array(plan['position'][-1]).copy()
        return qpre,prepose

    def move_pregrasp_joint(self,robot,qpre,prepose):
        # Opening precedes this call: reread actual q, do not execute old preview blindly.
        result=self.joint_plan(robot,qpre,'approach_joint')
        if result['status']!='Success':raise RuntimeError('native_planning_rejected:approach_joint')
        self.execute(self.rm.plan_ee(0,robot.arm_name,result=result))
        self.record('actual_arrival',operation='approach_joint',target=prepose,actual=self.tool_pose(robot),actual_joint_positions=array(self.rm.get_joint(robot)[0]),
            objects={label:self.object_pose(label) for label in ('bowl0','bowl1','bowl2')})
        if np.linalg.norm(self.tool_pose(robot)[:3,3]-prepose[:3,3])>.02:raise RuntimeError('actual_tracking_position_error:approach_joint')
        self.held_check('approach_joint')

    def held_check(self, stage):
        if self.reference is None:
            return
        actual = np.linalg.inv(self.tool_pose(self.held_robot)) @ self.object_pose(self.held_label)
        delta = np.linalg.inv(self.reference) @ actual
        position = float(np.linalg.norm(delta[:3, 3]))
        angle = float(np.arccos(np.clip((np.trace(delta[:3, :3])-1)/2, -1, 1)))
        self.record('fixed_hold_audit', operation=stage, label=self.held_label,
            reference=self.reference, actual=actual, position_error=position, angle_error=angle)
        tcp_offset=np.eye(4);tcp_offset[0,3]=.145
        reference_tcp=np.linalg.inv(tcp_offset)@self.reference
        actual_tcp=np.linalg.inv(tcp_offset)@actual
        following=float(np.linalg.norm((actual_tcp@np.linalg.inv(reference_tcp))[:3,3]))
        observer=getattr(self.execute,'contact_observer',None)
        if observer is None:raise RuntimeError('measured_hold_contact_observer_missing')
        contacts=observer.measured_finger_contacts(self.held_robot.arm_name,self.held_label)
        functional_held=bool(contacts['both_finger_source_solid_contact'] and following<=.010)
        self.record('measured_hold_audit',operation=stage,label=self.held_label,
            original_rigid_position_gate_exceeded=position>.012,original_rigid_angle_gate_exceeded=angle>.20,
            original_reference_retained=self.reference,following_error_m=following,following_tolerance_m=.010,
            contact=contacts,functional_held= functional_held,
            predicate_scope='fresh bilateral source-solid contact + initial TCP material following; gap/closed-past unknown, not full teacher closure')
        if not functional_held:raise RuntimeError('measured_functional_hold_not_proven:'+stage)
        return dict(functional_held=True,following_error_m=following)

    def prove_segmented_lift(self, robot, source):
        """RoboDojo pivot-allowed proof, not the teacher root-rise algorithm.

        Same 20+20 mm moves/.2 s holds/permanent TCP reference. Mid proof needs
        positive source-origin/material response; final proof additionally needs
        positive source geometry clearance and observed table-positive -> LOST.
        Missing observation prerequisites remain unsupported/unknown.
        """
        if self.reference is None or self.held_label != source or self.held_robot is not robot:
            raise RuntimeError('segmented_lift_requires_existing_fixed_hold_reference')
        before = self.object_pose(source).copy()
        initial_tool = self.tool_pose(robot).copy()
        original_reference = self.reference.copy()
        tcp_offset=np.eye(4);tcp_offset[0,3]=.145
        material_local=np.linalg.inv(np.linalg.inv(tcp_offset)@original_reference)[:,3]
        material_before=(before@material_local)[:3]
        self.record('light_lift_proof_begin',object=source,arm=robot.arm_name,
            baseline_source='post_close_before_first_probe',before_object=before,
            before_tool=initial_tool,original_reference_retained=original_reference,
            requested_total_m=.04,segments_m=[.02,.02],hold_requested_seconds=.2,
            old_root_rise_rule='min(.05,cumulative_requested/2); audit only, not acceptance',
            fixed_TCP_material_point_object_local=material_local,
            acceptance_rule='fresh held + positive origin/material response; final source clearance and same-epoch finite table-positive -> all seen pairs LOST/no reentry; missing premise unsupported',
            dynamic_outcome_unknown=True)
        requested = 0.
        for segment, stage in enumerate(('light_lift_probe','light_lift'),1):
            segment_action_start = int(self.env.take_action_cnt[0])
            segment_before=self.object_pose(source).copy()
            segment_material_before=(segment_before@material_local)[:3]
            tool_before = self.tool_pose(robot).copy()
            target = tool_before.copy();target[2,3] += .02
            self.move(robot,target,stage)
            # Empty updates preserve the adapter's current commanded targets,
            # including gripper preload; no measured-state target reset.
            period = self.execute.interval*self.env.dt
            if not np.isfinite(period) or period <= 0.:
                raise RuntimeError('invalid_native_period_for_lift_hold')
            hold_actions = int(np.ceil(.2/period))
            hold_rows = hold_actions*self.execute.interval
            hold_count_before = int(self.env.take_action_cnt[0])
            physics_before = int(self.execute.counter())
            commanded = copy.deepcopy(self.execute.controls)
            self.record('light_lift_hold_begin',operation=stage,segment=segment,
                requested_seconds=.2,native_period_seconds=period,
                expected_native_actions=hold_actions,control_rows=hold_rows,
                commanded_targets=commanded,targets_source='unchanged_current_commanded_targets')
            self.execute([{} for _ in range(hold_rows)])
            actual_hold_actions = int(self.env.take_action_cnt[0])-hold_count_before
            physics_steps = int(self.execute.counter())-physics_before
            self.record('light_lift_hold_end',operation=stage,segment=segment,
                actual_native_actions=actual_hold_actions,actual_physics_steps=physics_steps,
                actual_duration_seconds=physics_steps*self.env.dt,
                action_period_duration_seconds=actual_hold_actions*period,
                expected_native_actions=hold_actions,requested_seconds=.2,
                original_reference_retained=self.reference)
            if actual_hold_actions != hold_actions:
                raise RuntimeError('segmented_lift_hold_native_count_mismatch')
            requested += .02
            after = self.object_pose(source).copy()
            rise = float(after[2,3]-before[2,3])
            old_minimum = min(.05,requested/2)
            material_after=(after@material_local)[:3]
            material_rise=float(material_after[2]-material_before[2])
            segment_rise=float(after[2,3]-segment_before[2,3])
            segment_material_rise=float(material_after[2]-segment_material_before[2])
            facts=dict(operation=stage,segment=segment,before_object=before,segment_before_object=segment_before,
                after_object=after,tool_before=tool_before,tool_target=target,tool_after=self.tool_pose(robot),
                cumulative_requested_m=requested,cumulative_rise_m=rise,
                segment_object_rise_m=segment_rise,segment_material_rise_m=segment_material_rise,
                fixed_TCP_material_point_object_local=material_local,material_before=material_before,
                material_after=material_after,cumulative_material_z_response_m=material_rise,
                old_minimum_rise_m=old_minimum,old_root_rule_would_pass=bool(np.isfinite(rise) and rise>=old_minimum),
                hold_native_actions=actual_hold_actions,
                segment_native_actions=int(self.env.take_action_cnt[0])-segment_action_start,
                original_reference_retained=self.reference,
                acceptance_rule=('fresh held + positive origin/material response; not a table-clearance assertion' if segment==1 else 'fresh held + positive progress + positive actual source clearance + same epoch finite positive Table report then all seen pairs explicit LOST/no reentry/no active other nonhand support'))
            try:
                checked = self.held_check(stage+'_settled')
            except Exception as error:
                self.record('light_lift_segment_result',**facts,functional_held=False,held_check_error=repr(error),accepted=False,failure_classification='held_not_proven')
                raise
            progress=bool(np.isfinite([rise,material_rise,segment_rise,segment_material_rise]).all() and min(rise,material_rise,segment_rise,segment_material_rise)>0.)
            direct=None
            if segment==2:
                direct=self.execute.contact_observer.table_lift_proof(source,after)
            geometry_departure=False
            if segment==2 and direct and direct.get('status')=='unsupported_observation_precondition':
                clearance=direct.get('geometry',{}).get('signed_source_clearance_m')
                geometry_departure=bool(clearance is not None and np.isfinite(clearance) and clearance>=.025
                    and checked and checked['functional_held'] and checked['following_error_m']<=.002
                    and min(rise,material_rise)>=.025 and after[2,2]>=np.cos(np.deg2rad(15)))
                self.record('geometric_departure_without_contact_history',source=source,signed_mesh_clearance_m=clearance,
                    accepted=geometry_departure,report_status=direct.get('status'),contact_departure_proven=False,
                    evidence='two positive lift segments, >=25mm origin/material rise and mesh-table clearance, <=2mm held follow error, <=15deg tilt')
            accepted=bool(checked and checked['functional_held'] and progress and (segment==1 or direct['release_proven'] or geometry_departure))
            classification=('positive_progress_not_proven' if not progress else (None if accepted else ('unsupported_observation_precondition' if direct and direct['status'] in ('unknown','unsupported_observation_precondition') else 'direct_table_departure_not_proven')))
            self.record('light_lift_segment_result',**facts,functional_held=bool(checked and checked['functional_held']),
                following_error_m=None if checked is None else checked['following_error_m'],positive_progress=progress,
                direct_table_departure=direct,accepted=accepted,failure_classification=classification)
            if not accepted:
                raise RuntimeError('segmented_lift_evidence_not_proven:'+str(classification)+':'+stage)

    def move(self, robot, target, stage):
        result = self.plan(robot, target, stage)
        if result.get('status') != 'Success':
            raise RuntimeError('native_planning_rejected:'+stage)
        controls = self.rm.plan_ee(0, robot.arm_name, result=result)
        if stage in ('transfer_above','measured_align_above') and self.reference is not None:
            controls, timing = stretch_native_polyline(controls, self.execute.controls,
                self.execute.interval, factor=HELD_TRANSPORT_TIME_FACTOR)
            period = self.execute.interval*self.env.dt
            self.record('held_transport_timing', operation=stage, **timing,
                native_period_seconds=period,
                predicted_source_seconds=timing['source_native_actions']*period,
                predicted_retimed_seconds=timing['retimed_native_actions']*period,
                native_budget_remaining=int(self.env.step_lim-self.env.take_action_cnt[0]),
                original_action_cap=int(self.env.step_lim),
                hypothesis='time1 original native-endpoint cadence; no artificial time stretch; dynamic hold and full three-transfer completion unverified')
        self.execute(controls)
        self.record('actual_arrival', operation=stage, target=target, actual=self.tool_pose(robot),
            objects={label: self.object_pose(label) for label in ('bowl0', 'bowl1', 'bowl2')})
        if np.linalg.norm(self.tool_pose(robot)[:3, 3]-target[:3, 3]) > .02:
            raise RuntimeError('actual_tracking_position_error:'+stage)
        self.held_check(stage)

    def grip(self, robot, opened):
        self.execute(self.rm.plan_endeffector_joint(0, robot.arm_name,
            target_val=float(opened), control_step_num=100))
        self.record('gripper_command_result', arm=robot.arm_name, opened=opened,
            actual=self.rm.get_end_effector_real_val(robot)[0])

    def candidates(self, source, support, table_destination=None):
        source_pose = self.object_pose(source)
        support_pose = self.object_pose(support) if table_destination is None else np.asarray(table_destination).copy()
        destination = support_pose.copy()
        # Keep v001/v002 release center delta; the only scientific change is
        # source-mesh normal-aligned grasp R. Tilted opening/exit has no
        # inherited vertical fingertip-clearance guarantee. Mesh != contact proof.
        if table_destination is None:destination[2, 3] += .022
        case = self.env.bowls_case_selection
        layout_path = Path(self.env.seed_manager.seed_info[case['layout_index']]['scene_layout'])
        table = json.loads(layout_path.read_bytes())['Table']
        object_poses = {label:self.object_pose(label) for label in ('bowl0','bowl1','bowl2')}
        object_poses[source] = source_pose
        if support is not None:object_poses[support] = support_pose
        self.approach_geometry_audits = {}
        candidates = []
        ranking = {}
        normal_scores, normal_audits = {}, {}
        # Evaluate once per source rim in object-local coordinates. Reusing this
        # scalar prevents world/arm/jaw roundoff from manufacturing quality ties.
        for index, theta in enumerate((0., np.pi/2, np.pi, 3*np.pi/2)):
            profile = self.rim_profiles['profiles'][index]
            radial = np.array([np.cos(theta),np.sin(theta),0.])
            local_rotation = wall_aligned_rotation(profile['outer']['normal_local_unit'],
                profile['inner']['normal_local_unit'],radial,np.eye(3))
            quality = source_pair_normal_redirection(profile['inner']['normal_local_unit'],
                profile['outer']['normal_local_unit'],local_rotation[:,1])
            value = quality['source_pair_normal_redirection_proxy']
            normal_scores[index] = value
            # Same nonfinite audit convention as native diagnostic encode();
            # the internal +inf remains a soft last-ranked value, never a gate.
            if not np.isfinite(value):
                quality['source_pair_normal_redirection_proxy'] = {'nonfinite':str(value)}
            normal_audits[index] = dict(**quality,
                source_pair_closing_axis_local_unit=local_rotation[:,1],
                source_pair_samples={side:{key:copy.deepcopy(value) for key,value in profile[side].items()
                    if key in ('normal_local_unit','point_local_m','face','source_face','triangle_index','vertex_indices')}
                    for side in ('inner','outer')},
                source_pair_asset_sha256=self.rim_profiles['asset_sha256'],
                physical_capacity_unknown=True,
                source_pair_scope='2 source samples at nominal profile; no actual patch/COM/force/cooked/teacher fullscore')
        for robot in self.rm.robot_list:
            if robot.type != 'target':
                continue
            for index, theta in enumerate((0., np.pi/2, np.pi, 3*np.pi/2)):
                radial = np.array([np.cos(theta), np.sin(theta), 0.])
                profile = self.rim_profiles['profiles'][index]
                if profile['rim'] != index or not np.isclose(profile['theta_rad'], theta):
                    raise RuntimeError('rim normal cache azimuth mismatch')
                rotation = wall_aligned_rotation(profile['outer']['normal_local_unit'],
                    profile['inner']['normal_local_unit'], radial, source_pose[:3, :3])
                if self.geometry_model_id == 10:
                    point = source_pose[:3, :3] @ np.r_[radial[:2]*.05769, .020] + source_pose[:3, 3]
                else:
                    point = source_pose[:3, :3] @ np.asarray(profile['grip_local_m']) + source_pose[:3, 3]
                cost = np.linalg.norm(point[:2]-np.asarray(robot.entity_origin_pose)[:2])
                cost += np.linalg.norm(destination[:2, 3]-np.asarray(robot.entity_origin_pose)[:2])
                for jaw_assignment in (0, 1):
                    # Same approach x and contact point, opposite physical
                    # finger assignment. Not assumed collision-equivalent.
                    jaw_rotation = rotation if jaw_assignment == 0 else rotation @ np.diag([1.,-1.,-1.])
                    wrist = np.eye(4)
                    wrist[:3, :3] = jaw_rotation
                    wrist[:3, 3] = point-jaw_rotation[:,0]*float(robot.gripper_bias)
                    predicted = np.linalg.inv(wrist) @ source_pose
                    release = destination @ np.linalg.inv(predicted)
                    approach, above, retreat = wrist.copy(), release.copy(), release.copy()
                    identity = robot.arm_name+':rim'+str(index)+':jaw'+str(jaw_assignment)
                    # Pregrasp is derived only after this candidate's live native grasp proposal.
                    self.approach_geometry_audits[identity] = dict(status='pending_live_native_trajectory')
                    above[2, 3] += .10
                    retreat[2, 3] += .10
                    ranking[(robot.arm_name,index,jaw_assignment)] = transport_axis_proxy(
                        source_pose[:3,3], point, jaw_rotation[:,1], support_pose[:3,3])
                    candidates.append((float(cost), robot, index, wrist, approach, above, release, retreat, jaw_assignment))
        ordered = sorted(candidates, key=lambda item: (
            normal_scores[item[2]],
            ranking[(item[1].arm_name,item[2],item[8])]['primary_axis_moment_arm_m'],
            item[0], item[1].arm_name, item[2], item[8]))
        family=getattr(self.env,'bowls_forehand_jaw_by_arm',None)
        if family:
            ordered=[item for item in ordered if item[8]==family[item[1].arm_name]]
            self.record('user_mirrored_forehand_family',geometry_model=self.geometry_model_id,jaw_by_arm=family,proper_mirror_rule='world Mx times left rotation times local My; target mesh normals retained',native_mirror_equivalence_pending=True)
        for rank, item in enumerate(ordered):
            cost, robot, index = item[:3]
            jaw_assignment = item[8]
            self.record('candidate_rank', rank=rank,
                candidate=robot.arm_name+':rim'+str(index)+':jaw'+str(jaw_assignment),
                jaw_assignment=jaw_assignment, generated_candidate_count=len(ordered),
                finite_candidate_limit=16, independent_preview_required=True,
                object=source, support=support, original_shoulder_cost=cost,
                sort_key_order=['source_pair_normal_redirection_proxy','primary_axis_moment_arm_m','original_shoulder_cost','arm_name','index','jaw_assignment'],
                **normal_audits[index],
                **ranking[(robot.arm_name,index,jaw_assignment)])
        return ordered

    def transfer(self, source, support):
        self.active_transfer = dict(source=source, support=support, depth=0.)
        selected = None
        for cost, robot, index, grasp, approach, above, release, retreat, jaw_assignment in self.candidates(source, support):
            identity = robot.arm_name+':rim'+str(index)+':jaw'+str(jaw_assignment)
            if self.transfer_index == 1 and source == 'bowl2' and identity == 'left_arm:rim2:jaw0':
                self.record('reject_prior_unproven_lift_candidate', candidate=identity, source=source, source_attempt_step=347)
                continue
            self.record('candidate', candidate=identity, jaw_assignment=jaw_assignment, finite_candidate_limit=16, source=('CPU mesh single rim radial section z20mm' if self.geometry_model_id == 10 else ('CPU model1 source mesh top_minus_005 actual midpoint' if self.geometry_model_id == 1 else ('CPU model'+str(self.geometry_model_id)+' source mesh top_minus_005 actual midpoint'))),
                object=source, support=support, rank_cost=cost, grasp=grasp,
                predicted_release=release, fingertip_support_rim_margin_m=None,
                clearance_note=('normal-aligned tilt invalidates former vertical 4.43mm bound' if self.geometry_model_id == 10 else ('model1 source mesh only; open/retreat clearance at shared 22mm policy is unknown' if self.geometry_model_id == 1 else ('model'+str(self.geometry_model_id)+' source mesh only; open/retreat clearance at shared 22mm policy is unknown'))),
                rim_geometry_asset_sha256=self.rim_profiles['asset_sha256'],
                rim_normal_profile=self.rim_profiles['profiles'][index],
                platform_gap='planner world contains table only; no full held-object/other-arm model')
            derived=self.preview_trajectory_candidate(robot,grasp,above,release,retreat,identity)
            if derived is None:continue
            qpre,approach=derived
            selected=(robot,grasp,approach,qpre)
            self.record('candidate_accept',candidate=identity,jaw_assignment=jaw_assignment,finite_preview_call_limit=128,
                validated='live grasp proposal -> existing waypoint -> native joint connection -> grasp/light_lift_probe/light_lift/transfer_above/release/retreat; planning only')
            break
        if selected is None:
            raise RuntimeError('finite_rim_candidate_budget_exhausted')
        robot, grasp, approach, qpre = selected
        initial = self.object_pose(source)
        self.active_transfer.update(selected_arm=robot.arm_name, original_object_pose=initial.copy())
        self.grip(robot, True)
        self.move_pregrasp_joint(robot,qpre,approach)
        self.move(robot, grasp, 'grasp_descent')
        self.grip(robot, False)
        self.reference = np.linalg.inv(self.tool_pose(robot)) @ self.object_pose(source)
        self.held_label, self.held_robot = source, robot
        self.record('fixed_grasp_reference', reference=self.reference, label=source)
        self.prove_segmented_lift(robot, source)
        destination = self.object_pose(support).copy(); destination[2, 3] += .022
        release = destination @ np.linalg.inv(self.reference)
        above = release.copy(); above[2, 3] += .10
        self.move(robot, above, 'transfer_above')
        bounded_release=live_candidate(self,robot,source,support)
        self.record('bounded_gravity_release_candidate',object=source,support=support,**bounded_release)
        use_bounded_release=bool(bounded_release['accepted'])
        if use_bounded_release:
            # Recheck real fresh held facts immediately before opening; no new wait/step.
            held=self.held_check('bounded_gravity_release_preopen')
            if not held or not held['functional_held']:raise RuntimeError('bounded_release_preopen_hold_not_proven')
            release=self.tool_pose(robot).copy()
            self.record('bounded_gravity_release_preopen',object=source,support=support,actual_wrist=release,actual_source=self.object_pose(source),actual_support=self.object_pose(support),original_reference_retained=self.reference,source_velocity=bounded_release.get('source_velocity'),max_drop_policy_m=.15,strict_alignment_skipped=True,actual_predicate='current source entry/open/withdrawal geometry and immediately fresh held; released dynamics unknown')
        else:
            # One bounded measured attachment alignment; permanent audit reference stays fixed.
            measured_attachment=np.linalg.inv(self.tool_pose(robot))@self.object_pose(source)
            release=destination@np.linalg.inv(measured_attachment)
            aligned_above=release.copy();aligned_above[2,3]+=.10
            self.record('measured_attachment_alignment',measured_attachment=measured_attachment,
                original_reference=self.reference,release=release,above=aligned_above,bounded_alignment_count=1)
            self.move(robot,aligned_above,'measured_align_above')
            measured_attachment=np.linalg.inv(self.tool_pose(robot))@self.object_pose(source)
            release=destination@np.linalg.inv(measured_attachment)
            self.record('measured_attachment_descent',measured_attachment=measured_attachment,
                original_reference=self.reference,release=release,bounded_descent_count=1)
            self.move(robot, release, 'near_contact_release_pose')
            self.record('release_geometry', object=source, support=support,
                actual_center_delta=self.object_pose(source)[2, 3]-self.object_pose(support)[2, 3],
                nominal_center_delta=.022, nominal_mesh_min_delta=(.00853 if self.geometry_model_id == 10 else None),
                rationale=('fingertip rim clearance before opening then natural settling; not success tolerance' if self.geometry_model_id == 10 else ('shared 22mm policy unchanged; model1 mesh minimum and open/retreat clearance unverified' if self.geometry_model_id == 1 else ('shared 22mm policy unchanged; model'+str(self.geometry_model_id)+' mesh minimum and open/retreat clearance unverified'))))
        self.grip(robot, True)
        self.reference = None
        if not use_bounded_release:
            retreat = release.copy(); retreat[2, 3] += .10
            self.move(robot, retreat, 'vertical_open_retreat')
        self.finish_released_transfer(robot,source,support,bounded_release=use_bounded_release)

    def finish_released_transfer(self,robot,source,support,bounded_release=False):
        """One shared post-open finish for normal and exact-source129 diagnostics."""
        if bounded_release and self.reference is not None:
            raise RuntimeError('released_finish_requires_reference_none')
        self.execute([{} for _ in range(self.execute.interval*25)])
        self.record('settled_objects', objects={label: self.object_pose(label)
            for label in ('bowl0', 'bowl1', 'bowl2')})
        a, b = self.object_pose(source), self.object_pose(support)
        if np.linalg.norm(a[:2, 3]-b[:2, 3]) > .04 or a[2, 3] <= b[2, 3]:
            raise RuntimeError('visible_placement_alignment_failed')
        if bounded_release:
            evidence=released_hand_evidence(self,robot,source)
            self.record('released_empty_hand_evidence',object=source,support=support,**evidence)
            if not evidence['accepted']:raise RuntimeError('released_empty_hand_separation_not_proven')
            self.record('released_policy_hold_cleared',previous_held_label=self.held_label,previous_held_arm=getattr(self.held_robot,'arm_name',None),reference_is_none=self.reference is None)
            self.held_label=None;self.held_robot=None
        self.empty_arm_clearance(robot,official_home_acceptance=bounded_release)

    def empty_arm_clearance(self, robot, official_home_acceptance=False):
        """Clear the released hand after withdrawal and verified placement.

        Home is the actual original-reset state, not a seed/side target.
        Native table/self collision planning is retained; dynamic-other-arm
        and stack collision coverage is still not claimed.
        """
        if self.reference is not None:
            raise RuntimeError('empty_arm_clearance_requires_no_hold_reference')
        def state():
            joints = array(self.rm.get_joint(robot)[0]).copy()
            tool = self.tool_pose(robot)
            opening = array(self.rm.get_end_effector_real_val(robot)[0])
            lo, hi = robot.gripper_scale
            if hi <= lo:
                raise ValueError('invalid gripper scale')
            ratio = float((np.mean(opening)-lo)/(hi-lo))
            return dict(arm=robot.arm_name, actual_joints=joints, actual_tool=tool,
                home_joints=self.home[robot.arm_name], home_tool=self.home_tool[robot.arm_name],
                joint_error_max_rad=float(np.max(np.abs(joints-self.home[robot.arm_name]))),
                tool_position_error_m=float(np.linalg.norm(tool[:3,3]-self.home_tool[robot.arm_name][:3,3])),
                actual_gripper=opening, physical_open_ratio=ratio,
                reference_is_none=self.reference is None,
                other_arms={r.arm_name:dict(joints=self.rm.get_joint(r)[0],tool=self.tool_pose(r))
                    for r in self.rm.robot_list if r is not robot},
                objects={label:self.object_pose(label) for label in ('bowl0','bowl1','bowl2')})
        initial = state()
        self.record('empty_arm_clearance_begin', **initial,
            position_tolerance_m=.02, joint_ready_tolerance_rad=.05,
            home_acceptance_mode=('original_official_single_arm_home' if official_home_acceptance else 'legacy_20mm_0.05rad_tracking'),
            tolerance_source='existing motion position gate; Table1000 base.py READY_TOLERANCE',
            planning_limit='table/self collision only; full dynamic arm/stack clearance unverified')
        if initial['physical_open_ratio'] < .8:
            raise RuntimeError('empty_arm_clearance_requires_physically_open_gripper')
        result = self.rm.planner[robot.robot_name].plan_joint(
            self.rm.get_joint(robot)[0], self.home[robot.arm_name])
        if result.get('status') != 'Success':
            self.record('empty_arm_clearance_plan_reject', arm=robot.arm_name,
                reason=result.get('status'), physical_reachability_unknown=True)
            raise RuntimeError('empty_arm_clearance_plan_rejected')
        predicted = int(np.ceil(len(result['position'])/self.execute.interval))
        self.record('empty_arm_clearance_plan', arm=robot.arm_name,
            expected_native_actions=predicted, native_period_seconds=self.execute.interval*self.env.dt,
            native_budget_remaining=int(self.env.step_lim-self.env.take_action_cnt[0]),
            held_transport_timescale_applied=False)
        interrupted = False
        try:
            self.execute(self.rm.plan_ee(0, robot.arm_name, result=result))
        except BaseException:
            interrupted = True
            raise
        finally:
            # NativeEpisodeEnd can occur as the arm returns. Keep that official
            # outcome, while saving actual clearance evidence before unwinding.
            try:
                final = state()
                check = self.env.reward_manager.is_robot_back_to_origin(robot.arm_name)
                official_home = self.env.reward_manager.call_func_parser(check,0)
                self.record('empty_arm_clearance_end', **final,
                    native_ended=bool(self.env.end_flag[0]), native_success=bool(self.env.success[0]),
                    execution_interrupted=interrupted, official_single_arm_home=float(official_home),
                    home_acceptance_mode=('original_official_single_arm_home' if official_home_acceptance else 'legacy_20mm_0.05rad_tracking'),
                    actual_arrival=(final['tool_position_error_m'] <= .02 and final['joint_error_max_rad'] <= .05))
            except Exception as error:
                self.execute.log('empty_arm_clearance_audit_error', error=repr(error))
                if not interrupted:
                    raise
        if final['physical_open_ratio'] < .8:
            raise RuntimeError('empty_arm_clearance_gripper_closed')
        if official_home_acceptance:
            if not float(official_home)>1-1e-3:
                raise RuntimeError('empty_arm_clearance_official_home_not_satisfied')
        elif final['tool_position_error_m'] > .02 or final['joint_error_max_rad'] > .05:
            raise RuntimeError('empty_arm_clearance_actual_arrival_failed')

    def return_home(self):
        for robot in self.rm.robot_list:
            if robot.type != 'target':
                continue
            self.grip(robot, True)
            result = self.rm.planner[robot.robot_name].plan_joint(
                self.rm.get_joint(robot)[0], self.home[robot.arm_name])
            if result.get('status') != 'Success':
                raise RuntimeError('native_return_home_plan_rejected')
            self.execute(self.rm.plan_ee(0, robot.arm_name, result=result))
        self.execute([{} for _ in range(self.execute.interval*25)])


    def transfer_to_table(self, source, destination, layout, geometry):
        support=None
        self.active_transfer = dict(source=source,support=None,depth=0.,destination_kind='table',destination=destination.copy())
        selected = None
        for cost, robot, index, grasp, approach, above, release, retreat, jaw_assignment in self.candidates(source, support, table_destination=destination):
            identity = robot.arm_name+':rim'+str(index)+':jaw'+str(jaw_assignment)
            self.record('candidate', candidate=identity, jaw_assignment=jaw_assignment, finite_candidate_limit=16, source=('CPU mesh single rim radial section z20mm' if self.geometry_model_id == 10 else ('CPU model1 source mesh top_minus_005 actual midpoint' if self.geometry_model_id == 1 else ('CPU model'+str(self.geometry_model_id)+' source mesh top_minus_005 actual midpoint'))),
                object=source, support=support, rank_cost=cost, grasp=grasp,
                predicted_release=release, fingertip_support_rim_margin_m=None,
                clearance_note=('normal-aligned tilt invalidates former vertical 4.43mm bound' if self.geometry_model_id == 10 else ('model1 source mesh only; open/retreat clearance at shared 22mm policy is unknown' if self.geometry_model_id == 1 else ('model'+str(self.geometry_model_id)+' source mesh only; open/retreat clearance at shared 22mm policy is unknown'))),
                rim_geometry_asset_sha256=self.rim_profiles['asset_sha256'],
                rim_normal_profile=self.rim_profiles['profiles'][index],
                platform_gap='planner world contains table only; no full held-object/other-arm model')
            derived=self.preview_trajectory_candidate(robot,grasp,above,release,retreat,identity)
            if derived is None:continue
            qpre,approach=derived
            selected=(robot,grasp,approach,qpre)
            self.record('candidate_accept',candidate=identity,jaw_assignment=jaw_assignment,finite_preview_call_limit=128,
                validated='live grasp proposal -> existing waypoint -> native joint connection -> grasp/light_lift_probe/light_lift/transfer_above/release/retreat; planning only')
            break
        if selected is None:
            raise RuntimeError('finite_rim_candidate_budget_exhausted')
        robot, grasp, approach, qpre = selected
        initial = self.object_pose(source)
        self.active_transfer.update(selected_arm=robot.arm_name, original_object_pose=initial.copy())
        self.grip(robot, True)
        self.move_pregrasp_joint(robot,qpre,approach)
        self.move(robot, grasp, 'grasp_descent')
        self.grip(robot, False)
        self.reference = np.linalg.inv(self.tool_pose(robot)) @ self.object_pose(source)
        self.held_label, self.held_robot = source, robot
        self.record('fixed_grasp_reference', reference=self.reference, label=source)
        self.prove_segmented_lift(robot, source)
        release = destination @ np.linalg.inv(self.reference)
        above = release.copy(); above[2, 3] += .10
        self.move(robot, above, 'transfer_above')
        # One bounded measured attachment alignment; permanent audit reference stays fixed.
        measured_attachment=np.linalg.inv(self.tool_pose(robot))@self.object_pose(source)
        release=destination@np.linalg.inv(measured_attachment)
        aligned_above=release.copy();aligned_above[2,3]+=.10
        self.record('measured_attachment_alignment',measured_attachment=measured_attachment,
            original_reference=self.reference,release=release,above=aligned_above,bounded_alignment_count=1)
        self.move(robot,aligned_above,'measured_align_above')
        measured_attachment=np.linalg.inv(self.tool_pose(robot))@self.object_pose(source)
        release=destination@np.linalg.inv(measured_attachment)
        self.record('measured_attachment_descent',measured_attachment=measured_attachment,
            original_reference=self.reference,release=release,bounded_descent_count=1)
        self.move(robot, release, 'near_contact_release_pose')
        self.record('table_release_geometry',object=source,destination=destination,actual_pose=self.object_pose(source),table_target_preserves_original_R_z=True)
        self.grip(robot, True)
        self.reference = None
        self.held_label = self.held_robot = None
        retreat = release.copy(); retreat[2, 3] += .10
        self.move(robot, retreat, 'vertical_open_retreat')
        self.execute([{} for _ in range(self.execute.interval*25)])
        self.record('settled_objects', objects={label: self.object_pose(label)
            for label in ('bowl0', 'bowl1', 'bowl2')})
        settled=self.observe_table_placement(source,destination,layout,geometry,robot,'after_settle')
        if not settled['table_placement_geometry_verified']:raise RuntimeError('table_placement_geometry_failed_after_settle')
        self.empty_arm_clearance(robot)
        final=self.observe_table_placement(source,destination,layout,geometry,robot,'after_emptyhome')
        if not final['table_placement_geometry_verified']:raise RuntimeError('table_placement_geometry_failed_after_emptyhome')
        return {'after_settle':settled,'after_emptyhome':final,'table_placement_geometry_verified':True,'emptyhome_actual_arrival':True}

    def observe_table_placement(self,source,destination,layout,geometry,robot,phase):
        from relocation_geometry import body_screen,table_geometry_audit
        poses={label:self.object_pose(label) for label in ('bowl0','bowl1','bowl2')}
        actual=poses[source];screen=body_screen(source,actual,poses,layout,geometry)
        audit=table_geometry_audit(actual,destination,screen,geometry)
        instance=self.lm.get_instance_name(0,source);obj=self.lm.get_scene_object(0,instance)
        velocity=dict(linear=array(obj.get_linear_velocity()),angular=array(obj.get_angular_velocity()),velocity_gate_applied=False)
        opening=array(self.rm.get_end_effector_real_val(robot)[0]);lo,hi=robot.gripper_scale
        ratio=float((np.mean(opening)-lo)/(hi-lo))
        observer=getattr(self.execute,'contact_observer',None)
        contacts=observer.measured_finger_contacts(robot.arm_name,source) if observer is not None else {'status':'observer_missing_contact_unknown'}
        audit.update(phase=phase,object=source,actual_pose=actual,destination=destination,velocity=velocity,
            reference_is_none=self.reference is None,held_label=self.held_label,held_arm=getattr(self.held_robot,'arm_name',None),physical_open_ratio=ratio,source_finger_contacts=contacts,
            nonholding_evidence_scope='open gripper/reference cleared/retreat and home when available; missing contact is not proof of no contact')
        self.record('table_placement_geometry_audit',**audit)
        if self.reference is not None or ratio<.8:raise RuntimeError('table_release_reference_or_open_gate_failed')
        if self.held_label is not None or self.held_robot is not None:raise RuntimeError('table_policy_hold_state_not_cleared')
        return audit
