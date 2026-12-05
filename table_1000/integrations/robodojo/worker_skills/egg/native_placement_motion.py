"""Native counted transit and descent binding for shared place_chain backends.

Current geometry/held evidence is supplied by the live native scene owner.

Release and revolute skills remain separate; this cannot certify a full task.

"""

import numpy as np

from held_transit import plan_held_transit

from held_descent import plan_lowering

from native_lowering import native_lowering_callbacks

from native_held_execution import execute_planned_held_path

from native_actions import read_measured_commands

from rigid_transfer import matrix



class NativePlacementMotion:

    def __init__(self,*,executor,robot,planner,robot_checker,pair_query,

                 bindings,scene_is_current,read_held_poses,reference,record,label):

        if label not in ('target0','target1','target2','target3'):raise ValueError('original placement egg label required')

        self.label=label

        self.executor=executor;self.robot=robot;self.planner=planner

        self.robot_checker=robot_checker;self.pair_query=pair_query

        self.bindings=bindings;self.scene_is_current=scene_is_current

        self.read_held_poses=read_held_poses;self.reference=reference;self.record=record

    def _held(self):

        held=self.read_held_poses()

        if held.get('label')!=self.label:raise RuntimeError('original placement egg changed')

        if held.get('grasp_verified') is not True:raise RuntimeError('native current hold not verified')

        return held

    def _joints(self):

        return read_measured_commands(self.executor.env.robot_manager)[0][self.robot.arm_name]

    def _dispatch(self,positions):

        result=execute_planned_held_path(self.executor,self.robot.arm_name,positions,

            bindings=self.bindings,scene_is_current=self.scene_is_current,

            reference_wrist_to_object=self.reference,read_held_poses=self.read_held_poses,

            record=self.record,label=self.label)

        # Placement still owes lowering/release/retreat. A native early end

        # cannot be treated as arrival, even when its last pose is nearby.

        if not isinstance(result,dict) or result.get('path_complete') is not True:

            raise RuntimeError('native placement path did not finish')

        terminal=result.get('native_terminal')

        if terminal is not None or self.executor.terminal()['ended']:

            raise RuntimeError('native episode ended before placement chain completed')

        return result

    def move_to_above(self,proposal):

        held=self._held()

        planned=plan_held_transit(planner=self.planner,start_joint=self._joints(),

            wrist_target_world=proposal['above_wrist_world'],

            robot_origin_pose=self.robot.entity_origin_pose,

            wrist_pose=held['wrist_pose'],object_pose=held['object_pose'],

            reference_wrist_to_object=self.reference,grasp_verified=True,

            geometry_verified=all(b.get('complete_collision_coverage_verified') is True for b in self.bindings) and bool(self.bindings),

            scene_is_current=self.scene_is_current,pair_query=self.pair_query)

        return self._dispatch(planned['plan']['position'])

    def plan_current_lowering(self,label,proposal,held,*,consume_static_ik):

        if label!=self.label:raise RuntimeError('lowering original egg mismatch')

        from place_chain import verify_placement_binding

        current=self._held()

        from rigid_transfer import grasp_relative

        verify_placement_binding(proposal,dict(measured_wrist_to_object=grasp_relative(current['wrist_pose'],current['object_pose'])))

        held=current;start=self._joints()

        solve,forward=native_lowering_callbacks(self.planner,self.robot_checker,

            robot_origin_pose=self.robot.entity_origin_pose,measured_joints=start,

            measured_wrist_world=matrix(held['wrist_pose']),consume_static_ik=consume_static_ik)

        planned=plan_lowering(start_joint=start,

            release_wrist_world=proposal['release_wrist_world'],solve_pose=solve,

            forward_pose=forward,pair_query=self.pair_query,

            scene_is_current=self.scene_is_current,grasp_verified=True,

            geometry_verified=all(b.get('complete_collision_coverage_verified') is True for b in self.bindings) and bool(self.bindings))

        from copy import deepcopy

        planned['native_binding']=dict(label=self.label,reference=deepcopy(self.reference),

            proposal=deepcopy(proposal),accepted_action_count=int(self.executor.env.take_action_cnt[0]))

        self.record(dict(event='native_lowering_planned',validation=planned['validation'],cartesian_checks=planned['cartesian_checks']))

        return planned



    def execute_checked_lowering(self,label,planned):

        if label!=self.label or planned.get('validation',{}).get('passed') is not True:

            raise RuntimeError('validated original egg lowering required')

        from place_chain import verify_placement_binding

        from rigid_transfer import grasp_relative,rigid_matrix

        binding=planned.get('native_binding',{})

        if binding.get('label')!=self.label or binding.get('accepted_action_count')!=int(self.executor.env.take_action_cnt[0]):

            raise RuntimeError('lowering plan was invalidated by intervening action')

        if not np.allclose(rigid_matrix(binding['reference']),rigid_matrix(self.reference),atol=1e-8,rtol=0):

            raise RuntimeError('lowering payload reference changed')

        held=self._held()

        verify_placement_binding(binding['proposal'],dict(measured_wrist_to_object=grasp_relative(held['wrist_pose'],held['object_pose'])))

        if self.scene_is_current() is not True:raise RuntimeError('lowering scene stale before dispatch')

        return self._dispatch(planned['position'])



    def select_reachable_placement(self,label,canonical_holder,wells,*,max_candidates,

                                   consume_static_ik):

        """Read current native meshes, then bounded release/above IK screening.



        consume_static_ik must durably debit the frozen job's pre-call budget.

        No physical attempt or candidate selection by execution occurs here.

        """

        from held_placement import observe_native_placement_targets

        from placement_screening import seating_axis_orientations,screen_placements,table1000_placement_subset

        from holder_frame import observe_native_holder_frame

        from native_lowering import pose_vector

        from rigid_transfer import grasp_relative

        if type(max_candidates) is not int or not 1<=max_candidates<=200:

            raise ValueError('finite Table1000 placement screen required')

        if not callable(consume_static_ik):raise TypeError('pre-call IK accounting required')

        if label!=self.label:raise RuntimeError('placement candidate original label mismatch')

        held=self._held()

        holder=observe_native_holder_frame(self.executor.env,canonical_holder)

        orientations=seating_axis_orientations(matrix(holder['holder_pose']),matrix(held['object_pose']))

        current=observe_native_placement_targets(self.executor.env,self.robot,label,

            canonical_holder,wells,orientations,self.reference,grasp_verified=True)

        def solve(start,target):

            if self.scene_is_current() is not True:raise RuntimeError('scene changed before placement IK')

            consume_static_ik()

            from ik_diagnostics import solve_with_diagnostics

            answer=solve_with_diagnostics(self.planner,start,pose_vector(target).tolist(),

                self.robot.entity_origin_pose,record=self.record)

            self.record(dict(event='native_placement_ik',label=label,status=answer.get('status')))

            if answer.get('status')!='Success':return None

            if list(answer['joint_names'])!=list(self.planner.active_joints_name):

                raise RuntimeError('placement IK joint ordering differs from native arm')

            return answer['joint_value']

        options=table1000_placement_subset(current["candidates"])
        screened=screen_placements(options,

            measured_wrist_to_object=grasp_relative(held['wrist_pose'],held['object_pose']),

            solve_ik=solve,start_joint=self._joints(),max_candidates=max_candidates,max_reached=3)

        self.record(dict(event='native_placement_screen',label=label,

            holder_frame=current['holder_frame'],screened=screened,required_reached=3,
            sampled_placement_count=len(options)))

        if self.scene_is_current() is not True:raise RuntimeError('scene changed during placement screen')

        if len(screened['reached'])<3:raise RuntimeError('fewer than3 current release-and-above reachable placements')

        return screened['reached'][0]



    def observe_held_target(self,label,target):

        from rigid_transfer import rigid_matrix,grasp_drift

        held=self._held()

        if held.get('label')!=label:raise RuntimeError('held observation original label mismatch')

        desired=rigid_matrix(target);actual=matrix(held['wrist_pose'])

        drift=grasp_drift(self.reference,held['wrist_pose'],held['object_pose'])

        position_error=float(np.linalg.norm(desired[:3,3]-actual[:3,3]))

        rotation_error=float(np.arccos(np.clip((np.trace(desired[:3,:3].T@actual[:3,:3])-1)/2,-1,1)))

        verified=position_error<=.002 and rotation_error<=.002 and drift['translation_m']<=.01 and drift['rotation_rad']<=.26

        result=dict(held_target_verified=bool(verified),label=label,position_error_m=position_error,

                    rotation_error_rad=rotation_error,grasp_drift=drift)

        self.record(dict(event='native_held_target_observed',**result))

        return result





class NativePlaceChainBackend:

    """Concrete shared chain wiring around native motion and verified release.



    The release owner must supply native counted opening/detach/retreat and

    original egg predicates. Missing release implementation rejects construction.

    """

    def __init__(self,motion,*,canonical_holder,wells,max_candidates,

                 consume_static_ik,release_and_retreat):

        if not isinstance(motion,NativePlacementMotion):raise TypeError('native placement motion required')

        if not callable(consume_static_ik) or not callable(release_and_retreat):

            raise TypeError('finite IK accounting and verified native release implementation required')

        self.motion=motion;self.canonical_holder=canonical_holder;self.wells=wells

        self.max_candidates=max_candidates;self.consume_static_ik=consume_static_ik

        self.release=release_and_retreat

    def observe_verified_hold(self,label):

        from rigid_transfer import grasp_relative

        if label!=self.motion.label:raise RuntimeError('original placement egg mismatch')

        held=self.motion._held()

        return dict(held,measured_wrist_to_object=grasp_relative(held['wrist_pose'],held['object_pose']))

    def select_reachable_placement(self,label,held):

        return self.motion.select_reachable_placement(label,self.canonical_holder,self.wells,

            max_candidates=self.max_candidates,consume_static_ik=self.consume_static_ik)

    def move_held_to_above(self,label,proposal):

        if label!=self.motion.label:raise RuntimeError('original placement egg mismatch')

        return self.motion.move_to_above(proposal)

    def observe_held_target(self,label,target):return self.motion.observe_held_target(label,target)

    def plan_current_lowering(self,label,proposal,held):

        return self.motion.plan_current_lowering(label,proposal,held,consume_static_ik=self.consume_static_ik)

    def execute_checked_lowering(self,label,lower):return self.motion.execute_checked_lowering(label,lower)

    def release_and_retreat(self,label,proposal):

        if label!=self.motion.label:raise RuntimeError('original placement egg mismatch')

        # Rebind at the actual release boundary: allowed grasp drift is wider
        # than placement accuracy, so a still-held egg can invalidate the target.
        from place_chain import verify_placement_binding
        verify_placement_binding(proposal,self.observe_verified_hold(label))
        if self.motion.scene_is_current() is not True:raise RuntimeError('release scene stale')

        at_release=self.motion.observe_held_target(label,proposal['release_wrist_world'])

        if at_release.get('held_target_verified') is not True:

            raise RuntimeError('native release pose lost before opening')

        return self.release(label,proposal)

