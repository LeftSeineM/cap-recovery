"""One screened relocation or existing bottom, then two unchanged stack skills."""
import json
from pathlib import Path
from shared_skills import SharedSkills
from order_selector import fixed_bottom_order,validate_transfer_plan
from relocation_geometry import isolated_bottom,home_grip_target,body_screen,existing_bottom_from_single_overlap
class BowlsExpert:
    def __init__(self,env,output,deadline,execute):
        self.skills=SharedSkills(env,output,deadline,execute)
        self.skills.transfer_plan=None;self.skills.transfer_index=None;self.skills.order_selection=None
        self.skills.expert_phase='relocation';self.skills.relocation_plan=None
    def solve(self):
        s=self.skills;case=s.env.bowls_case_selection
        poses={label:s.object_pose(label) for label in ('bowl0','bowl1','bowl2')}
        bottom,isolation=isolated_bottom({k:T[:2,3].tolist() for k,T in poses.items()})
        robots=[r for r in s.rm.robot_list if r.type=='target']
        homes={r.arm_name:s.home_tool[r.arm_name] for r in robots};bias={r.arm_name:float(r.gripper_bias) for r in robots}
        destination,grips=home_grip_target(poses[bottom],homes,bias)
        layout_path=Path(s.env.seed_manager.seed_info[case['layout_index']]['scene_layout']);layout=json.loads(layout_path.read_bytes())
        geometry=json.loads(Path(__file__).with_name(case['relocation_geometry_file']).read_bytes())
        if geometry['asset_sha256']!=case['asset_sha256']:raise ValueError('relocation mesh scope mismatch')
        screen=body_screen(bottom,destination,poses,layout,geometry)
        s.relocation_plan={'bottom':bottom,'destination':destination,'original_pose':poses[bottom],'isolation_scores':isolation,'home_grip_points':grips,'target_home_tool':homes,'gripper_bias_m':bias,'reset_object_poses':poses,'body_screen':screen}
        s.record('expert_scope',scope=case,relocation=s.relocation_plan,method='one isolated bottom relocation then fixed-bottom two stacks; unchanged shared grasp/control')
        if not screen['valid']:
            reuse=existing_bottom_from_single_overlap(screen,poses,layout,geometry)
            s.record('initial_bottom_reuse_check',reuse=reuse,original_relocation=s.relocation_plan)
            if not reuse['accepted']:raise RuntimeError('unique_relocation_destination_body_screen_failed')
            original_bottom=bottom;bottom=reuse['bottom']
            s.relocation_plan.update(bottom=bottom,proposed_relocation_bottom=original_bottom,
                proposed_relocation_destination=destination,proposed_relocation_body_screen=screen,
                destination=poses[bottom],original_pose=poses[bottom],body_screen=reuse['actual_body_screen'],
                reused_existing_bottom=True,relocation_performed=False,reuse_evidence=reuse)
            arms={r.arm_name:list(r.entity_origin_pose[:2]) for r in robots}
            selection=fixed_bottom_order({k:T[:2,3].tolist() for k,T in poses.items()},arms,bottom)
            s.transfer_plan=selection['transfer_plan'];s.transfer_index=0;s.order_selection=selection
            s.expert_phase='stack'
            s.record('initial_bottom_reused',expert_phase='stack',transfer_plan=s.transfer_plan,
                transfer_index=0,relocation=s.relocation_plan,order_selection=selection,
                physical_relocation_completed=False,original_destination_attained=False)
            self.execute_remaining();return
        outcome=s.transfer_to_table(bottom,destination,layout,geometry)
        # New observations, not ideal Dtable, define all following stack targets.
        actual={label:s.object_pose(label) for label in poses}
        arms={r.arm_name:list(r.entity_origin_pose[:2]) for r in robots}
        selection=fixed_bottom_order({k:T[:2,3].tolist() for k,T in actual.items()},arms,bottom)
        s.transfer_plan=selection['transfer_plan'];s.transfer_index=0;s.order_selection=selection
        s.record('bottom_relocation_completed',table_placement_geometry_verified=outcome['table_placement_geometry_verified'],
            emptyhome_actual_arrival=outcome['emptyhome_actual_arrival'],actual_objects=actual,
            transfer_plan=s.transfer_plan,transfer_index=0,relocation_outcome=outcome,order_selection=selection)
        s.expert_phase='stack';self.execute_remaining()
    def execute_remaining(self):
        s=self.skills;plan=validate_transfer_plan(s.transfer_plan)
        if s.expert_phase!='stack' or type(s.transfer_index) is not int or s.transfer_index not in (0,1,2):raise ValueError('invalid stack continuation state')
        while s.transfer_index<len(plan):
            index=s.transfer_index;source,support=plan[index]
            s.record('expert_transfer_step',expert_phase='stack',transfer_plan=plan,transfer_index=index,source=source,support=support)
            s.transfer(source,support);s.transfer_index=index+1
        s.return_home()
    def resume_after_first(self):
        if self.skills.transfer_index!=1:raise ValueError('first-transfer checkpoint required')
        self.execute_remaining()
    def resume_saved_entry(self):
        if self.skills.expert_phase!='stack' or self.skills.transfer_index not in (0,1):raise ValueError('validated stack continuation checkpoint required')
        self.execute_remaining()

    def resume_released129(self):
        s=self.skills
        if s.expert_phase!='stack' or s.transfer_index!=0 or s.reference is not None:raise ValueError('validated released129 stack0/referenceNone required')
        plan=validate_transfer_plan(s.transfer_plan);source,support=plan[0]
        robot=next(r for r in s.rm.robot_list if r.arm_name==s.held_robot.arm_name)
        s.record('diagnostic_released129_finish',source=source,support=support,source_native_actions=129,remaining_native_actions=int(s.env.step_lim-s.env.take_action_cnt[0]),official_success_eligible=False)
        s.finish_released_transfer(robot,source,support,bounded_release=True)
        s.transfer_index=1
        self.execute_remaining()
