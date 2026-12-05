"""Task independent recording and physical joint targets -> native EvalEnv actions.
Derived from inspected execution.py/execution_native_v01.py; no toast policy dependency.
"""
import copy
import json
import time
from pathlib import Path
import numpy as np

class NativeEpisodeEnd(RuntimeError):
    pass

class NativeAdapter:
    def __init__(self, env, output, physics_counter):
        self.env, self.rm, self.out = env, env.robot_manager, Path(output)
        self.counter = physics_counter
        self.interval = int(env.obs_manager.collect_interval)
        if self.interval <= 0:
            raise ValueError('invalid native collect interval')
        self.actions = self.physics = self.frames = 0
        self.controls, self.writers = {}, {}
        self.camera_ids = None
        for robot in self.rm.robot_list:
            if robot.type != 'target':
                continue
            self.controls[self.rm.process_name(robot.arm_name)] = {
                'position': np.asarray(self.rm.get_joint(robot)[0]).tolist()}
            self.controls[self.rm.process_name(robot.gripper_name)] = {
                'position': np.asarray(self.rm.get_end_effector_real_val(robot)[0]).tolist()}

    def log(self, event, **fields):
        with (self.out/'actions.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(event=event, actions=self.actions,
                physics=self.physics, monotonic=time.monotonic(), **fields),
                default=lambda x: np.asarray(x).tolist())+'\n')

    def capture(self):
        import imageio.v2 as imageio
        self.env.render()
        images = self.env.capture_manager.step(env_ids=[0])
        seen = set()
        for camera, channels in enumerate(images):
            for name, samples in channels.items():
                if name not in ('rgb', 'rgba'):
                    continue
                frame = np.asarray(samples[0]['data'])
                if frame.ndim != 3 or frame.dtype != np.uint8:
                    raise ValueError('invalid original RGB')
                if camera not in self.writers:
                    self.writers[camera] = imageio.get_writer(str(self.out/f'camera{camera}.mp4'),
                        fps=1/(self.interval*self.env.dt), codec='libx264', macro_block_size=1)
                self.writers[camera].append_data(frame[:, :, :3])
                if self.frames == 0:
                    imageio.imwrite(self.out/f'initial_camera{camera}.png', frame[:, :, :3])
                seen.add(camera)
                break
        if len(seen) < 3 or (self.camera_ids is not None and seen != self.camera_ids):
            raise RuntimeError('at least three consistent original RGB streams required')
        self.camera_ids = seen
        self.frames += 1

    def full_native_action(self):
        action = {}
        for robot in self.rm.robot_list:
            if robot.type != 'target':
                continue
            arm, grip = map(self.rm.process_name, (robot.arm_name, robot.gripper_name))
            values = np.asarray(self.controls[arm]['position'], dtype=float)
            if not np.isfinite(values).all():
                raise ValueError('nonfinite arm target')
            action[arm] = values.tolist()
            if robot.ee_type != 'gripper':
                raise ValueError('only official gripper robots supported')
            lo, hi = robot.gripper_scale
            value = float(self.controls[grip]['position'][0])
            if not np.isfinite(value) or hi <= lo or not lo-1e-8 <= value <= hi+1e-8:
                raise ValueError('invalid physical gripper target')
            normalized = float(np.clip((value-lo)/(hi-lo), 0, 1))
            action[grip] = [normalized if robot.gripper_move['sign'] == 1 else 1-normalized]
        return action

    def __call__(self, updates):
        updates = list(updates)
        if self.frames == 0:
            raise RuntimeError('initial camera capture required before action')
        for start in range(0, len(updates), self.interval):
            if time.monotonic() >= self.deadline:
                raise TimeoutError('science wall deadline before native action')
            if self.env.end_flag[0] or self.env.take_action_cnt[0] >= self.env.step_lim:
                raise NativeEpisodeEnd('official episode already ended')
            for update in updates[start:start+self.interval]:
                if not set(update).issubset(self.controls):
                    raise ValueError('unknown native target channel')
                self.controls.update(copy.deepcopy(update))
            action = self.full_native_action()
            count, physics = int(self.env.take_action_cnt[0]), self.counter()
            self.log('before', native_action=action)
            observer = getattr(self, 'contact_observer', None)
            if observer is not None:
                observer.begin_action()
            self.env.take_action_batch([action], env_idx_list=[0])
            accepted, delta = int(self.env.take_action_cnt[0])-count, self.counter()-physics
            if accepted != 1 or delta < 0:
                raise RuntimeError('native dispatch count mismatch')
            self.actions += accepted
            self.physics += delta
            self.capture()
            self.log('after', ended=bool(self.env.end_flag[0]), success=bool(self.env.success[0]),
                actual_state=self.actual_after_state())
            if self.env.end_flag[0]:
                raise NativeEpisodeEnd('official evaluator ended')

    def actual_after_state(self):
        """Audit existing state getters only; never step/render/create a sensor."""
        started = time.perf_counter()
        row = dict(schema_version=1, source='sim_privileged_existing_getters',
            coordinate_frame='env_relative', quaternion_order='wxyz', env_idx=0,
            contact_forces=None, contact_pairs=None, contact_status='not_configured')
        try:
            before = int(self.counter())
            def frozen(value):
                if hasattr(value, 'detach'):
                    value = value.detach().cpu().numpy()
                value = np.asarray(value).copy()
                if not np.isfinite(value).all():
                    raise ValueError('nonfinite existing-state observation')
                return value.tolist()
            row['robots'] = {r.arm_name: dict(
                tool_link=getattr(r, 'ee_link_name', 'native_ee_link'),
                actual_tool_pose=frozen(self.rm.get_real_endpose(r, env_idx_list=[0], is_relative=True)[0]),
                actual_joint_positions=frozen(self.rm.get_joint(r, env_idx_list=[0])[0]),
                actual_gripper_positions=frozen(self.rm.get_end_effector_real_val(r, env_idx_list=[0])[0]))
                for r in self.rm.robot_list if r.type == 'target'}
            lm = self.env.scene_manager.layout_manager
            row['objects'] = {}
            for label in ('bowl0', 'bowl1', 'bowl2'):
                position, quaternion = lm.get_instance_pose(0, label=label, relative=True)
                row['objects'][label] = dict(position=frozen(position), quaternion=frozen(quaternion))
            row.update(status='observed', physics_step_counter_before=before,
                physics_step_counter_after=int(self.counter()),
                native_action_counter=int(self.env.take_action_cnt[0]))
            row['read_did_not_advance_physics'] = row['physics_step_counter_after'] == before
        except Exception as error:
            row.update(status='read_failed', observation_error=repr(error))
        observer = getattr(self, 'contact_observer', None)
        if observer is not None:
            try:
                row['contact_observation'] = observer.snapshot()
                row['contact_status'] = 'configured_cpu_reports; see explicit freshness'
            except Exception as error:
                row['contact_status'] = 'observer_read_failed'
                row['contact_observation_error'] = repr(error)
        row['read_seconds'] = time.perf_counter()-started
        return row

    def close(self):
        errors = []
        for camera, writer in self.writers.items():
            try:
                writer.close()
            except Exception as error:
                errors.append(dict(camera=camera, error=repr(error)))
        (self.out/'execution.json').write_text(json.dumps(dict(actions=self.actions,
            physics=self.physics, frames_per_camera=self.frames, cameras=sorted(self.writers),
            native_actions=int(self.env.take_action_cnt[0]), native_limit=int(self.env.step_lim),
            close_errors=errors, runtime_parity_verified=False), indent=2), encoding='utf8')

