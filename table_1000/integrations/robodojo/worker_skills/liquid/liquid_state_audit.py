"""Strict Liquid boundary/readback audit; no state mutation or native success writes."""
import json,numpy as np

def names(data,key):
 value=data[key]
 if isinstance(value,np.ndarray) and value.ndim==0:value=json.loads(str(value))
 return list(value)

def exact_row(data,key,step):
 steps=np.asarray(data[key])
 if steps.ndim!=1:raise ValueError(f'{key}: expected one-dimensional step identifiers')
 hits=np.flatnonzero(steps==step)
 if len(hits)!=1:raise ValueError(f'{key}: step {step} has {len(hits)} matches; exact unique match required')
 return int(hits[0])

def validate_boundary(data,step):
 rigid=exact_row(data,'step_idx',step)
 fluid=exact_row(data,'fluid_step_idx',step)
 fn=names(data,'fluid_names')
 if not fn or len(fn)!=len(set(fn)):raise ValueError('Fluid identity missing or duplicated')
 for i,name in enumerate(fn):
  key=f'fluid_{i}_particles'
  a=np.asarray(data[key])
  if a.ndim!=3 or a.shape[0]!=len(data['fluid_step_idx']) or a.shape[-1]!=3 or not a.shape[1]:
   raise ValueError(f'{key}: invalid particle data for {name}')
  if not np.isfinite(a[fluid]).all():raise ValueError(f'{key}: nonfinite particle boundary')
 return {'step':int(step),'rigid_row':rigid,'fluid_row':fluid,'fluid_names':fn,
         'fluid_velocity_recorded':all(f'fluid_{i}_velocities' in data for i in range(len(fn))),
         'reward_history_recorded':'task_reward_history' in data,
         'full_original_state_proven':False}

def compare_readback(source,step,actual,actual_step=None,tolerance=1e-5):
 s=validate_boundary(source,step);a=validate_boundary(actual,step if actual_step is None else actual_step)
 for key in ['rigid_names','fluid_names','robot_names']:
  if names(source,key)!=names(actual,key):raise ValueError(f'{key}: recorded/live identity or order differs')
 errors={}
 fields=['rigid_pos','rigid_quat','rigid_linvel','rigid_angvel','robot_arm_pos','robot_arm_vel','robot_grip_pos','robot_grip_vel']
 for key in fields+[f'fluid_{i}_particles' for i in range(len(s['fluid_names']))]:
  fluid=key.startswith('fluid_');x=np.asarray(source[key][s['fluid_row'] if fluid else s['rigid_row']],dtype=float);y=np.asarray(actual[key][a['fluid_row'] if fluid else a['rigid_row']],dtype=float)
  if x.shape!=y.shape:raise ValueError(f'{key}: source/readback shape differs')
  if not np.array_equal(np.isfinite(x),np.isfinite(y)):raise ValueError(f'{key}: finite masks differ')
  if key=='rigid_quat':delta=np.minimum(np.max(np.abs(x-y),axis=-1),np.max(np.abs(x+y),axis=-1))
  else:delta=np.abs(x-y);delta=delta[np.isfinite(x)]
  errors[key]=float(np.max(delta)) if delta.size else 0.
 return {'step':step,'max_abs_errors':errors,'tolerance':tolerance,'recorded_fields_match':all(v<=tolerance for v in errors.values()),
         'fluid_velocity_verified':False,'reward_hidden_state_verified':False,'solver_contact_continuity_verified':False,'full_original_state_proven':False,
         'interpretation':'Setter/readback of recorded fields only; not proof of next-state equivalence or native terminal success'}
