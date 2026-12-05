"""Finite geometry-only selection and body bbox/placement audit, no physics."""
import math
import numpy as np

def isolated_bottom(object_xy):
    if len(object_xy)!=3 or any(len(p)!=2 or not all(math.isfinite(float(v)) for v in p) for p in object_xy.values()):raise ValueError('three finite objectXY pairs required')
    score={s:min(math.dist(p,q) for other,q in object_xy.items() if other!=s) for s,p in object_xy.items()}
    label=min(score,key=lambda s:(-score[s],s))
    return label,score

def home_grip_target(source_pose,home_tool,gripper_bias):
    if len(home_tool)!=2 or set(home_tool)!=set(gripper_bias):raise ValueError('exact two target home tools/biases required')
    grips={a:np.asarray(T)[:3,3]+np.asarray(T)[:3,0]*float(gripper_bias[a]) for a,T in home_tool.items()}
    target=np.asarray(source_pose).copy();target[:2,3]=np.mean(list(grips.values()),axis=0)[:2]
    return target,{a:v.tolist() for a,v in grips.items()}

def quat_R(q):
    w,x,y,z=np.asarray(q,dtype=float);n=w*w+x*x+y*y+z*z
    return np.array([[1-2*(y*y+z*z)/n,2*(x*y-z*w)/n,2*(x*z+y*w)/n],[2*(x*y+z*w)/n,1-2*(x*x+z*z)/n,2*(y*z-x*w)/n],[2*(x*z-y*w)/n,2*(y*z+x*w)/n,1-2*(x*x+y*y)/n]])

def bbox(pose,local_corners):
    T=np.asarray(pose);v=np.asarray(local_corners)@T[:3,:3].T+T[:3,3];return np.array([v.min(0),v.max(0)])

def body_screen(source,target,object_poses,layout,config):
    low,high=np.asarray(config['mesh_bbox_m']);corners=[[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])];bounds=bbox(target,corners)
    table=layout['Table'];assert np.allclose(table['default_ori'],[1,0,0,0]),'table rotation outside current flat-table scope'
    center=np.asarray(table['default_pos']);size=np.asarray(table['scale']);lo=center[:2]-size[:2]/2;hi=center[:2]+size[:2]/2
    edge=np.minimum(bounds[0,:2]-lo,hi-bounds[1,:2]);others={}
    for label,T in object_poses.items():
        if label==source:continue
        b=bbox(T,corners);gap=np.maximum(b[0]-bounds[1],bounds[0]-b[1]);others[label]={'bbox':b.tolist(),'axis_gap_m':gap.tolist(),'disjoint':bool(np.any(gap>0))}
    stand=layout['Geometry']['camera_stand']
    if len(stand)!=1:raise ValueError('one camera stand expected')
    stand=stand[0];T=np.eye(4);T[:3,:3]=quat_R(stand['default_ori']);T[:3,3]=stand['default_pos'];camera=bbox(T,config['camera_local_bbox_vertices']);gap=np.maximum(camera[0]-bounds[1],bounds[0]-camera[1])
    valid=bool(np.all(edge>=0) and all(x['disjoint'] for x in others.values()) and np.any(gap>0))
    return {'valid':valid,'body_bbox':bounds.tolist(),'table_xy_edge_clearance_m':edge.tolist(),'table_nominal_top_z':float(center[2]+size[2]/2),'body_min_z_minus_nominal_top_m':float(bounds[0,2]-center[2]-size[2]/2),'other_bodies':others,'camera_bbox':camera.tolist(),'camera_axis_gap_m':gap.tolist(),'source_geometry_only':True}

def table_geometry_audit(actual,target,screen,config):
    actual=np.asarray(actual);target=np.asarray(target);checks=config['approved_checks'];xy=float(np.linalg.norm(actual[:2,3]-target[:2,3]));z=float(abs(actual[2,3]-target[2,3]));axis=actual[:3,2]/np.linalg.norm(actual[:3,2]);tilt=math.degrees(math.acos(float(np.clip(axis[2],-1,1))))
    return {'table_placement_geometry_verified':bool(xy<=checks['xy_tolerance_m'] and z<=checks['z_tolerance_m'] and tilt<=checks['bottom_up_degrees'] and screen['valid']),'xy_error_m':xy,'z_error_m':z,'up_axis_degrees':tilt,'rotation_matrix_delta_norm':float(np.linalg.norm(actual[:3,:3]-target[:3,:3])),'checks':checks,'screen':screen,'exact_rest_or_stable_contact_proven':False}


def existing_bottom_from_single_overlap(proposed_screen,object_poses,layout,config):
    """One original bottom only; no position search or changed geometry thresholds."""
    result={'accepted':False,'hypothesis':'reuse the unique original bowl overlapping the proposed relocation destination; not attainment of that destination'}
    edge=np.asarray(proposed_screen['table_xy_edge_clearance_m'],dtype=float)
    camera=np.asarray(proposed_screen['camera_axis_gap_m'],dtype=float)
    conflicts=[label for label,row in proposed_screen['other_bodies'].items() if row['disjoint'] is False]
    result['conflicting_bodies']=conflicts
    if proposed_screen['valid'] or edge.shape!=(2,) or not np.isfinite(edge).all() or not np.all(edge>=0) or camera.shape!=(3,) or not np.isfinite(camera).all() or not np.any(camera>0) or len(conflicts)!=1:
        result['reason']='not_single_other_body_overlap_with_table_and_camera_clear';return result
    bottom=conflicts[0]
    if bottom not in object_poses:raise ValueError('overlap label missing actual pose')
    actual=np.asarray(object_poses[bottom])
    if actual.shape!=(4,4) or not np.isfinite(actual).all():raise ValueError('existing bottom actual pose invalid')
    screen=body_screen(bottom,actual,object_poses,layout,config)
    audit=table_geometry_audit(actual,actual,screen,config)
    result.update(bottom=bottom,actual_pose=actual.copy(),actual_body_screen=screen,initial_geometry_audit=audit,
        actual_target_semantics='original actual bowl pose itself, not proposed relocation destination',
        relocation_performed=False,exact_rest_or_stable_contact_proven=False)
    result['accepted']=bool(screen['valid'] and audit['table_placement_geometry_verified'])
    result['reason']='existing_bottom_initial_geometry_verified' if result['accepted'] else 'existing_bottom_actual_geometry_rejected'
    return result
