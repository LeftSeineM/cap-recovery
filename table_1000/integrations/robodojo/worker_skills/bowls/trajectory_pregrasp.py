"""CPU input-only original-waypoint selection; no planner/state write or cached case."""
from pathlib import Path
import hashlib,xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from approach_geometry import GeometryError,CandidateGeometryError,_pose,_corners,OBSTACLE_MARGIN_M

def corners(bounds):
 lo,hi=np.asarray(bounds,dtype=float);return np.asarray([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
def fk(q,base,joints):
 T=np.eye(4);T[:3,3]=base[:3];T[:3,:3]=Rotation.from_quat(np.asarray(base[3:])[[1,2,3,0]]).as_matrix()
 for n,angle in zip(['joint'+str(i) for i in range(1,7)],q):
  j=joints[n];origin=j.find('origin');D=np.eye(4);D[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ');D[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix();axis=np.fromstring(j.find('axis').get('xyz'),sep=' ');assert np.isclose(axis@axis,1);A=np.eye(4);A[:3,:3]=Rotation.from_rotvec(axis*angle).as_matrix();T=T@D@A
 return T

def active_arm_rows(position,joint_names):
    """Native wrapper active6 or saved full8: map columns by names, never by width alone."""
    array=np.asarray(position,dtype=float);names=list(joint_names);wanted=['joint'+str(i) for i in range(1,7)]
    if array.ndim!=2 or array.shape[1]!=len(names) or len(set(names))!=len(names) or not set(wanted)<=set(names) or not np.isfinite(array).all():raise ValueError('missing/nonfinite/unnamed trajectory columns')
    return array[:,[names.index(name) for name in wanted]]

def screen(T,obstacles,hand):
 rows=[]
 for solid in hand['links']:
  assert solid['installation_rotation_rpy_in_link6']==[0,0,0]
  points=np.concatenate([(corners(solid['local_bbox_m'])+np.asarray(solid['origin_in_link6_m'])+q*np.asarray(solid['q_axis_in_link6']))@T[:3,:3].T+T[:3,3] for q in hand['q_range_m']]);lo,hi=points.min(0),points.max(0)
  for name,box in obstacles.items():
   gap=np.maximum(box[0]-hi,lo-box[1]);rows.append(dict(link=solid['link'],obstacle=name,hand_world_AABB_m=[lo.tolist(),hi.tolist()],inflated_obstacle_AABB_m=box.tolist(),axis_gap_m=gap.tolist(),max_axis_gap_m=float(np.max(gap)),separated=bool(np.any(gap>0))))
 return all(r['separated'] for r in rows),rows


def load_fk_model(path,expected_sha256):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:raise GeometryError('trajectory URDF SHA mismatch')
    joints={j.attrib['name']:j for j in ET.fromstring(raw).findall('joint')}
    for i in range(1,7):
        j=joints['joint'+str(i)]
        if j.attrib['type']!='revolute':raise GeometryError('unsupported arm joint type')
    return joints

def derive_trajectory_pregrasp(position,joint_names,base_pose,object_poses,object_local_bbox,table,hand,joints):
    q=active_arm_rows(position,joint_names)
    if len(q)==0:raise GeometryError('empty Success trajectory')
    base=np.asarray(base_pose,dtype=float)
    if base.shape!=(7,) or not np.isfinite(base).all():raise GeometryError('invalid robot origin')
    if set(object_poses)!={'bowl0','bowl1','bowl2'}:raise GeometryError('three current bowls required')
    local=_corners(object_local_bbox);obstacles={}
    for name,value in object_poses.items():
        T=_pose(value);v=local@T[:3,:3].T+T[:3,3]
        obstacles[name]=np.asarray([v.min(0)-OBSTACLE_MARGIN_M,v.max(0)+OBSTACLE_MARGIN_M])
    if not np.allclose(table['default_ori'],[1,0,0,0],atol=1e-12,rtol=0):raise GeometryError('nonflat table outside original scope')
    center=np.asarray(table['default_pos'],dtype=float);size=np.asarray(table['scale'],dtype=float)
    if center.shape!=(3,) or size.shape!=(3,) or not np.isfinite(center).all() or not np.isfinite(size).all() or not np.all(size>0):raise GeometryError('invalid table')
    obstacles['official_table']=np.asarray([center-size/2-OBSTACLE_MARGIN_M,center+size/2+OBSTACLE_MARGIN_M])
    if hand['q_range_m']!=[0.,.044] or {v['link'] for v in hand['links']}!={'link6','link7','link8'}:raise GeometryError('hand scope drift')
    for col,n in enumerate(['joint'+str(i) for i in range(1,7)]):
        limit=joints[n].find('limit')
        if np.any(q[:,col]<float(limit.get('lower'))) or np.any(q[:,col]>float(limit.get('upper'))):raise GeometryError('native trajectory outside unchanged URDF limits')
    inspected=[]
    for index in range(len(q)-1,-1,-1):
        T=fk(q[index],base,joints);clear,audit=screen(T,obstacles,hand)
        inspected.append(dict(index=index,clear=clear,reject_pairs=[v['link']+'@'+v['obstacle'] for v in audit if not v['separated']]))
        if clear:
            return q[index].copy(),T,dict(original_waypoint_index=index,valid_native_rows=len(q),joint_names=['joint'+str(i) for i in range(1,7)],q_pre=q[index].tolist(),pregrasp_wrist_pose=T.tolist(),scanned_reverse_waypoints=inspected,clearance_audit=audit,obstacle_margin_m=OBSTACLE_MARGIN_M,hand_q_range_m=hand['q_range_m'],selection='first clear existing waypoint from grasp end backward; no interpolation/search/new pose',continuous_swept_clearance_proven=False)
    raise CandidateGeometryError('no original native waypoint passes full hand inflated20mm screen')
