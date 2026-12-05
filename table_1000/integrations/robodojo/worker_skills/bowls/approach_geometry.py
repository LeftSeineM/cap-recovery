"""One state-derived pregrasp per original grasp. Source geometry, not physics proof."""
import json
import hashlib
from pathlib import Path
import numpy as np

OBSTACLE_MARGIN_M = .020  # New main-authorized experimental hypothesis, not a certified margin.
NUMERICAL_EPSILON_M = 1e-9  # Break closed-box tangency only; not a physical clearance.
HAND_GEOMETRY_SHA256='9f92e6d318422738f3ec6a9859b71c6c00a2ecd5e772d226aa069dfb5e5865f2'

class GeometryError(ValueError):
    """Setup/source identity or field failure: stop, do not skip candidates."""
    kind='setup'

class CandidateGeometryError(GeometryError):
    """Only this class may reject one candidate and continue the original list."""
    kind='candidate'

def load_hand_geometry(path=None):
    path=Path(path) if path is not None else Path(__file__).with_name('approach_hand_geometry.json')
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=HAND_GEOMETRY_SHA256:
        raise GeometryError('source_hand_cache_sha_mismatch')
    data=json.loads(raw)
    if data['schema_version']!=1 or data['units']!='meters' or data['reference_link']!='link6' or data['q_range_m']!=[0.,.044]:
        raise GeometryError('source_hand_schema_or_frame_mismatch')
    return data

def _pose(value):
    T=np.asarray(value,dtype=float)
    if T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1],atol=1e-12,rtol=0) or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-6,rtol=0) or np.linalg.det(T[:3,:3])<=0:
        raise GeometryError('invalid_rigid_pose')
    return T

def _corners(value):
    bounds=np.asarray(value,dtype=float)
    if bounds.shape!=(2,3) or not np.isfinite(bounds).all() or not np.all(bounds[1]>bounds[0]):
        raise GeometryError('invalid_source_bbox')
    lo,hi=bounds
    return np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])

def _overlap_interval(low,high,direction,obstacle):
    """Closed d>=0 interval where translated boxes can overlap; no distance grid."""
    lower,upper=0.,float('inf')
    for axis in range(3):
        a=float(direction[axis]);bl,bh=obstacle[0][axis],obstacle[1][axis]
        if a==0.:
            if high[axis]<bl or low[axis]>bh:return None
        else:
            t1=(bl-high[axis])/a;t2=(bh-low[axis])/a
            lower=max(lower,min(t1,t2));upper=min(upper,max(t1,t2))
    return None if lower>upper else [float(lower),float(upper)]

def derive_pregrasp(grasp,object_poses,object_local_bbox,table,hand_geometry):
    """Return (world wrist pregrasp4x4, audit), same grasp R/point and one d.

    object_local_bbox is the selected homogeneous asset's source bbox, not a
    hard-coded model. object_poses contains all three freshly observed bowls.
    table is the unchanged official_layout['Table']. No fallback or IK here.
    """
    T=_pose(grasp);direction=-T[:3,0]
    if set(object_poses)!={'bowl0','bowl1','bowl2'}:raise GeometryError('three_current_bowl_poses_required')
    local=_corners(object_local_bbox);obstacles={}
    for label,pose in object_poses.items():
        at=_pose(pose);v=local@at[:3,:3].T+at[:3,3]
        obstacles[str(label)]=np.array([v.min(0),v.max(0)])+np.array([[-1.], [1.]])*OBSTACLE_MARGIN_M
    if not np.allclose(table['default_ori'],[1,0,0,0],atol=1e-12,rtol=0):
        raise GeometryError('nonflat_table_outside_scope')
    center=np.asarray(table['default_pos'],dtype=float);size=np.asarray(table['scale'],dtype=float)
    if center.shape!=(3,) or size.shape!=(3,) or not np.isfinite(center).all() or not np.isfinite(size).all() or not np.all(size>0):
        raise GeometryError('invalid_table_bounds')
    obstacles['official_table']=np.array([center-size/2,center+size/2])+np.array([[-1.],[1.]])*OBSTACLE_MARGIN_M
    if hand_geometry['q_range_m']!=[0.,.044] or len(hand_geometry['links'])!=3 or {x['link'] for x in hand_geometry['links']}!={'link6','link7','link8'}:
        raise GeometryError('source_hand_scope_mismatch')
    prepared=[]
    for solid in hand_geometry['links']:
        vertices=_corners(solid['local_bbox_m']);origin=np.asarray(solid['origin_in_link6_m'],dtype=float);axis=np.asarray(solid['q_axis_in_link6'],dtype=float)
        if origin.shape!=(3,) or axis.shape!=(3,) or not np.isfinite(origin).all() or not np.isfinite(axis).all():raise GeometryError('invalid_hand_installation')
        if solid['installation_rotation_rpy_in_link6']!=[0.,0.,0.]:raise GeometryError('unsupported_hand_installation_rotation')
        prepared.append((solid,vertices,origin,axis))
    if direction[2]<=0.:raise CandidateGeometryError('approach_does_not_retreat_upward')
    records=[];tail=0.
    for solid,vertices,origin,axis in prepared:
        points=np.concatenate([(vertices+origin+q*axis)@T[:3,:3].T+T[:3,3] for q in hand_geometry['q_range_m']])
        low,high=points.min(0),points.max(0);intervals={}
        for label,box in obstacles.items():
            interval=_overlap_interval(low,high,direction,box);intervals[label]=interval
            if interval is not None:
                if not np.isfinite(interval).all():raise CandidateGeometryError('unbounded_overlap_tail')
                tail=max(tail,interval[1])
        records.append(dict(link=solid['link'],all_q_world_bbox_at_grasp_m=[low.tolist(),high.tolist()],closed_overlap_intervals_d_m=intervals))
    distance=tail+NUMERICAL_EPSILON_M
    if not np.isfinite(distance) or distance<=tail:raise CandidateGeometryError('nonfinite_or_unresolved_tail')
    approach=T.copy();approach[:3,3]+=direction*distance
    separations=[]
    for solid in records:
        low,high=np.asarray(solid['all_q_world_bbox_at_grasp_m'])+direction*distance
        for label,box in obstacles.items():
            gap=np.maximum(box[0]-high,low-box[1]);separate=bool(np.any(gap>0.))
            if not separate:raise CandidateGeometryError('numerical_endpoint_not_separated')
            separations.append(dict(link=solid['link'],obstacle=label,axis_gap_m=gap.tolist(),separated=separate))
    return approach,dict(distance_m=float(distance),inflated_zero_margin_tail_m=float(tail),obstacle_margin_m=OBSTACLE_MARGIN_M,numerical_epsilon_m=NUMERICAL_EPSILON_M,direction_world=direction.tolist(),q_range_m=hand_geometry['q_range_m'],source_link_envelopes=records,inflated_obstacle_bboxes_m={k:v.tolist() for k,v in obstacles.items()},endpoint_separations=separations,method='maximum finite upper endpoint of analytic per-link AABB overlap intervals; one persistent-clear tail, no grid',geometry_scope='full source palm+two fingers via conservative local bboxes; all continuous q; current three homogeneous source body bboxes and official table',physical_safety_proven=False,margin_provenance='new main-authorized 20mm experiment; move tracking threshold motivates scale only, not coverage of rotation/cooked/contacts',native_full_chain_still_required=True)
