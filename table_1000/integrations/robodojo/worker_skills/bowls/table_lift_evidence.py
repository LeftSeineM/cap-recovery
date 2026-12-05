"""Narrow table-supported-source evidence; no stepping, setters or solver imports."""
import copy,hashlib
import numpy as np

def audit_value(v):
    if isinstance(v,(float,np.floating)) and not np.isfinite(v):return {'nonfinite':str(v)}
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,dict):return {k:audit_value(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [audit_value(x) for x in v]
    return v

def bake_source_vertices(points,mesh_world,root_world,root_scale):
    """USD row matrices: cancel root affine, then bake instance scale once.

    Returned vertices are rigid-body local INCLUDING instance scale; live
    PhysX rigid R/p subsequently applies once, with no second scale/source T.
    """
    p=np.asarray(points,float);m=np.asarray(mesh_world,float);r=np.asarray(root_world,float);scale=np.asarray(root_scale,float)
    if p.ndim!=2 or p.shape[1]!=3 or m.shape!=(4,4) or r.shape!=(4,4) or scale.shape!=(3,) or not all(np.isfinite(x).all() for x in (p,m,r,scale)) or np.any(scale<=0):raise ValueError('invalid_source_transform')
    relative=m@np.linalg.inv(r)
    return (p@relative[:3,:3]+relative[3,:3])*scale

def signed_clearance(vertices,object_pose_env,env_origin,tabletop_world):
    p=np.asarray(vertices,float);T=np.asarray(object_pose_env,float).copy();origin=np.asarray(env_origin,float)
    if T.shape!=(4,4) or origin.shape!=(3,) or not np.isfinite(T).all() or not np.isfinite(origin).all():raise ValueError('invalid_live_pose_frame')
    T[:3,3]+=origin
    world=p@T[:3,:3].T+T[:3,3];index=int(np.argmin(world[:,2]))
    return dict(source_min_world_z_m=float(world[index,2]),actual_tabletop_world_z_m=float(tabletop_world),signed_source_clearance_m=float(world[index,2]-tabletop_world),support_cached_vertex_index=index,support_world_point_m=world[index].tolist(),source_pose_world=T.tolist(),source_pose_input_frame='env_relative from skills.object_pose',env_origin_world_translation=origin.tolist(),source_scale_already_baked=True,not_cooked_or_skin_clearance=True)

class SupportContactState:
    def __init__(self):self.reset(0)
    def reset(self,epoch):self.epoch=epoch;self.pairs={};self.errors=[];self.stage_id=None
    def on_report(self,row):
        if row['epoch']!=self.epoch:self.errors.append('report_epoch_mismatch');return
        stage_id=row.get('stage_id')
        if stage_id is not None:
            if self.stage_id is None:self.stage_id=stage_id
            elif stage_id!=self.stage_id:self.errors.append('stage_identity_changed')
        kind=row['event_type'].upper();positive=('FOUND' in kind or 'PERSIST' in kind);lost='LOST' in kind
        if not (positive or lost):self.errors.append('unknown_contact_type');return
        for side,label in enumerate(row['labels']):
            if label.get('kind')!='bowl_body':continue
            other=row['labels'][1-side]
            if other.get('kind')=='finger_body':continue
            key=(label['label'],tuple(sorted(row['colliders'])))
            p=self.pairs.setdefault(key,dict(bowl=label['label'],colliders=sorted(row['colliders']),other_kind=other.get('kind','unmapped'),table_pair=other.get('kind')=='table_collision',positive_seen=False,last_positive_event=None,last_active_event=None,last_lost_event=None,lost_after_positive=False,state='unknown'))
            if positive:
                p.update(last_active_event=row['event_id'],lost_after_positive=False,state='active')
                finite_points=[]
                for point in row['points']:
                    try:
                        values=list(point['position'])+list(point['normal'])+list(point['impulse_ns'])+[point['separation']]
                        if len(values)==10 and np.isfinite(np.asarray(values,float)).all():finite_points.append(point)
                    except (KeyError,TypeError,ValueError):pass
                if finite_points:p.update(positive_seen=True,last_positive_event=row['event_id'],last_positive_finite_points=copy.deepcopy(finite_points),last_positive_counter=row['physics_counter_at_callback'])
                p['last_active_had_finite_contact_data']=bool(finite_points)
            else:p.update(last_lost_event=row['event_id'],lost_after_positive=bool(p['positive_seen'] and p['last_active_event'] is not None and row['event_id']>p['last_active_event']),state='lost')
            p.update(epoch=self.epoch,last_counter=row['physics_counter_at_callback'],last_event_id=row['event_id'],last_event_type=row['event_type'],last_stage_id=row.get('stage_id'),last_points=copy.deepcopy(row['points']))
    def audit(self):return copy.deepcopy(list(self.pairs.values()))
    def evaluate(self,bowl,current_counter,valid_pair,callback_errors=0):
        pairs=[p for p in self.pairs.values() if p['bowl']==bowl];table=[p for p in pairs if p['table_pair']];other=[p for p in pairs if not p['table_pair']]
        reasons=[]
        if self.errors or callback_errors:reasons.append('callback_or_state_error')
        if not table or not any(p['positive_seen'] for p in table):reasons.append('unsupported_no_same_epoch_table_positive_coverage')
        for p in pairs:
            if p['epoch']!=self.epoch or p['last_counter']>current_counter or not valid_pair(p):reasons.append('unknown_pair_identity_or_configuration')
        for p in table:
            if not p['positive_seen']:reasons.append('unknown_table_pair_without_positive')
            if p['state']!='lost' or not p['lost_after_positive']:reasons.append('table_release_not_proven_by_explicit_LOST')
        active_other=[p for p in other if p['state']!='lost' or not p['lost_after_positive']]
        if active_other:reasons.append('other_nonhand_support_active_or_unresolved')
        return dict(epoch=self.epoch,table_report_release_proven=not reasons,observation_precondition_met=bool(table and any(p['positive_seen'] for p in table)),reasons=sorted(set(reasons)),table_pairs=copy.deepcopy(table),other_nonhand_pairs=copy.deepcopy(other),active_or_unresolved_other_nonhand=copy.deepcopy(active_other),scope='table-supported-source adapter; unseen neighbors/force/complete support coverage not certified; noevents never proves separation')

def collision_meshes(stage,root_path):
    from pxr import Usd,UsdGeom,UsdPhysics
    root=stage.GetPrimAtPath(root_path)
    if not root.IsValid():raise ValueError('source_root_missing')
    rows=[]
    for prim in Usd.PrimRange(root):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():continue
        if prim.IsA(UsdGeom.Mesh):
            mesh=UsdGeom.Mesh(prim);p=np.asarray(mesh.GetPointsAttr().Get(),float);ids=np.unique(np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),int));p=p[ids]
        elif prim.IsA(UsdGeom.Cube):
            half=float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2;p=np.array([[x,y,z] for x in (-half,half) for y in (-half,half) for z in (-half,half)])
        else:raise ValueError('unsupported_collision_geometry_type:'+str(prim.GetPath()))
        if not len(p):raise ValueError('empty_collision_geometry')
        rows.append((str(prim.GetPath()),p))
    if not rows:raise ValueError('no_enabled_source_collision_mesh')
    return rows

def cache_body_geometry(stage,root_path,root_scale):
    from pxr import UsdGeom
    cache=UsdGeom.XformCache();root=stage.GetPrimAtPath(root_path);root_world=np.asarray(cache.GetLocalToWorldTransform(root),float);vertices=[];sources=[]
    for path,p in collision_meshes(stage,root_path):
        m=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)),float)
        vertices.append(bake_source_vertices(p,m,root_world,root_scale));sources.append(dict(collider=path,used_vertices=len(p),mesh_world_row_matrix=m.tolist()))
    points=np.concatenate(vertices)
    return points,dict(root=root_path,instance_scale_baked=np.asarray(root_scale).tolist(),vertices=len(points),vertex_bytes_sha256=hashlib.sha256(points.tobytes()).hexdigest(),sources=sources,frame='rigid-body local including instance scale once; mesh source transform baked once')

def table_surface(stage,meshes):
    from pxr import UsdGeom
    cache=UsdGeom.XformCache();world=[];matrices=[]
    for path,p in meshes:
        prim=stage.GetPrimAtPath(path)
        if not prim.IsValid():raise ValueError('table_collider_missing')
        m=np.asarray(cache.GetLocalToWorldTransform(prim),float)
        if not np.allclose(m[:2,2],0.,atol=1e-7) or not np.allclose(m[2,:2],0.,atol=1e-7) or m[2,2]<=0:raise ValueError('unsupported_nonflat_table')
        world.append(p@m[:3,:3]+m[3,:3]);matrices.append(dict(path=path,world_row_matrix=m.tolist()))
    v=np.concatenate(world)
    return dict(tabletop_world_z_m=float(v[:,2].max()),world_bbox=[v.min(0).tolist(),v.max(0).tolist()],meshes=matrices)
