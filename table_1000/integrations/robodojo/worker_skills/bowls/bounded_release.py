"""One live fixed-pose gravity release gate; source geometry, not cooked safety."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from table_lift_evidence import bake_source_vertices
EPS=1e-8  # floating geometric clipping only; not physical penetration allowance
MAX_DROP=.15  # teacher AssetGeometry default policy, not official success
HAND_SHA='c89d0a0d59c30293089c712c27422fbcb08903be4cca1d0de5d5fd2ba4bbe738'

def clip(poly,equations):
    for n,d in zip(equations[:,:3],equations[:,3]):
        out=[]
        for a,b in zip(poly,np.roll(poly,-1,axis=0)):
            da=np.dot(n,a)+d;db=np.dot(n,b)+d
            if da<=EPS:out.append(a)
            if (da>0 and db<0) or (da<0 and db>0):out.append(a+da/(da-db)*(b-a))
        poly=np.asarray(out)
        if not len(poly):break
    return poly

def clip_z(poly,height,above):
    sign=1 if above else -1;out=[]
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        da=(a[2]-height)*sign;db=(b[2]-height)*sign
        if da>=0:out.append(a)
        if (da>0 and db<0) or (da<0 and db>0):out.append(a+da/(da-db)*(b-a))
    return np.asarray(out)

def radial_min(poly,center):
    q=poly[:,:2]-center;cross=[];dist=[]
    for a,b in zip(q,np.roll(q,-1,axis=0)):
        e=b-a;cross.append(np.cross(e,-a));n=np.dot(e,e);u=np.clip(-np.dot(a,e)/n,0,1) if n>0 else 0.;dist.append(np.linalg.norm(a+u*e))
    if len(q)>=3 and (min(cross)>=-1e-15 or max(cross)<=1e-15) and abs(sum(np.cross(a,b) for a,b in zip(q,np.roll(q,-1,axis=0))))>1e-15:return 0.
    return float(min(dist))

def hits(triangles,xy):
    a=triangles[:,0];e1=triangles[:,1]-a;e2=triangles[:,2]-a;det=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0];ok=np.abs(det)>1e-15
    u=np.divide((xy[0]-a[:,0])*e2[:,1]-(xy[1]-a[:,1])*e2[:,0],det,out=np.zeros(len(a)),where=ok);w=np.divide(e1[:,0]*(xy[1]-a[:,1])-e1[:,1]*(xy[0]-a[:,0]),det,out=np.zeros(len(a)),where=ok)
    z=a[:,2]+u*e1[:,2]+w*e2[:,2];z=np.sort(z[ok&(u>=-EPS)&(w>=-EPS)&(u+w<=1+EPS)])
    return z[np.r_[True,np.diff(z)>EPS]] if len(z) else z

def surface_intersections(body,triangles):
    from scipy.spatial import ConvexHull
    eq=ConvexHull(body).equations;low=body.min(0);high=body.max(0)
    ids=np.flatnonzero(np.all(triangles.min(1)<=high+EPS,axis=1)&np.all(triangles.max(1)>=low-EPS,axis=1));pts=[];faces=[]
    for i in ids:
        poly=clip(triangles[i],eq)
        if len(poly):pts.extend(poly);faces.append(int(i))
    return np.asarray(pts).reshape(-1,3),faces

def bounds(v):
    v=np.asarray(v).reshape(-1,3);return np.array([v.min(0),v.max(0)])
def disjoint(a,b):return bool(np.any(a[1]<b[0]-EPS) or np.any(b[1]<a[0]-EPS))
def world(v,T):return v@T[:3,:3].T+T[:3,3]

def evaluate(source_mesh,support_mesh,source_pose,support_pose,wrist,gripper,profile_z,hand,palm_bbox,other_meshes=()):
    """No proposed source pose: all arguments are current observations."""
    from scipy.spatial import ConvexHull
    sv=world(source_mesh[0],source_pose);tv=world(support_mesh[0],support_pose);st=sv[source_mesh[1]];tt=tv[support_mesh[1]]
    if not all(np.isfinite(x).all() for x in (sv,tv,wrist,gripper)) or len(gripper)!=2:raise ValueError('nonfinite_live_geometry')
    if np.any(np.asarray(gripper)<-EPS) or np.any(np.asarray(gripper)>.044+EPS):raise ValueError('gripper_outside_source_q_domain')
    floorpoint=support_pose@np.array([0.,0.,profile_z,1.]);floor=floorpoint[2];center=floorpoint[:2];top=tv[:,2].max();low=sv[:,2].min();cap_height=top-floor
    if cap_height<=0:raise ValueError('invalid_profile_rim_cap')
    throat=float('inf');considered=0
    for i in np.flatnonzero(tt[:,:,2].max(1)>=floor):
        poly=clip_z(tt[i],floor,True)
        if len(poly)>=2:throat=min(throat,radial_min(poly,center));considered+=1
    cap=[]
    for i in np.flatnonzero(st[:,:,2].min(1)<=low+cap_height):
        poly=clip_z(st[i],low+cap_height,False)
        if len(poly):cap.extend(poly)
    cap=np.asarray(cap);cap_radius=np.linalg.norm(cap[:,:2]-center,axis=1).max();reasons=[]
    if not np.isfinite(throat) or throat<=0 or cap_radius>=throat-EPS:reasons.append('initial_lower_cap_does_not_fit_empty_throat')
    if low<=top+EPS:reasons.append('source_not_initially_above_support_rim')
    rayrows=[]
    for xy in (sv[np.argmin(sv[:,2]),:2],center):
        z=hits(tt,xy)
        if len(z)<2 or z[-1]>=floor:reasons.append('unknown_real_inner_floor_ray')
        rayrows.append(dict(xy=xy.tolist(),hits_z=z.tolist(),inner_floor_z=float(z[-1]) if len(z)>=2 else None,drop_m=float(low-z[-1]) if len(z)>=2 else None))
    upper=float(low-tv[:,2].min())
    if not 0<=upper<=MAX_DROP or any(r['drop_m'] is None or not 0<=r['drop_m']<=MAX_DROP for r in rayrows):reasons.append('drop_exceeds_bound_or_unknown')
    others=[np.asarray(v) for v in other_meshes]
    if any(not disjoint(bounds(sv),bounds(v)) for v in others):reasons.append('source_other_bowl_overlap_or_carry_unknown')
    handrows=[];all_obstacles=[('source',st)]+[('other_bowl_'+str(i),v) for i,v in enumerate(others)]
    # others are triangle arrays, flatten only for AABB above.
    for i,f in enumerate(hand):
        base=np.asarray(f['vertices_link_local'])+np.asarray(f['origin_in_link6_m']);axis=np.asarray(f['q_axis_in_link6']);closed=world(base+gripper[i]*axis,wrist);opened=world(base+.044*axis,wrist);sweep=np.vstack([closed,opened]);initial=ConvexHull(closed).equations
        pts,faces=surface_intersections(sweep,st);outside=float(np.max(pts@initial[:,:3].T+initial[:,3])) if len(pts) else None
        if outside is not None and outside>EPS:reasons.append('opening_creates_new_source_intersection:'+f['link'])
        _,openfaces=surface_intersections(opened,st);_,retfaces=surface_intersections(np.vstack([opened,opened+[0,0,.10]]),st)
        if openfaces or retfaces:reasons.append('open_endpoint_or_retreat_source_intersection:'+f['link'])
        for label,tri in all_obstacles[1:]:
            _,a=surface_intersections(sweep,tri);_,b=surface_intersections(np.vstack([opened,opened+[0,0,.10]]),tri)
            if a or b:reasons.append('hand_open_or_retreat_other_bowl_blocked:'+label+':'+f['link'])
        handrows.append(dict(link=f['link'],opening_intersection_count=len(faces),initial_hull_outside_max_m=outside,open_intersection_count=len(openfaces),retreat_intersection_count=len(retfaces)))
    lo,hi=np.asarray(palm_bbox);palm=world(np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]),wrist)
    # Enclosing palm box must separate in Z from held source and all other bowls.
    if palm[:,2].min()<=max([sv[:,2].max()]+[v[:,:,2].max() for v in others])+EPS:reasons.append('palm_enclosing_bbox_not_above_bowls')
    return dict(accepted=not reasons,reasons=sorted(set(reasons)),source_min_z_m=float(low),support_rim_max_z_m=float(top),initial_rim_gap_m=float(low-top),throat_radius_m=float(throat),lower_cap_height_m=float(cap_height),lower_cap_max_radius_m=float(cap_radius),cap_radial_clearance_m=float(throat-cap_radius),floor_rays=rayrows,conservative_any_support_min_drop_upper_bound_m=upper,max_drop_policy_m=MAX_DROP,hand=handrows,palm_source_z_gap_m=float(palm[:,2].min()-sv[:,2].max()),numeric_epsilon_m=EPS,limits='Initial entry only; source not cooked/skin; no full tipping/settled nesting/complete robot collision proof; no target source pose constructed')

def stage_mesh(stage,root_path,scale):
    from pxr import Usd,UsdGeom,UsdPhysics
    root=stage.GetPrimAtPath(root_path);cache=UsdGeom.XformCache();root_world=np.asarray(cache.GetLocalToWorldTransform(root));vertices=[];triangles=[];offset=0;origins=[]
    for prim in Usd.PrimRange(root):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():continue
        if not prim.IsA(UsdGeom.Mesh):raise ValueError('source_collision_not_triangle_mesh')
        mesh=UsdGeom.Mesh(prim);v=np.asarray(mesh.GetPointsAttr().Get(),float);counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get(),int);ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),int);start=0
        for count in counts:
            if count not in (3,4):raise ValueError('unsupported_nontriangle_nonquad_source_face')
            face=ids[start:start+count];start+=count
            for j in range(1,count-1):triangles.append((face[[0,j,j+1]]+offset).tolist())
        vertices.append(bake_source_vertices(v,np.asarray(cache.GetLocalToWorldTransform(prim)),root_world,scale));offset+=len(v);origins.append(str(prim.GetPath()))
    if not vertices:raise ValueError('missing_source_triangles')
    v=np.concatenate(vertices);tr=np.asarray(triangles,int)
    used,inverse=np.unique(tr,return_inverse=True);v=v[used];tr=inverse.reshape(tr.shape)
    # Closed source surfaces required for cavity entry/ray interpretation.
    edges=np.sort(np.concatenate([tr[:,[0,1]],tr[:,[1,2]],tr[:,[2,0]]]),axis=1);_,n=np.unique(edges,axis=0,return_counts=True)
    if not np.all(n==2):raise ValueError('source_mesh_not_closed_by_index')
    return (v,tr),dict(root=root_path,collision_meshes=origins,vertices=len(v),triangles=len(tr),vertex_sha256=hashlib.sha256(v.tobytes()).hexdigest(),triangle_sha256=hashlib.sha256(tr.tobytes()).hexdigest(),instance_scale_baked=np.asarray(scale).tolist(),source_transform_once=True,triangulation='source triangle/quad fan as CPU source cache; nonconvex/nonplanar quads not certified')

def live_candidate(skills,robot,source,support):
    started=time.monotonic();observer=skills.execute.contact_observer;counter_before=int(skills.execute.counter());result=dict(accepted=False,status='unknown',reasons=[])
    try:
        path=Path(__file__).with_name('release_hand_hulls.json');raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=HAND_SHA:raise ValueError('release_hand_cache_sha_mismatch')
        hand=json.loads(raw)
        if hashlib.sha256(Path(__file__).with_name('approach_hand_geometry.json').read_bytes()).hexdigest()!=hand['approach_hand_geometry_sha256']:raise ValueError('hand_installation_sha_mismatch')
        geometry=skills.approach_hand_geometry
        if not hasattr(skills,'_release_source_meshes'):skills._release_source_meshes={}
        meshes={};meta={};poses={label:skills.object_pose(label).copy() for label in ('bowl0','bowl1','bowl2')}
        for label,(body,obj) in observer.bowls.items():
            if label not in skills._release_source_meshes:
                scale=obj.get_local_scale();scale=scale.detach().cpu().numpy() if hasattr(scale,'detach') else scale
                skills._release_source_meshes[label]=stage_mesh(observer.stage,body,scale)
            meshes[label],meta[label]=skills._release_source_meshes[label]
        for f in hand['fingers']:
            g=next(x for x in geometry['links'] if x['link']==f['link']);asset=Path(g['source_stl_relative_path'])
            if hashlib.sha256(asset.read_bytes()).hexdigest()!=f['source_stl_sha256']:raise ValueError('actual_finger_source_stl_sha_mismatch')
        others=[world(meshes[label][0],pose)[meshes[label][1]] for label,pose in poses.items() if label!=source]
        # Exclude all current other bowls from carry and hand sweep, including support.
        q=np.asarray(skills.rm.get_end_effector_real_val(robot)[0],float);wrist=skills.tool_pose(robot).copy();result=evaluate(meshes[source],meshes[support],poses[source],poses[support],wrist,q,skills.rim_profiles['profile_z_m'],hand['fingers'],next(x['local_bbox_m'] for x in geometry['links'] if x['link']=='link6'),others)
        # Unresolved reports of source with any other bowl may mean a carried load.
        states=observer.support.audit();carried=[p for p in states if p['bowl']==source and p['other_kind']=='bowl_body' and (p['state']!='lost' or not p['lost_after_positive'])]
        if carried:result['accepted']=False;result['reasons'].append('other_bowl_source_contact_active_or_unknown')
        velocities={};obj=observer.bowls[source][1]
        for name in ('linear','angular'):
            try:
                value=getattr(obj,'get_'+name+'_velocity')();velocities[name]=np.asarray(value.detach().cpu().numpy() if hasattr(value,'detach') else value,float).tolist()
            except Exception as error:velocities[name]=None;velocities[name+'_read_error']=repr(error)
        result.update(status='accepted' if result['accepted'] else 'rejected',actual_object_poses=poses,actual_wrist=wrist,actual_gripper=q,source_velocity=velocities,source_geometry=meta,active_source_other_bowl_reports=carried,held_reference_preserved=skills.reference.copy())
    except Exception as error:result.update(accepted=False,status='unknown',error=repr(error))
    result['geometry_wall_seconds']=time.monotonic()-started;result['physics_counter_before']=counter_before;result['physics_counter_after']=int(skills.execute.counter());result['no_step_or_render_called']=result['physics_counter_after']==counter_before
    if not result['no_step_or_render_called']:result.update(accepted=False,status='unknown',error='counter_changed_during_geometry_read')
    return result


def positive_hand_bowl_z_separation(wrist,gripper,hand,palm_bbox,bowl_world_vertices):
    """Sufficient positive source Z separation, not absence-of-report inference."""
    q=np.asarray(gripper,float)
    if q.shape!=(2,) or not np.isfinite(q).all() or np.any(q< -EPS) or np.any(q>.044+EPS):raise ValueError('invalid_actual_gripper')
    solids=[]
    for i,f in enumerate(hand):solids.append((f['link'],world(np.asarray(f['vertices_link_local'])+np.asarray(f['origin_in_link6_m'])+q[i]*np.asarray(f['q_axis_in_link6']),wrist)))
    lo,hi=np.asarray(palm_bbox);solids.append(('link6_palm_enclosing_bbox',world(np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]),wrist)))
    rows=[]
    for name,points in solids:
        if not np.isfinite(points).all():raise ValueError('nonfinite_actual_hand')
        for bowl,v in bowl_world_vertices.items():
            v=np.asarray(v)
            if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all():raise ValueError('unknown_current_bowl_source_geometry')
            gap=float(points[:,2].min()-v[:,2].max());rows.append(dict(hand_part=name,bowl=bowl,hand_min_z_m=float(points[:,2].min()),bowl_max_z_m=float(v[:,2].max()),positive_z_gap_m=gap,separated=gap>EPS))
    return dict(accepted=bool(rows and all(x['separated'] for x in rows)),source_separation_rows=rows,numeric_epsilon_m=EPS,rule='each actual-q source finger hull and enclosing palm bbox strictly above every actual bowl source vertex',limits='source not cooked/skin; current separation only, not full robot/home path continuous collision proof')

def released_hand_evidence(skills,robot,source):
    started=time.monotonic();before=int(skills.execute.counter());observer=skills.execute.contact_observer
    result=dict(accepted=False,status='unknown')
    try:
        if skills.reference is not None:raise ValueError('reference_not_cleared_after_release')
        raw=Path(__file__).with_name('release_hand_hulls.json').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=HAND_SHA:raise ValueError('release_hand_cache_sha_mismatch')
        hand=json.loads(raw);q=np.asarray(skills.rm.get_end_effector_real_val(robot)[0],float);lo,hi=robot.gripper_scale
        if hi<=lo:raise ValueError('invalid_gripper_scale')
        ratio=float((np.mean(q)-lo)/(hi-lo))
        if ratio<.8:raise ValueError('released_actual_open_ratio_below_existing_0.8')
        if not hasattr(skills,'_release_source_meshes'):skills._release_source_meshes={}
        bowls={};poses={};metadata={};velocities={}
        for label,(body,obj) in observer.bowls.items():
            if label not in skills._release_source_meshes:
                scale=obj.get_local_scale();scale=scale.detach().cpu().numpy() if hasattr(scale,'detach') else scale
                skills._release_source_meshes[label]=stage_mesh(observer.stage,body,scale)
            mesh,metadata[label]=skills._release_source_meshes[label];poses[label]=skills.object_pose(label).copy();bowls[label]=world(mesh[0],poses[label])
            velocities[label]={}
            for name in ('linear','angular'):
                try:
                    value=getattr(obj,'get_'+name+'_velocity')();velocities[label][name]=np.asarray(value.detach().cpu().numpy() if hasattr(value,'detach') else value,float).tolist()
                except Exception as error:velocities[label][name]=None;velocities[label][name+'_read_error']=repr(error)
        result=positive_hand_bowl_z_separation(skills.tool_pose(robot),q,hand['fingers'],next(x['local_bbox_m'] for x in skills.approach_hand_geometry['links'] if x['link']=='link6'),bowls)
        contacts={label:observer.measured_finger_contacts(robot.arm_name,label) for label in bowls};touch=[]
        for label,contact in contacts.items():
            for fact in contact['facts']:
                if fact['same_final_physics_step'] and fact['new_in_native_action'] and any(p['touch'] and p['source_solid'] for p in fact['points']):touch.append(dict(bowl=label,fact=fact))
        if touch:result['accepted']=False
        result.update(status='accepted' if result['accepted'] else 'rejected',actual_gripper=q,physical_open_ratio=ratio,actual_object_poses=poses,source_geometry=metadata,source_velocities=velocities,contact=contacts,fresh_positive_finger_touches=touch,reference_is_none=True,previous_held_label=skills.held_label,absence_of_events_not_used_as_separation_proof=True)
    except Exception as error:result.update(accepted=False,status='unknown',error=repr(error))
    result.update(physics_counter_before=before,physics_counter_after=int(skills.execute.counter()),geometry_wall_seconds=time.monotonic()-started)
    if result['physics_counter_after']!=before:result.update(accepted=False,status='unknown',error='counter_changed_during_release_evidence')
    return result
