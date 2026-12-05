"""CPU PhysX reports: copied raw facts, no held classifier or physics stepping."""
import json,time,hashlib
import numpy as np
from transforms3d.quaternions import quat2mat,mat2quat
from pathlib import Path
from table_lift_evidence import SupportContactState,audit_value,collision_meshes,cache_body_geometry,table_surface,signed_clearance

class ContactJournal:
    def __init__(self,output,dt,counter,action_counter,decode_path):
        self.out=Path(output);self.dt=float(dt);self.counter=counter;self.action_counter=action_counter;self.decode=decode_path
        self.support=SupportContactState();self.labels={};self.pending=[];self.last={};self.seq=0;self.clock_index=0;self.clock_time=0.;self.epoch=0
        self.subscription=self.clock=None;self.last_clock=None;self.errors=0;self.action_start_seq=0
    def label(self,path):
        for root in sorted(self.labels,key=len,reverse=True):
            if path==root or path.startswith(root+'/'):return self.labels[root]
        return {'kind':'unmapped','path':path}
    def on_step(self,dt):
        self.clock_index+=1;self.clock_time+=float(dt)
        self.last_clock=dict(index=self.clock_index,time_s=self.clock_time,reported_dt_s=float(dt),counter=int(self.counter()),monotonic=time.monotonic())
    def on_report(self,headers,data):
        try:
            for h in headers:
                actors=[self.decode(h.actor0),self.decode(h.actor1)]
                colliders=[self.decode(h.collider0),self.decode(h.collider1)]
                labels=[self.label(c) if self.label(c)['kind']!='unmapped' else self.label(a) for a,c in zip(actors,colliders)]
                if not any(x['kind'] in ('finger_body','bowl_body') for x in labels):continue
                points=[]
                for p in data[int(h.contact_data_offset):int(h.contact_data_offset)+int(h.num_contact_data)]:
                    points.append(dict(position=[float(p.position[k]) for k in range(3)],normal=[float(p.normal[k]) for k in range(3)],
                        separation=float(p.separation),impulse_ns=[float(p.impulse[k]) for k in range(3)]))
                self.seq+=1
                row=dict(kind='raw_contact_report',event_id=self.seq,epoch=self.epoch,actors=actors,colliders=colliders,labels=labels,
                    event_type=str(h.type),stage_id=(int(h.stage_id) if getattr(h,'stage_id',None) is not None else None),points=points,
                    physics_counter_at_callback=int(self.counter()),native_action_counter=int(self.action_counter()),
                    observer_clock_at_callback=self.last_clock,monotonic=time.monotonic(),physics_dt_s=self.dt,
                    measurement='CPU contact report; finger-body/source-solid and bowl-support evidence are distinct, not calibrated force')
                self.pending.append(row);self.last[tuple(colliders)]=row;self.support.on_report(row)
        except Exception as e:
            self.errors+=1;self.pending.append(dict(kind='contact_callback_error',epoch=self.epoch,error=repr(e),monotonic=time.monotonic(),counter=int(self.counter())))
    def flush(self):
        if self.pending:
            rows,self.pending=self.pending,[]
            with (self.out/'raw_contacts.jsonl').open('a',encoding='utf8') as stream:
                for row in rows:stream.write(json.dumps(row)+'\n')
    def begin_action(self):self.action_start_seq=self.seq
    def snapshot(self):
        self.flush();now=int(self.counter());at=time.monotonic()
        known=[]
        for row in self.last.values():
            age=now-row['physics_counter_at_callback']
            known.append(dict(event_id=row['event_id'],colliders=row['colliders'],labels=row['labels'],last_event_type=row['event_type'],
                last_seen_counter=row['physics_counter_at_callback'],counter_age=age,age_s_from_counter=age*self.dt if age>=0 else None,
                monotonic_age_s=at-row['monotonic'],epoch=row['epoch'],points=row['points'],
                new_report_in_this_action_window=row['event_id']>self.action_start_seq))
        return dict(status='configured_cpu_reports',epoch=self.epoch,report_count=self.seq,callback_errors=self.errors,
            fresh_report_count_since_action_begin=self.seq-self.action_start_seq,clock=self.last_clock,current_counter=now,last_known=known,
            support_pair_states=self.support.audit(),
            freshness_semantics='last-known reports with explicit age; not a current/continuous dual-finger-contact assertion',
            callback_clock_order='unknown; raw contact and clock counters/times kept independently')
    def new_epoch(self,label):
        self.flush();self.epoch+=1;self.last.clear();self.action_start_seq=self.seq;self.support.reset(self.epoch)
        with (self.out/'raw_contacts.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(kind='epoch',epoch=self.epoch,label=label,counter=int(self.counter()),monotonic=time.monotonic()))+'\n')
    def close(self):
        self.flush();self.subscription=self.clock=None

class CpuContactObserver(ContactJournal):
    def __init__(self,env,output):
        import carb.settings,omni.usd
        from omni.physx import get_physx_interface,get_physx_simulation_interface
        from pxr import PhysicsSchemaTools,PhysxSchema,UsdPhysics
        self.env=env;self.stage=omni.usd.get_context().get_stage();self.UsdPhysics=UsdPhysics;self.PhysxSchema=PhysxSchema
        super().__init__(output,env.dt,lambda:int(env.sim.unwrapped._sim_step_counter),lambda:int(env.take_action_cnt[0]),lambda x:str(PhysicsSchemaTools.intToSdfPath(x)))
        self.settings=carb.settings.get_settings();self.setting_before=self.settings.get('/physics/disableContactProcessing')
        cache_path=Path(__file__).with_name('finger_solids.json')
        if hashlib.sha256(cache_path.read_bytes()).hexdigest()!='9fcf09bcfdabd3b2832d5b01de295c58e382bae394bf624dc20f006449e59093':raise RuntimeError('source finger solids cache SHA drift')
        self.solids=json.loads(cache_path.read_text(encoding='utf8'))
        self.source_solid_paths={}
        for link,data in self.solids['links'].items():
            self.source_solid_paths[link]=str(Path(data['source_stl']).resolve())
            if hashlib.sha256(Path(data['source_stl']).read_bytes()).hexdigest()!=data['source_stl_sha256']:raise RuntimeError('actual source finger STL drift')
        self.finger_views={}
        self.fingers={};mapping=[]
        for robot,key in zip(env.robot_manager.robot_list,env.robot_manager.robot_key):
            if robot.type!='target':continue
            names=list(key.body_names);paths=list(key.root_physx_view.link_paths[0])
            if len(names)!=len(paths):raise RuntimeError('actual PhysX body-name/path map length mismatch')
            by_name=dict(zip(names,paths))
            for name in ('link7','link8'):
                path=str(by_name[name]);prim=self.stage.GetPrimAtPath(path)
                if not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):raise RuntimeError('actual finger rigid body missing '+path)
                label=dict(kind='finger_body',arm=robot.arm_name,link=name,actual_path=path)
                self.fingers[path]=label;mapping.append(label)
                self.finger_views[path]=(key, names.index(name))
        if len(self.fingers)!=4:raise RuntimeError('requires exactly four actual X5 finger bodies')
        self.labels.update(self.fingers);self.bind_bowls();self.bind_table()
        self.body_geometry_cache={}
        self.protected_before=self.protected_state()
        before=[]
        for path in self.report_bodies:
            prim=self.stage.GetPrimAtPath(path);had=prim.HasAPI(PhysxSchema.PhysxContactReportAPI)
            api=PhysxSchema.PhysxContactReportAPI(prim) if had else PhysxSchema.PhysxContactReportAPI.Apply(prim)
            before.append(dict(path=path,report_api_before=had,threshold_before=api.GetThresholdAttr().Get()))
            api.CreateThresholdAttr().Set(0.)
        self.settings.set_bool('/physics/disableContactProcessing',False)
        self.protected_after=self.protected_state()
        config=dict(source_solid_resolved_paths=self.source_solid_paths,source_solid_cache_sha256='9fcf09bcfdabd3b2832d5b01de295c58e382bae394bf624dc20f006449e59093',fingers=mapping,labels=self.labels,report_before=before,report_after=[dict(path=p,threshold=PhysxSchema.PhysxContactReportAPI(self.stage.GetPrimAtPath(p)).GetThresholdAttr().Get()) for p in self.report_bodies],table_geometry=self.table_metadata,offset_provenance=self.offset_provenance(),
            disableContactProcessing_before=self.setting_before,disableContactProcessing_after=self.settings.get('/physics/disableContactProcessing'),
            protected_before=self.protected_before,protected_after=self.protected_after,protected_attributes_equal=self.protected_before==self.protected_after,
            possible_cost='CPU report processing/copy/IO; bitwise trajectory equivalence unproven',physical_parameters_changed_by_module='none beyond authorized report API/threshold and processing setting')
        (self.out/'contact_configuration.json').write_text(json.dumps(config,indent=2),encoding='utf8')
        if not config['protected_attributes_equal'] or config['disableContactProcessing_after'] is not False:raise RuntimeError('contact configuration unexpected protected-state change')
        self.subscription=get_physx_simulation_interface().subscribe_contact_report_events(self.on_report)
        self.clock=get_physx_interface().subscribe_physics_step_events(self.on_step)
        if self.subscription is None or self.clock is None:raise RuntimeError('contact subscriptions missing')
    def bind_bowls(self):
        lm=self.env.scene_manager.layout_manager
        self.labels=dict(self.fingers);self.bowls={}
        for label in ('bowl0','bowl1','bowl2'):
            name=lm.get_instance_name(0,label);obj=lm.get_scene_object(0,name)
            path=str(obj.prim_path if hasattr(obj,'prim_path') else obj._prim_path)
            prim=self.stage.GetPrimAtPath(path)
            if not prim.IsValid() or not prim.HasAPI(self.UsdPhysics.RigidBodyAPI):raise RuntimeError('actual bowl rigid body missing '+label+' '+path)
            self.labels[path]=dict(kind='bowl_body',label=label,instance=name,actual_path=path);self.bowls[label]=(path,obj)
        (self.out/'contact_actual_prim_mapping.json').write_text(json.dumps(self.labels,indent=2),encoding='utf8')
    def bind_table(self):
        table=self.env.scene_manager._tables[0]
        self.table_root=str(table.prim_path if hasattr(table,'prim_path') else table._prim_path)
        if not table.is_static:raise RuntimeError('unsupported_dynamic_table_evidence')
        self.table_meshes=collision_meshes(self.stage,self.table_root)
        self.table_collision_paths={path for path,_ in self.table_meshes}
        self.table_metadata=table_surface(self.stage,self.table_meshes)
        self.env_origin=array_origin=self.env.scene_manager.env_origins[0]
        self.env_origin=np.asarray(array_origin.detach().cpu().numpy() if hasattr(array_origin,'detach') else array_origin,dtype=float)
        height=float(self.env.scene_manager.layout_manager.table_info[0]['height'])
        if self.env_origin.shape!=(3,) or not np.isfinite(self.env_origin).all() or abs(self.table_metadata['tabletop_world_z_m']-(height+self.env_origin[2]))>1e-6:
            raise RuntimeError('unsupported_table_world_env_coordinate_mapping')
        for path in self.table_collision_paths:self.labels[path]=dict(kind='table_collision',actual_path=path,table_root=self.table_root)
        self.report_bodies=list(self.fingers)+[path for path,obj in self.bowls.values()]
        self.table_metadata.update(table_root=self.table_root,env_origin_world_translation=self.env_origin.tolist(),coordinate_rule='source skills.object_pose is env-relative; add envOrigin once for world Table comparison')
        (self.out/'contact_actual_prim_mapping.json').write_text(json.dumps(self.labels,indent=2),encoding='utf8')

    def offset_provenance(self):
        rows=[]
        for root in [path for path,obj in self.bowls.values()]+[self.table_root]:
            for path,_ in collision_meshes(self.stage,root):
                prim=self.stage.GetPrimAtPath(path);row=dict(path=path)
                for name in ('physxCollision:contactOffset','physxCollision:restOffset'):
                    attr=prim.GetAttribute(name)
                    row[name]=dict(value=audit_value(attr.Get()) if attr.IsValid() else None,authored=bool(attr.IsValid() and attr.HasAuthoredValueOpinion()),effective_auto_value_known=False)
                rows.append(row)
        return dict(colliders=rows,schema_meaning='-inf means auto/default: contact by shape extent, rest suitable/rigid0; no effective skin inferred; attributes only read')

    def table_lift_proof(self,bowl,object_pose):
        self.flush();before=int(self.counter())
        try:
            if self.settings.get('/physics/disableContactProcessing') is not False or self.subscription is None or self.clock is None:raise RuntimeError('report_subscription_or_processing_not_available')
            body,obj=self.bowls[bowl]
            def enabled(path):
                prim=self.stage.GetPrimAtPath(path)
                return bool(prim.IsValid() and prim.HasAPI(self.UsdPhysics.CollisionAPI) and self.UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
            def valid_pair(pair):
                if not all(enabled(path) for path in pair['colliders']):return False
                prim=self.stage.GetPrimAtPath(body)
                return bool(prim.IsValid() and prim.HasAPI(self.UsdPhysics.RigidBodyAPI) and self.UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() and prim.HasAPI(self.PhysxSchema.PhysxContactReportAPI) and self.PhysxSchema.PhysxContactReportAPI(prim).GetThresholdAttr().Get()==0.)
            table_prim=self.stage.GetPrimAtPath(self.table_root)
            if not table_prim.IsValid() or (table_prim.HasAPI(self.UsdPhysics.RigidBodyAPI) and self.UsdPhysics.RigidBodyAPI(table_prim).GetRigidBodyEnabledAttr().Get()):raise RuntimeError('table_not_currently_static')
            current_table=table_surface(self.stage,self.table_meshes)
            if not all(enabled(p) for p in self.table_collision_paths):raise RuntimeError('table_collision_disabled_or_missing')
            if bowl not in self.body_geometry_cache:
                scale=obj.get_local_scale();scale=scale.detach().cpu().numpy() if hasattr(scale,'detach') else scale
                self.body_geometry_cache[bowl]=cache_body_geometry(self.stage,body,scale)
            vertices,metadata=self.body_geometry_cache[bowl]
            geometry=signed_clearance(vertices,object_pose,self.env_origin,current_table['tabletop_world_z_m'])
            report=self.support.evaluate(bowl,before,valid_pair,self.errors)
            clock_ok=self.last_clock is not None and self.last_clock['counter']==before
            after=int(self.counter());unchanged=before==after
            proven=bool(report['table_report_release_proven'] and geometry['signed_source_clearance_m']>0. and clock_ok and unchanged)
            return dict(status='proven' if proven else ('unsupported_observation_precondition' if not report['observation_precondition_met'] else 'not_proven'),release_proven=proven,geometry=geometry,source_geometry_metadata=metadata,current_table=current_table,report_evidence=report,physics_counter_before=before,physics_counter_after=after,read_did_not_step=unchanged,clock_at_query=self.last_clock,clock_matches_current=clock_ok,offset_provenance=self.offset_provenance(),classification_scope='table-supported-source finite adapter; source clearance is not cooked/skin proof; explicit report LOST and unchanged current collider identity required')
        except Exception as error:
            return dict(status='unknown',release_proven=False,error=repr(error),physics_counter_before=before,physics_counter_after=int(self.counter()),classification_scope='observation failure/unsupported; not proven grasp loss')

    def protected_state(self):
        # Report API fields are the authorized difference; retain actual authored
        # physics/material/drive/solver/sleep/stabilization fields unchanged.
        answer={'dt':self.env.dt,'attributes':{}}
        roots=list(self.fingers)+[p for p,v in self.labels.items() if v['kind']=='bowl_body']+[self.table_root]
        for prim in self.stage.Traverse():
            path=str(prim.GetPath())
            relevant=any(path==r or path.startswith(r+'/') for r in roots) or prim.HasAPI(self.UsdPhysics.MaterialAPI) or prim.GetTypeName()=='PhysicsScene' or 'Joint' in prim.GetTypeName()
            if not relevant:continue
            attrs={a.GetName():str(a.Get()) for a in prim.GetAttributes() if a.GetName().startswith(('physics:','physx')) and not a.GetName().startswith('physxContactReport:')}
            if attrs:answer['attributes'][path]=attrs
        return answer
    def after_reset(self):
        self.bind_bowls();self.bind_table();self.body_geometry_cache={}
        for path in self.report_bodies:
            prim=self.stage.GetPrimAtPath(path)
            if not prim.IsValid() or not prim.HasAPI(self.PhysxSchema.PhysxContactReportAPI) or self.PhysxSchema.PhysxContactReportAPI(prim).GetThresholdAttr().Get()!=0.:
                raise RuntimeError('body report configuration lost across reset '+path)
        if self.settings.get('/physics/disableContactProcessing') is not False:raise RuntimeError('contact processing disabled across reset')
        self.new_epoch('official_reset_complete; no inherited last-known contact facts')

    def measured_finger_contacts(self,arm,bowl):
        """Strict current final-physics reports + teacher source-solid fallback."""
        self.flush();current=int(self.counter());facts=[];accepted={link:False for link in ('link7','link8')}
        poses={}
        for path,label in self.fingers.items():
            if label['arm']!=arm:continue
            asset,index=self.finger_views[path]
            raw=asset.root_physx_view.get_link_transforms()[0,index]
            raw=raw.detach().cpu().numpy() if hasattr(raw,'detach') else np.asarray(raw)
            # Installed ArticulationData:594-595 converts this xyzw view to wxyz.
            poses[path]=(raw[:3].copy(),quat2mat(raw[[6,3,4,5]]))
        for row in self.last.values():
            for side,label in enumerate(row['labels']):
                other=row['labels'][1-side]
                if label.get('kind')!='finger_body' or label.get('arm')!=arm or other.get('kind')!='bowl_body' or other.get('label')!=bowl:continue
                path=label['actual_path'];link=label['link'];t,R=poses[path]
                equations=np.asarray(self.solids['links'][link]['equations'],dtype=float)
                fresh=(row['physics_counter_at_callback']==current and row['event_id']>self.action_start_seq)
                live='LOST' not in row['event_type'].upper();points=[]
                for point in row['points']:
                    local=(np.asarray(point['position'])-t)@R
                    distance=float(np.max(local@equations[:,:3].T+equations[:,3]))
                    inside=distance<=self.solids['CONTACT_TOLERANCE_m']
                    touching=point['separation']<.0005
                    points.append(dict(world=point['position'],finger_local=local.tolist(),max_halfspace_distance_m=distance,source_solid=bool(inside),separation_m=point['separation'],touch=bool(touching)))
                    if fresh and live and inside and touching:accepted[link]=True
                facts.append(dict(link=link,event_id=row['event_id'],event_type=row['event_type'],callback_counter=row['physics_counter_at_callback'],current_counter=current,
                    same_final_physics_step=fresh,new_in_native_action=row['event_id']>self.action_start_seq,clock_at_callback=row['observer_clock_at_callback'],current_clock=self.last_clock,
                    actual_link_world_pose_xyzw=np.r_[t, mat2quat(R)[[1,2,3,0]]].tolist(),points=points))
        return dict(contacts=accepted,both_finger_source_solid_contact=all(accepted.values()),facts=facts,
            source='teacher Hand.on_pad no-explicit-pad source-solid fallback; not pad identification',touch_separation_m=.0005,source_solid_tolerance_m=self.solids['CONTACT_TOLERANCE_m'],
            freshness='same native action window AND callback physics counter equals final current counter; missing/stale/LOST rejected',
            expected_gap=None,closed_past_collision_surfaces=None,teacher_full_closure_verified=False)
