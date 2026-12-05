"""Pure reset-geometry order proxy; no forced arm, planning, physics or case IDs."""
import math

def validate_transfer_plan(plan,labels=('bowl0','bowl1','bowl2')):
    if not isinstance(plan,(list,tuple)) or len(plan)!=2:raise ValueError('two-step transfer plan required')
    if any(not isinstance(step,(list,tuple)) or len(step)!=2 for step in plan):raise ValueError('source/support pair required')
    first,second=[list(step) for step in plan]
    if second[1]!=first[0] or len(set(first+second))!=3 or set(first+second)!=set(labels):raise ValueError('plan must stack three distinct labels in a chain')
    return [first,second]

def select_order(object_xy,target_arm_base_xy):
    if len(object_xy)!=3 or not target_arm_base_xy:raise ValueError('three objects and target arms required')
    objects={str(k):tuple(float(x) for x in v) for k,v in object_xy.items()}
    arms={str(k):tuple(float(x) for x in v) for k,v in target_arm_base_xy.items()}
    if any(len(v)!=2 or not all(math.isfinite(x) for x in v) for v in list(objects.values())+list(arms.values())):raise ValueError('finite XY pairs required')
    distance=lambda a,b:math.hypot(a[0]-b[0],a[1]-b[1])
    references={}
    for source,xy in sorted(objects.items()):
        arm=min(arms,key=lambda a:(distance(xy,arms[a]),a))
        references[source]={'arm':arm,'pickup_proxy_distance_m':distance(xy,arms[arm]),'base_xy':list(arms[arm])}
    candidates=[]
    for bottom,xy in sorted(objects.items()):
        delivery=[{'source':s,'reference_arm':references[s]['arm'],'delivery_distance_m':distance(arms[references[s]['arm']],xy)} for s in sorted(objects) if s!=bottom]
        score=[max(x['delivery_distance_m'] for x in delivery),sum(x['delivery_distance_m'] for x in delivery),bottom]
        ordered=sorted(delivery,key=lambda x:(-x['delivery_distance_m'],x['source']))
        plan=[[ordered[0]['source'],bottom],[ordered[1]['source'],ordered[0]['source']]]
        candidates.append({'bottom':bottom,'delivery':delivery,'score_max_sum_label':score,'transfer_plan':plan})
    selected=min(candidates,key=lambda c:tuple(c['score_max_sum_label']))
    return {'rule':'nearest pickup arm reference; min(max delivery,sum delivery,stable bottom label); larger delivery first low layer',
        'object_xy':{k:list(v) for k,v in objects.items()},'target_arm_base_xy':{k:list(v) for k,v in arms.items()},
        'reference_arms':references,'candidates':candidates,'bottom':selected['bottom'],
        'transfer_plan':validate_transfer_plan(selected['transfer_plan'],labels=tuple(objects)),
        'arm_choice_is_proxy_only':True,'reachability_or_collision_guaranteed':False}


def fixed_bottom_order(object_xy,target_arm_base_xy,bottom):
    if bottom not in object_xy:raise ValueError('fixed bottom absent')
    # Same distance proxy as select_order; only use the prescribed bottom row.
    all_scores=select_order(object_xy,target_arm_base_xy)
    fixed=next(c for c in all_scores['candidates'] if c['bottom']==bottom)
    return {'bottom':bottom,'transfer_plan':fixed['transfer_plan'],'reference_arms':all_scores['reference_arms'],
        'delivery':fixed['delivery'],'object_xy':all_scores['object_xy'],'target_arm_base_xy':all_scores['target_arm_base_xy'],'bottom_reselected':False,'arm_choice_is_proxy_only':True}
