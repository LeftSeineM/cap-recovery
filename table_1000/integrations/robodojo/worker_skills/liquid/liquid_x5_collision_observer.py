"""Read the right arm's native cooked collision parts without advancing physics."""

import json
from pathlib import Path
import re


LINKS = ('link3', 'link4', 'link5', 'link6')


def capture(env, out, asset_sha256):
    report = {
        'status': 'unavailable', 'native_step': int(env.take_action_cnt[0]),
        'arm': 'right_arm', 'asset_sha256': asset_sha256, 'links': {},
    }
    try:
        import omni.usd
        from omni.physx import get_physx_cooking_interface
        from pxr import Gf, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics, UsdUtils

        manager = env.robot_manager
        robot = manager.get_robot_by_arm_name(report['arm'])
        articulation = manager.robot_key[manager.robot_list.index(robot)]
        expression = re.compile(articulation.cfg.prim_path)
        stage = omni.usd.get_context().get_stage()
        assert UsdGeom.GetStageMetersPerUnit(stage) == 1 and str(UsdGeom.GetStageUpAxis(stage)) == 'Z'
        root, = [prim for prim in stage.Traverse() if expression.fullmatch(str(prim.GetPath()))]
        report['articulation_root'] = str(root.GetPath())
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        cook = get_physx_cooking_interface()
        cache = UsdGeom.XformCache()

        for name in LINKS:
            link = root.GetChild(name)
            assert link, name
            blockers = [prim for prim in Usd.PrimRange(link, Usd.TraverseInstanceProxies())
                        if prim.HasAPI(UsdPhysics.CollisionAPI)
                        and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False]
            assert blockers and all(prim.IsA(UsdGeom.Mesh) for prim in blockers), name
            inverse = cache.GetLocalToWorldTransform(link).GetInverse()
            colliders = []
            report['links'][name] = colliders
            for prim in blockers:
                relative = cache.GetLocalToWorldTransform(prim) * inverse
                row = {'prim': str(prim.GetPath()), 'approximation': prim.GetAttribute('physics:approximation').Get()}
                colliders.append(row)

                def ready(result, hulls):
                    row['result'] = str(result)
                    row['convex_parts'] = [
                        [[float(coordinate) for coordinate in relative.Transform(
                            Gf.Vec3d(float(vertex.x), float(vertex.y), float(vertex.z)))]
                         for vertex in hull.vertices]
                        for hull in hulls
                    ]

                cook.request_convex_collision_representation(
                    stage_id=stage_id, collision_prim_id=PhysicsSchemaTools.sdfPathToInt(str(prim.GetPath())),
                    run_asynchronously=False, on_result=ready,
                )
                assert row.get('result') == 'PhysxCollisionRepresentationResult.RESULT_VALID', row['prim']
                assert row['convex_parts'] and all(len(part) >= 4 for part in row['convex_parts']), row['prim']
        report['status'] = 'recorded'
    except Exception as error:
        report['error'] = repr(error)

    assert int(env.take_action_cnt[0]) == report['native_step']
    (Path(out) / 'native_x5_collision_geometry.json').write_text(
        json.dumps(report, indent=2) + '\n', encoding='utf8')
    return report['status']
