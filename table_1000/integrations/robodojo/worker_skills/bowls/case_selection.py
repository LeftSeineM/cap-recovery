"""Frozen development-case identity and native seed mapping; no simulator imports."""
import hashlib
import json
from pathlib import Path
import re

MANIFEST_SHA256 = '0499356dd0d35f34b48a8bc3a18d1dceb3c99653c766e9a34f8aa8d1ddc5e706'
INVENTORY_SHA256 = '6ee65e5251f6b88fe6a34f692ec57c73b83d6fecc413df3307e326a41e8b5fec'
MODEL10_SHA256 = 'cc8ad8ca44c288f8887f0b344ddee3fc01d90aa5bd4da9e433caba6cb3909ba5'


ASSET_GEOMETRY = {
    10: dict(asset_sha256=MODEL10_SHA256, asset_relative_path='Assets/Object/RoboDojo/Rigid/bowl/00010/object.usdz', rim_profile_file='rim_profiles.json', relocation_geometry_file='relocation_geometry.json', profile_z_m=.020),
    1: dict(asset_sha256='86bfd510726f18e6db20d421ee6cdbeabd8c7aaa84c1c579d55d7c3dc671a727', asset_relative_path='Assets/Object/RoboDojo/Rigid/bowl/00001/object.usdz', rim_profile_file='rim_profiles_model1.json', relocation_geometry_file='relocation_geometry_model1.json', profile_z_m=0.024928283765912055),
    2: dict(asset_sha256='7d470f07fe87b02b323c4b0e87a59913f3766b06b48058051332370ae0bcdd73', asset_relative_path='Assets/Object/RoboDojo/Rigid/bowl/00002/object.usdz', rim_profile_file='rim_profiles_model2.json', relocation_geometry_file='relocation_geometry_model2.json', profile_z_m=0.024928283765912055),
    3: dict(asset_sha256='f99d6ce01a551e1d04664232aa7647701912f9b4da881e84c22d2f1c637595b7', asset_relative_path='Assets/Object/RoboDojo/Rigid/bowl/00003/object.usdz', rim_profile_file='rim_profiles_model3.json', relocation_geometry_file='relocation_geometry_model3.json', profile_z_m=0.025000001573089906),
    5: dict(asset_sha256='83698d648317ccbb96b68a4948361d392684ec0a293b4aa3a0ba7cdcfbb0d560', asset_relative_path='Assets/Object/RoboDojo/Rigid/bowl/00005/object.usdz', rim_profile_file='rim_profiles_model5.json', relocation_geometry_file='relocation_geometry_model5.json', profile_z_m=0.024909592121839522),
    7: dict(asset_sha256='bbc09f450a687e5dbc46ec6e8fe4a3217b0f593facea011ea2b576d47b835ff3', asset_relative_path='Assets/Object/RoboDojo/Rigid/bowl/00007/object.usdz', rim_profile_file='rim_profiles_model7.json', relocation_geometry_file='relocation_geometry_model7.json', profile_z_m=0.024999999904038565),
}

def geometry_for_models(model_ids):
    if len(model_ids) != 3 or len(set(model_ids)) != 1 or model_ids[0] not in ASSET_GEOMETRY:
        raise ValueError('unadapted_bowl_geometry: require three homogeneous model1, model2, model3, model5, model7 or model10 bowls')
    return dict(geometry_model_id=model_ids[0], **ASSET_GEOMETRY[model_ids[0]])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_case(manifest_path, case_id, inventory_path=None, bank=None, layout=None, expected_sha=None):
    manifest_path = Path(manifest_path)
    if sha(manifest_path) != MANIFEST_SHA256:
        raise ValueError('frozen development manifest SHA mismatch')
    manifest = json.loads(manifest_path.read_bytes())
    inventory_path = Path(inventory_path) if inventory_path else manifest_path.with_name('inventory_raw.json')
    if sha(inventory_path) != INVENTORY_SHA256 or manifest['inventory_sha256'] != INVENTORY_SHA256:
        raise ValueError('frozen official inventory SHA mismatch')
    inventory = json.loads(inventory_path.read_bytes())
    if manifest['task_name'] != 'stack_bowls' or manifest['count'] != 20:
        raise ValueError('wrong frozen development suite')
    matches = [e for e in manifest['entries'] if e['case_id'] == case_id]
    if len(matches) != 1:
        raise ValueError('case-id must select exactly one frozen entry')
    case = dict(matches[0])
    if case['task_name'] != 'stack_bowls' or case['config_name'] != 'arx_x5':
        raise ValueError('task/config mismatch')
    if case['bank'] != case['eval_cfg_seed'] or case['layout_index'] != case['official_reset_seed_index']:
        raise ValueError('manifest seed roles inconsistent')
    for supplied, selected, name in [(bank, case['bank'], 'bank'), (layout, case['layout_index'], 'layout'),
                                      (expected_sha, case['layout_source_sha256'], 'layout SHA')]:
        if supplied is not None and supplied != selected:
            raise ValueError('caller cannot override frozen '+name)
    banks = [x for x in inventory['banks'] if x['task'] == 'stack_bowls'
             and x['config_name'] == 'arx_x5' and int(x['bank']) == case['bank']]
    if len(banks) != 1:
        raise ValueError('inventory bank mismatch')
    rows = banks[0]['rows']
    # The index is enumeration order, never assumed equal to the numeric filename suffix.
    names = sorted((x['file'] for x in rows), key=lambda name: int(Path(name).stem.rsplit('_', 1)[1]))
    index = case['layout_index']
    if index < 0 or index >= len(names) or names[index] != case['layout_file']:
        raise ValueError('frozen inventory enumeration mismatch')
    row = next(r for r in rows if r['file'] == names[index])
    if row['sha256'] != case['layout_source_sha256'] or row['bowl_asset_indices'] != case['model_ids']:
        raise ValueError('inventory SHA/model mismatch')
    geometry = geometry_for_models(case['model_ids'])
    case.update(manifest_sha256=MANIFEST_SHA256, inventory_sha256=INVENTORY_SHA256,
                bank_layout_filenames=names, bootstrap_sim_seed=0, **geometry)
    return case


def native_sorted_layouts(directory):
    pattern = re.compile(r'stack_bowls_\d+\.json')
    return sorted((p for p in Path(directory).iterdir() if pattern.fullmatch(p.name)),
                  key=lambda p: int(p.stem.rsplit('_', 1)[1]))


def verify_layout(repo, case):
    directory = Path(repo)/'Assets/Eval_Layout/RoboDojo/arx_x5'/str(case['bank'])
    paths = native_sorted_layouts(directory)
    if [p.name for p in paths] != case['bank_layout_filenames']:
        raise ValueError('actual official bank directory differs from frozen enumeration')
    selected = paths[case['layout_index']]
    if selected.name != case['layout_file'] or sha(selected) != case['layout_source_sha256']:
        raise ValueError('selected official layout SHA mismatch')
    data = json.loads(selected.read_bytes())
    bowls = data.get('Rigid', {}).get('bowl', [])
    if sorted((x.get('label'), x.get('category_idx')) for x in bowls) != [(label, case['geometry_model_id']) for label in ('bowl0', 'bowl1', 'bowl2')]:
        raise ValueError('actual layout differs from selected homogeneous adapted bowl model')
    return selected


def verify_native_selection(env, case, path, after_reset=False):
    native = Path(env.seed_manager.seed_info[case['layout_index']]['scene_layout'])
    if native.resolve() != Path(path).resolve() or sha(native) != case['layout_source_sha256']:
        raise ValueError('native seed_info selected different official layout')
    if int(env.seed_manager.eval_seed) != case['bank']:
        raise ValueError('native SeedManager bank drift')
    if after_reset and list(env.env_seeds) != [case['layout_index']]:
        raise ValueError('actual reset env_seeds mismatch')
    return {'case_id': case['case_id'], 'bank': case['bank'], 'layout_index': case['layout_index'],
            'bootstrap_sim_seed': 0, 'actual_env_seeds': list(env.env_seeds) if after_reset else None,
            'native_scene_layout': str(native), 'layout_sha256': sha(native), 'model_ids': case['model_ids']}


def validate_checkpoint_case(manifest, case, current_runtime_hashes):
    for key, expected in [('task', case['task_name']), ('config_name', case['config_name']),
                          ('bank', case['bank']), ('layout', case['layout_index'])]:
        if manifest.get(key) != expected:
            raise ValueError('diagnostic checkpoint source '+key+' mismatch or unknown')
    refs = manifest.get('original_job_references_sha256', {})
    if refs.get('official_layout.json') != case['layout_source_sha256']:
        raise ValueError('diagnostic checkpoint source layout SHA mismatch')
    if manifest.get('asset_sha256') != case['asset_sha256']:
        raise ValueError('diagnostic checkpoint asset SHA mismatch or unknown')
    source = manifest.get('source_sha256', {})
    if any(source.get(name) != digest for name, digest in current_runtime_hashes.items()):
        raise ValueError('checkpoint runtime compatibility unknown; no implicit cross-version restore')
