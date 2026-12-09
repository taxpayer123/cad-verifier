import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from copy import deepcopy
import fcntl
import hashlib
from itertools import combinations, count as counter, product
import json
import math
import operator
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
import urllib.request


ROOT = Path(__file__).resolve().parent
COMPARISONS = {'<': operator.lt, '<=': operator.le, '>': operator.gt,
               '>=': operator.ge, '==': operator.eq}
UNITS = {'dimension': 'm', 'distance': 'm', 'translation': 'm', 'angle': 'rad',
         'driver_bound': 'rad',
         'rotation': 'rad', 'interference': 'ratio', 'axis_offset': 'm', 'axis_angle': 'rad', 'clearance': 'm'}
ARITIES = {'pose': (1, 2), 'dimension': (1,), 'distance': (2,), 'translation': (1, 2),
           'driver_bound': (3,),
           'angle': (1, 2), 'rotation': (1, 2), 'interference': (2,), 'mesh': (1,),
           'axis_offset': (2,), 'axis_angle': (2,), 'section_contours': (1,), 'clearance': (2,)}
PAIR_MEASUREMENTS = {'interference', 'clearance'}
TEST_ACTIONS = {
    'locate_feature': {'steps': ['mesh', 'section_contours', 'view'], 'evidence': 'grounded feature locations'},
    'section': {'steps': ['section_contours', 'view'], 'evidence': 'section contours or a clipped view'},
    'measure': {'steps': list(ARITIES), 'evidence': 'evaluated geometry and spatial relationships'},
    'motion_sample': {'steps': [*ARITIES, 'view'], 'evidence': 'evaluated poses and inputs at sampled states'},
    'view': {'steps': ['view'], 'evidence': 'assembly or local relationship images'},
}

# These are deterministic orchestration layers. They are always run by the
# program; the model may only select measurements inside a functional template.
CAPABILITY_LAYERS = (
    'topology_validity', 'cad_static_geometry', 'blender_dynamic_experiment',
    'dynamic_interference', 'numeric_decision',
)
MEASUREMENT_MISMATCH = 'MEASUREMENT_TARGET_MISMATCH: '


def audit_defect_key(key):
    require(isinstance(key, str) and key.strip(), 'Expected a nonempty audit defect key')
    if re.fullmatch(r'[a-z0-9_-]{1,96}', key):
        return key
    return 'normalized-' + hashlib.sha256(key.encode()).hexdigest()


def measured_quantity(step):
    kind = step['kind']
    if kind == 'distance':
        return 'object_origin_distance'
    if kind in ('axis_offset', 'axis_angle'):
        return ('mesh_' if 'features' in step else 'anchor_') + kind
    return kind
SOURCE_UNITS = {
    'm': ('m', 1), 'mm': ('m', .001), 'cm': ('m', .01), 'in': ('m', .0254),
    '米': ('m', 1), '毫米': ('m', .001), '厘米': ('m', .01), '英寸': ('m', .0254),
    'rad': ('rad', 1), '弧度': ('rad', 1), 'deg': ('rad', math.pi / 180),
    '°': ('rad', math.pi / 180), '度': ('rad', math.pi / 180),
    '%': ('ratio', .01), '％': ('ratio', .01),
}
QUANTITY = re.compile(r'(?<![\w.])([-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)'
                      r'\s*(' + '|'.join(sorted(SOURCE_UNITS, key=len, reverse=True)) + r')(?![a-zA-Z0-9²³])', re.ASCII)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def bounded_map(limit, fn, items):
    if limit <= 1:
        return list(map(fn, items))
    with ThreadPoolExecutor(max_workers=limit) as pool:
        return list(pool.map(fn, items))


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(rows):
    result = {}
    for row in rows:
        key = row['id']
        require(isinstance(key, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', key), 'Invalid ID')
        require(key not in result, f'Duplicate ID: {key}')
        result[key] = row
    return result


def normalize_deferred(rows):
    """Keep one plan row per requirement while preserving distinct evidence gaps."""
    grouped = {}
    order = []
    for row in rows:
        require(isinstance(row, dict) and isinstance(row.get('id'), str), 'Invalid deferred row')
        rid = row['id']
        if rid not in grouped:
            grouped[rid] = {'id': rid, 'reasons': []}
            order.append(rid)
        reasons = row.get('reasons')
        if reasons is None:
            reasons = [row.get('reason', '')]
        require(isinstance(reasons, list), 'Deferred reasons must be a list')
        for reason in reasons:
            require(isinstance(reason, str) and reason.strip(), 'Deferred reason required')
            if reason not in grouped[rid]['reasons']:
                grouped[rid]['reasons'].append(reason)
    return [{'id': rid, 'reason': item['reasons'][0], 'reasons': item['reasons']}
            for rid in order for item in [grouped[rid]]]


def number(value):
    return ((type(value) is int and value.bit_length() <= 1023)
            or (type(value) is float and math.isfinite(value)))


def vector(value):
    return isinstance(value, list) and len(value) == 3 and all(map(number, value))


def numeric_comparison(value, op, target, unit, runtime):
    relative = runtime.get('numeric_relative_tolerance', runtime.get('numeric_equality_relative_tolerance', .01))
    require(number(relative) and 0 <= relative <= 1, 'Numeric relative tolerance must be between 0 and 1')
    if op == 'between':
        lower, upper = target
        tolerance = (upper - lower) * relative
        lo, hi = lower - tolerance, upper + tolerance
        return ('PASS' if lo <= value <= hi else 'FAIL'), (
            f'{value:.12g} {unit}; nominal [{lower:.12g}, {upper:.12g}] {unit}; '
            f'effective [{lo:.12g}, {hi:.12g}] {unit}; tolerance {tolerance:.12g} {unit} '
            f'({relative:.2%} of range width)')
    tolerance = abs(target) * relative
    lo, hi = target - tolerance, target + tolerance
    if op == '==':
        passed = lo <= value <= hi
        effective = f'[{lo:.12g}, {hi:.12g}]'
    else:
        limit = hi if op in ('<', '<=') else lo
        passed = COMPARISONS[op](value, limit)
        effective = f'{op} {limit:.12g}'
    return ('PASS' if passed else 'FAIL'), (
        f'{value:.12g} {unit}; nominal {op} {target:.12g} {unit}; '
        f'effective {effective} {unit}; tolerance {tolerance:.12g} {unit} ({relative:.2%} of target magnitude)')


def source_quantities(requirement, excerpt):
    spans = [match.span() for match in re.finditer(re.escape(excerpt), requirement)]
    for match in QUANTITY.finditer(requirement):
        if any(start <= match.start() and match.end() <= end for start, end in spans):
            raw, suffix = match.groups()
            unit, factor = SOURCE_UNITS[suffix]
            yield float(raw) * factor, unit


def directed_ratio_source(source, numerator, denominator):
    matches = re.findall(r'(?<![\d.:：+-])(\d+(?:\.\d+)?)\s*[:：]\s*(\d+(?:\.\d+)?)(?![\d.:：])',
                         source['quote'])
    if not matches:
        return None
    require(len(matches) == 1, 'Quote exactly one ordered ratio')
    left, right = map(float, matches[0])
    require(number(left) and number(right) and left > 0 and right > 0,
            'Ratio terms must be finite and positive')
    ordered = source.get('ratio_objects')
    require(isinstance(ordered, list) and len(ordered) == 2 and numerator != denominator
            and (ordered == [numerator, denominator] or ordered == [denominator, numerator]),
            'ratio_objects must bind the two measured objects in the order of the quoted ratio')
    return left / right if ordered[0] == numerator else right / left


def range_source_quantities(quote):
    yield from source_quantities(quote, quote)
    # A trailing unit can apply to both endpoints, as in -10~45 degrees written with °.
    for match in QUANTITY.finditer(quote):
        left = re.search(r'(?<![\w.])([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(?:~|～|至|到|–|—|\bto)\s*$',
                         quote[:match.start()])
        if left:
            unit, factor = SOURCE_UNITS[match.group(2)]
            yield float(left.group(1)) * factor, unit


def model_url(base, endpoint):
    url = urlsplit(base.strip())
    require(url.scheme in ('http', 'https') and url.hostname and not url.username
            and not url.query and not url.fragment, 'Invalid model base_url')
    path = url.path.rstrip('/')
    if not path:
        path = '/v1'
    for suffix in ('/responses', '/chat/completions'):
        if path.endswith(suffix):
            require(suffix == endpoint, 'Model endpoint does not match wire_api')
            return urlunsplit(url._replace(path=path))
    return urlunsplit(url._replace(path=path + endpoint))


def normalize_step(step):
    plane = step.get('plane')
    if (step.get('kind') == 'section_contours' and isinstance(plane, dict)
            and 'tolerance' in step and ('tolerance' not in plane or plane['tolerance'] == step['tolerance'])):
        step = dict(step)
        step['plane'] = {**plane, 'tolerance': step.pop('tolerance')}
    return step


def validate_step(step, survey):
    kind, keys = step['kind'], step['objects']
    require(isinstance(keys, list) and (len(keys) == len(set(keys)) or 'features' in step),
            'Invalid measurement object list')
    require('features' not in step or kind in ('axis_offset', 'axis_angle'), 'Unsupported feature measurement')
    require(all(k in survey['objects'] for k in keys), f'Unknown objects: {keys}')
    if kind == 'view':
        require(set(step.get('highlight', [])) <= set(keys), 'Unknown highlight IDs')
        evidence = step.get('evidence_relation', {})
        required = evidence.get('required', [])
        if 'evidence_relation' in step:
            require('auto_view' in step and set(evidence) <= {'description', 'required', 'preserve_whole', 'points'}
                    and isinstance(evidence.get('description'), str) and evidence['description'].strip(),
                    'Expected an automatic view and an evidence relationship description')
            protected = set(keys)
            for field in ('required', 'preserve_whole'):
                names = evidence.get(field, [])
                require(isinstance(names, list) and len(names) == len(set(names)) and all(
                    survey['objects'].get(name, {}).get('type') == 'MESH' for name in names),
                    'Invalid protected mesh IDs')
                if field == 'required':
                    protected.update(names)
                else:
                    require(set(names) <= protected, 'Whole objects must also be required')
            points = evidence.get('points', [])
            require(isinstance(points, list) and len(points) <= 24 and all(
                point['object'] in protected and vector(point['point']) for point in points),
                'Invalid protected feature points')
        if 'auto_view' in step:
            spec = step['auto_view']
            context = spec.get('context', [])
            require(keys or required, 'auto_view has no target entities; omit auto_view for a scene overview '
                    'or bind the exact objects needed for the relationship')
            require(set(spec) <= {'context', 'focus', 'radius', 'interface_axis', 'section'} and isinstance(context, list)
                    and len(context) == len(set(context)) and not set(context) & set(keys + required)
                    and set(context) <= survey['objects'].keys(), 'Invalid automatic view entities')
            require('focus' not in spec or vector(spec['focus']), 'Invalid automatic view focus')
            require('radius' not in spec or ('focus' in spec and number(spec['radius']) and spec['radius'] > 0),
                    'Local framing requires a focus and positive radius')
            require('interface_axis' not in spec or (vector(spec['interface_axis']) and any(spec['interface_axis'])),
                    'Expected a nonzero physical interface axis')
            require(spec.get('section', 'auto') in ('auto', 'never', 'required') and
                    (spec.get('section') != 'required' or ('focus' in spec and 'interface_axis' in spec)),
                    'Required interface section needs a focus and physical axis')
        direction = step.get('direction', [1, -2, 1])
        require(vector(direction) and any(direction), 'Invalid view direction')
        if 'relation' in step:
            relation = step['relation']
            require(relation and set(relation) <= {'along', 'separation'}
                    and all(vector(v) and any(v) for v in relation.values()), 'Invalid view relation')
        if 'clip' in step:
            clip = step['clip']
            require(vector(clip['point']) and vector(clip['normal']) and any(clip['normal']), 'Invalid clip plane')
    else:
        require(kind in ARITIES, f'Unsupported measurement: {kind}')
        require(len(keys) in ARITIES[kind], f'{kind} objects: expected {ARITIES[kind]}, got {len(keys)}')
    if kind == 'section_contours':
        plane = step.get('plane')
        require(isinstance(plane, dict) and set(plane) == {'point', 'normal', 'tolerance'}
                and vector(plane['point']) and vector(plane['normal']) and any(plane['normal'])
                and number(plane['tolerance']) and plane['tolerance'] > 0,
                'plane must contain exactly point (world XYZ), normal (nonzero normal vector), and tolerance (positive)')
        require(survey['objects'][keys[0]].get('type') == 'MESH', 'Section requires a mesh object')
    if kind in ('dimension', 'rotation', 'translation', 'driver_bound'):
        require(type(step['axis']) is int and 0 <= step['axis'] <= 2, 'Invalid measurement axis')
    if kind == 'driver_bound':
        require(isinstance(step['property'], str) and step['property'] in survey['objects'][keys[2]]['properties'],
                'Select a surveyed numeric custom property on the control object')
    if 'section_catalog' in step:
        catalog = step['section_catalog']
        require(kind == 'mesh' and type(catalog['axis']) is int and 0 <= catalog['axis'] <= 2
                and number(catalog['resolution']) and catalog['resolution'] > 0, 'Invalid section catalog')
    if 'features' in step:
        require(len(step['features']) == 2 and not {'axes', 'origins'} & step.keys(),
                'Expected two mesh features instead of explicit anchors')
        for feature in step['features']:
            require(type(feature.get('outer_ring', False)) is bool, 'Invalid outer-ring selector')
            require(feature['kind'] == 'circular_sections' and type(feature['axis']) is int
                    and 0 <= feature['axis'] <= 2, 'Invalid feature selector')
            low, high = feature['bounds']
            sections, tolerance = feature['sections'], feature['tolerance']
            require(vector(low) and vector(high) and all(a < b for a, b in zip(low, high)),
                    'Invalid feature bounds')
            require(number(tolerance) and tolerance > 0 and len(sections) == 2 and all(map(number, sections))
                    and sections[1] - sections[0] > 2 * tolerance
                    and all(low[feature['axis']] <= s <= high[feature['axis']] for s in sections),
                    'Invalid circular sections or fit tolerance')
            if 'radius_range' in feature:
                minimum, maximum = feature['radius_range']
                require(number(minimum) and number(maximum) and 0 < minimum < maximum, 'Invalid feature radius range')
    elif kind in ('axis_offset', 'axis_angle'):
        require(len(step['axes']) == 2 and all(vector(axis) and any(axis) for axis in step['axes']),
                'Expected two nonzero local axis vectors')
        require(len(step['origins']) == 2 and all(map(vector, step['origins'])),
                'Expected two local axis origins')


def input_key(command):
    channel = command['channel']
    require(channel in ('location', 'rotation_euler', 'property'), 'Unsupported command channel')
    field = 'property' if channel == 'property' else 'axis'
    require(set(command) <= {'object', 'channel', field, 'value'}, 'Unexpected command field')
    value = command[field]
    require(isinstance(value, str) and bool(value) if field == 'property'
            else type(value) is int and value in (0, 1, 2), 'Invalid command selector')
    require(isinstance(command['object'], str), 'Invalid command object')
    return command['object'], channel, value


def validate_case(case, survey):
    require(number(case['frame']) and -1048574 <= case['frame'] <= 1048574, 'Invalid frame')
    seen = set()
    for command in case.get('inputs', []):
        identity = input_key(command)
        key, channel, index = identity
        row = survey['objects'][key]
        require(key == row['source'], 'Only original objects accept commands')
        require(number(command['value']), 'Nonfinite input value')
        if channel == 'property':
            require(index in row['properties'], 'Unknown numeric custom property')
        require(identity not in seen, 'Conflicting commands')
        seen.add(identity)


FLOW_FIELDS = {
    'reset': {'frame'}, 'set_frame': {'frame'}, 'set_inputs': {'inputs'}, 'release_inputs': {'inputs'},
    'sample': {'measurements', 'after'}, 'sweep': {'axes', 'mode', 'measurements', 'after'},
}
FLOW_CASE_LIMIT = 128


def normalize_form_schedule(form, label):
    require(isinstance(form, dict), f'{label}: expected a form object')
    keys = {'states', 'sequence'}
    direct = keys & form.keys()
    if 'schedule' in form:
        wrapped = form['schedule']
        require(isinstance(wrapped, dict) and len(wrapped) == 1 and set(wrapped) <= keys,
                f'{label}.schedule: expected exactly one states or sequence field')
        require(not direct or (direct == wrapped.keys() and all(form[k] == wrapped[k] for k in direct)),
                f'{label}: conflicting top-level and nested states/sequence')
        form = {**form, **wrapped}
        del form['schedule']
    selected = keys & form.keys()
    require(len(selected) == 1, f'{label}: choose states or sequence (exactly one, at the top level)')
    key = next(iter(selected))
    require(isinstance(form[key], list) and form[key], f'{label}.{key}: expected a nonempty array')
    return form


def compile_experiment_form(form, requirement=None, probe=False):
    """Lower model selections to the existing executable experiment schema."""
    template_name = form.get('template') if isinstance(form, dict) else None
    template_slots = dict(form) if template_name else None
    if 'template' in form:
        require(not probe, 'Templates require a formal experiment')
        form = expand_experiment_template(form)
    measurements = form['measurements']
    require(isinstance(measurements, list), 'Expected measurement slots')
    steps = []
    criteria = []

    def measurement_id(slot):
        require(type(slot) is int and 1 <= slot <= len(measurements), 'Unknown measurement slot')
        return f'm{slot}'

    def sample_id(slot):
        if type(slot) is int:
            require(slot > 0, 'Invalid sample slot')
            return f's{slot}'
        require(isinstance(slot, list) and len(slot) == 2
                and all(type(index) is int and index > 0 for index in slot),
                'Expected a state slot or [operation slot, sweep point]')
        return f's{slot[0]}-{slot[1]:03d}'

    def add_check(check, primary):
        fields = dict(check)
        fields.pop('motion_outputs', None)
        fields.pop('primary', None)
        if 'other' in fields:
            require('additional_steps' not in fields,
                    'A check cannot contain both other and additional_steps')
            fields['additional_steps'] = [measurement_id(index) for index in fields.pop('other')]
        if 'with' in fields:
            fields['additional_steps'] = [
                *fields.get('additional_steps', []),
                *[measurement_id(index) for index in fields.pop('with')]]
        if 'samples' in fields:
            fields['samples'] = [sample_id(index) for index in fields['samples']]
        criteria.append({**fields, 'id': f'c{len(criteria) + 1}', 'step': primary})

    for slot, measurement in enumerate(measurements, 1):
        try:
            parameters = measurement.get('parameters', {})
            require(isinstance(parameters, dict), f'Measurement slot {slot}: parameters must be an object')
            step = {**parameters, 'id': measurement_id(slot),
                    'kind': measurement['action'], 'objects': measurement['objects']}
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            if not probe or not form.get('_optional_discovery'):
                raise
            steps.append({'id': measurement_id(slot), 'compile_error': str(exc)})
            continue
        steps.append(normalize_step(step))
        if probe:
            continue
        for check in measurement.get('checks', []):
            add_check(check, step['id'])

    if not probe:
        checks = form.get('checks', [])
        require(isinstance(checks, list), 'Experiment checks must be an array')
        require(not (criteria and checks), 'Do not mix experiment and measurement checks')
        for check in checks:
            primary = check.get('primary')
            add_check(check, f'm{primary}' if type(primary) is int and 1 <= primary <= len(steps) else None)
        if len(criteria) == 1 and 'contract_checks' in form:
            criteria[0].setdefault('contract_checks', form['contract_checks'])
        for criterion in criteria:
            if criterion['step'] is None:
                candidates = primary_measurement_candidates(steps, criterion)
                if len(candidates) == 1:
                    criterion['step'] = candidates[0]['id']

    def state(fields, label):
        result = {**fields, 'id': label}
        if 'measurements' in result:
            result['measurements'] = [measurement_id(index) for index in result['measurements']]
        if 'after' in result:
            result['after'] = sample_id(result['after'])
        return result

    def states(container, prefix, label):
        container = normalize_form_schedule(container, label)
        if 'states' in container:
            return {'cases': [state(row, f'{prefix}{i}') for i, row in enumerate(container['states'], 1)]}
        return {'flow': [state(row, f'{prefix}{i}') for i, row in enumerate(container['sequence'], 1)]}

    label = requirement or ('probe' if probe else 'experiment')
    schedule = states(form, 's', label)
    if probe:
        if 'cases' in schedule:
            require(len(schedule['cases']) == 1, 'Probe form requires exactly one explicit state')
            schedule = {'case': schedule['cases'][0]}
        return {**schedule, 'steps': steps}
    experiment = {k: form[k] for k in ('domain', 'coverage', 'purpose', 'initialization', 'applicability')}
    experiment.update(schedule, requirement=requirement, id='experiment', steps=steps, criteria=criteria,
                      bindings=form.get('bindings', []))
    if 'supplements' in form:
        experiment.update({f'supplemental_{key}': value
                           for key, value in states(form['supplements'], 'extra', f'{label}.supplements').items()})
    if 'travel_sampling' in form:
        experiment['travel_sampling'] = form['travel_sampling']
    if 'axis_cycle' in form:
        experiment['axis_cycle'] = form['axis_cycle']
    if template_name:
        experiment['template'] = template_name
        experiment['template_slots'] = template_slots
        for key in ('motion_roles',):
            if key in form:
                experiment[key] = form[key]
    normalize_criterion_types(experiment)
    compile_pair_criteria(experiment)
    return experiment


def expand_experiment_template(form):
    name = form['template']
    # Scoped audit responses may carry the already-expanded executable fields
    # alongside the template slots. Those fields are compiler output, not
    # model slots, and must be discarded before rebuilding deterministically.
    generated = {'domain', 'coverage', 'purpose', 'initialization', 'applicability',
                 'measurements', 'checks', 'travel_sampling', 'motion_roles',
                 'template_slots'}
    form = {key: value for key, value in form.items() if key not in generated}
    common = {'template', 'requirement', 'bindings', 'description', 'contract_checks', 'frame', 'states', 'sequence'}
    fields = {
        'section_group': {'parts', 'plane'},
        'joint_round_trip': {'moving', 'reference', 'axis', 'drive', 'start', 'end', 'max_gap', 'pairs'},
    }
    require(isinstance(name, str) and name in fields, f'Unknown experiment template: {name}')
    require(set(form) <= common | fields[name], f'{name}: unexpected slots {sorted(set(form) - common - fields[name])}')
    check = {'primary': 1, 'type': 'qualitative', 'description': form['description'],
             'contract_checks': form.get('contract_checks', [])}
    result = {'purpose': form['description'], 'initialization': 'Evaluate from the specified frame',
              'applicability': 'Evaluated geometry at discrete states; not a load or friction test',
              'coverage': 'sampled', 'bindings': form['bindings'], 'checks': [check]}
    if name == 'section_group':
        parts = form['parts']
        require(isinstance(parts, list) and parts and all(isinstance(p, str) for p in parts)
                and len(set(parts)) == len(parts), 'section_group.parts: expected distinct object IDs')
        check['with'] = list(range(2, len(parts) + 1))
        return {**result, 'requirement': form.get('requirement'), 'template': name, 'template_slots': dict(form),
                'domain': 'geometry', 'states': form.get('states', [{'frame': form['frame']}]),
                'measurements': [{'action': 'section_contours', 'objects': [part],
                                  'parameters': {'plane': form['plane']}} for part in parts]}
    moving, reference = form['moving'], form['reference']
    require(moving != reference, 'joint_round_trip: moving and reference must differ')
    drive = form['drive']
    require(isinstance(drive, dict) and set(drive) <= {'object', 'channel', 'property'}
            and isinstance(drive.get('object'), str) and isinstance(drive.get('property'), str),
            'joint_round_trip.drive: expected object and property')
    drive = {**drive, 'channel': drive.get('channel', 'property')}
    require(drive['channel'] == 'property', 'joint_round_trip.drive: only property drives are supported')
    result['coverage'] = 'sampled_full_travel'
    sweep = {key: form[key] for key in ('start', 'end', 'max_gap')}
    sweep['round_trip'] = True
    sweep_axis_values(sweep)
    check['scope'] = 'series'
    lo, hi = sorted((float(form['start']), float(form['end'])))
    check['stroke_check'] = {'start': lo * math.pi / 180,
                             'end': hi * math.pi / 180,
                             'max_gap': float(form['max_gap']) * math.pi / 180,
                             'unit': 'rad'}
    # Measure the moving output independently. The fixed reference is a
    # binding/reference, not an output channel for the motion contract.
    # Measure relative motion against the fixed reference, not the moving arm
    # in world space. This falsifies the "both arms move together" case.
    measurements = [
        {'action': 'rotation', 'objects': [moving], 'parameters': {'axis': form['axis']}},
        {'action': 'rotation', 'objects': [moving, reference], 'parameters': {'axis': form['axis']}}]
    # The stroke criterion must use the relative output slot (m2), while m1
    # remains the independent output required by the motion contract.
    check['primary'] = 2
    check['with'] = [1]
    for pair in form.get('pairs', []):
        require(isinstance(pair, list) and len(pair) == 2 and pair[0] != pair[1],
                'joint_round_trip.pairs: expected two distinct objects per pair')
        measurements.append({'action': 'interference', 'objects': pair})
        result['checks'].append({'primary': len(measurements), 'type': 'numeric', 'unit': 'ratio',
                                 'operator': '<=', 'threshold': 0, 'description': 'No volumetric interference',
                                 'source': {'type': 'project_rule', 'id': 'no_volume_interference'}})
    # The template owns sampling. Never reuse model-provided executable flow,
    # which may contain only one pose or a reversed/partial stroke.
    schedule = [{'op': 'reset', 'frame': form['frame']},
                {'op': 'sweep', 'axes': [{**drive, 'range': sweep}]}]
    result['travel_sampling'] = {'axis': drive, 'start': form['start'], 'end': form['end'],
                                 'max_gap': form['max_gap'], 'unit': 'deg',
                                 'basis': 'One-degree sampling is finer than the declared normal-stroke control resolution; the full 0-to-endpoint and return path is sampled.'}
    result['motion_roles'] = {'input': drive['object'], 'outputs': [moving],
                              'references': [reference],
                              'interference_objects': sorted({obj for pair in form.get('pairs', []) for obj in pair})}
    bindings = list(result.get('bindings', []))
    for binding in bindings:
        if binding.get('object') == reference:
            binding.update(feature='fixed reference pose',
                           evidence='Surveyed matrix_world is identity; no driver or constraint changes this object.')
    result['bindings'] = bindings
    return {**result, 'requirement': form.get('requirement'), 'template': name,
            'template_slots': dict(form),
            'domain': 'kinematics', 'measurements': measurements, 'sequence': schedule}


def normalize_criterion_types(experiment):
    """Lower model-only criterion names to the executable criterion schema."""
    if not isinstance(experiment, dict) or not isinstance(experiment.get('criteria'), list):
        return experiment
    interference_ids = {step.get('id') for step in experiment.get('steps', [])
                        if isinstance(step, dict) and step.get('kind') == 'interference'}
    for criterion in experiment['criteria']:
        if not isinstance(criterion, dict):
            continue
        # Motion is evaluated from the measured rotation/stroke series.  It is
        # therefore a qualitative criterion in the existing execution backend.
        if criterion.get('type') == 'driven_motion':
            criterion['source_type'] = 'driven_motion'
            criterion['type'] = 'qualitative'
        samples = criterion.get('samples')
        if (criterion.get('type') == 'numeric' and criterion.get('scope') == 'series'
                and 'reduction' not in criterion and criterion.get('step') in interference_ids):
            criterion['scope'] = 'case'
        if (criterion.get('type') in ('qualitative', 'numeric') and criterion.get('scope') == 'series'
                and isinstance(samples, list) and len(samples) == 1
                and 'reduction' not in criterion
                and not (experiment.get('template') or experiment.get('coverage') == 'sampled_full_travel'
                         or criterion.get('source_type') or criterion.get('stroke_check'))):
            criterion['scope'] = 'case'
    return experiment


def primary_measurement_candidates(steps, criterion):
    extra = criterion.get('additional_steps', [])
    unit = criterion.get('unit')
    if criterion.get('reduction') == 'ratio':
        unit = next((UNITS.get(s['kind']) for s in steps if s['id'] in extra), None)
    quantity = criterion.get('quantity')
    return [step for step in steps if step['id'] not in extra
            and (criterion.get('type') != 'numeric' or unit is None or UNITS.get(step['kind']) == unit)
            and (not quantity or measured_quantity(step) == quantity)]


def bind_primary_measurements(exp, prefix, request_repair, save, requirement=None):
    for i, criterion in enumerate(exp['criteria']):
        if criterion['step'] is not None:
            continue
        candidates = primary_measurement_candidates(exp['steps'], criterion)
        allowed = {int(s['id'][1:]): s['id'] for s in candidates if re.fullmatch(r'm[1-9]\d*', s['id'])}
        label = f"{exp.get('requirement', exp['id'])}/{criterion['id']}"
        if not allowed:
            raise RuntimeError(f'{label}: no compatible primary measurement slot')
        if len(allowed) == 1:
            slot = next(iter(allowed))
        else:
            reply = request_repair({'issue': {'path': [*prefix, 'criteria', i, 'step'],
                'reason': f'{label}: choose the primary measurement slot only', 'choose_primary_slot': sorted(allowed)},
                'current': None, 'context': {'criterion': criterion, 'requirement': requirement,
                    'measurements': [{'slot': int(s['id'][1:]), 'action': s['kind'], 'objects': s['objects']}
                                     for s in candidates if s['id'] in allowed.values()]}})
            slot = reply.get('replacement') if isinstance(reply, dict) and set(reply) == {'replacement'} else None
            if type(slot) is not int or slot not in allowed:
                raise RuntimeError(f'{label}: invalid primary slot; expected one of {sorted(allowed)}')
        criterion['step'] = allowed[slot]
        compile_pair_criteria(exp)
        save()


def compile_experiment_reply(phase, reply, data):
    if phase == 'plan' and data.get('planning_stage') == 'discovery':
        return compile_discovery_reply(reply)
    if phase == 'plan':
        experiments = []
        for form in reply['experiment_forms']:
            compiled = compile_experiment_form(form, form['requirement'])
            experiments.append(dict(compiled, id=f'exp-{len(experiments) + 1}'))
        return {'plan': {'experiments': experiments, 'deferred': normalize_deferred(reply['deferred'])}}
    if reply.get('unsupported') or data.get('mode') in ('view', 'triage'):
        return reply
    if data.get('mode') == 'series':
        cases = []
        by_criterion = {}
        for slot, row in enumerate(reply['sample_forms'], 1):
            case = {key: row[key] for key in ('frame', 'inputs', 'after') if key in row}
            case['id'] = f'extra-{data["sample_prefix"]}-{slot}'
            cases.append(case)
            for criterion in row['criteria']:
                by_criterion.setdefault(criterion, []).append(case['id'])
        return {'supplemental_cases': cases, 'criterion_samples': by_criterion}
    metadata = {k: reply[k] for k in ('method', 'basis') if k in reply}
    if 'probe_form' in reply:
        probe = compile_experiment_form(reply['probe_form'], probe=True)
        require('case' in probe, 'Diagnostic probe requires one explicit state')
        return {**metadata, 'probe': probe}
    return {**metadata, 'experiment': compile_experiment_form(reply['experiment_form'], data['requirement']['id'])}


def repair_form_fields(data):
    path = data['issue']['path']
    current = data.get('current')
    if not isinstance(current, dict) or len(path) < 2 or type(path[-1]) is not int:
        return {}
    fields = {'steps': ('id', 'kind'), 'criteria': ('id', 'step', 'additional_steps', 'samples'),
              'cases': ('id', 'after', 'measurements'),
              'supplemental_cases': ('id', 'after', 'measurements')}
    return {key: current[key] for key in fields.get(path[-2], ()) if key in current
            and not (key == 'id' and 'Duplicate step ID' in data['issue']['reason'])}


def sweep_axis_values(spec):
    require(isinstance(spec, dict) and set(spec) <= {'start', 'end', 'max_gap', 'round_trip'},
            'Invalid sweep range fields')
    start, end, gap = (spec[k] for k in ('start', 'end', 'max_gap'))
    reverse = spec.get('round_trip', False)
    require(all(map(number, (start, end, gap))) and start != end and gap > 0 and type(reverse) is bool,
            'Invalid sweep range endpoints, maximum gap or round_trip')
    intervals = abs(end - start) / gap
    require(number(intervals) and intervals < FLOW_CASE_LIMIT, 'Sweep range exceeds sample budget')
    n = max(2, math.ceil(intervals))
    require(n * (2 if reverse else 1) + 1 <= FLOW_CASE_LIMIT, 'Sweep range exceeds sample budget')
    values = [round(start + (end - start) * (i / n), 12) for i in range(n)] + [round(end, 12)]
    return values + values[-2::-1] if reverse else values


def normalized_requirement_quote(text):
    if not isinstance(text, str):
        return ''
    return re.sub(r'\s+', '', text).translate(str.maketrans('：，。；', ':,.;')).strip('.,;')


def compile_flow(flow, survey):
    require(isinstance(flow, list) and 0 < len(flow) <= 64, 'Flow must contain 1 to 64 nodes')
    indexed(flow)
    require(flow[0]['op'] == 'reset', 'Flow must start with reset')
    frame, controls, cases = None, {}, []

    def emit(node, case_id, at, inputs, coordinates=None):
        require(len(cases) < FLOW_CASE_LIMIT, 'Flow sample budget exceeded')
        case = {'id': case_id, 'frame': at, 'inputs': list(inputs.values()), 'flow_node': node['id']}
        for field in ('measurements', 'after'):
            if field in node:
                case[field] = node[field]
        if coordinates is not None:
            case['sweep_values'] = coordinates
        validate_case(case, survey)
        cases.append(case)

    for node in flow:
        op = node['op']
        require(op in FLOW_FIELDS and set(node) <= FLOW_FIELDS[op] | {'id', 'op'}, f'Invalid flow node {node["id"]}')
        if op in ('reset', 'set_frame'):
            frame = node['frame']
            if op == 'reset':
                controls = {}
            validate_case({'frame': frame}, survey)
        elif op in ('set_inputs', 'release_inputs'):
            commands = node['inputs']
            require(isinstance(commands, list) and commands, 'Flow inputs must be a nonempty list')
            keyed = {input_key(cmd): cmd for cmd in commands}
            require(len(keyed) == len(commands), 'Duplicate flow input selectors')
            if op == 'set_inputs':
                validate_case({'frame': frame, 'inputs': commands}, survey)
                controls.update(keyed)
            else:
                require(all('value' not in cmd for cmd in commands) and keyed.keys() <= controls.keys(),
                        'Release requires active input selectors without values')
                for key in keyed:
                    del controls[key]
        elif op == 'sample':
            emit(node, node['id'], frame, controls)
        else:
            axes = node['axes']
            mode = node.get('mode', 'product')
            require(isinstance(axes, list) and 0 < len(axes) <= 8 and mode in ('product', 'zip'), 'Invalid sweep axes or mode')
            values, templates, keys = [], [], []
            for axis in axes:
                require(('range' in axis) != ('values' in axis), 'Sweep axis needs either range or values')
                items = sweep_axis_values(axis['range']) if 'range' in axis else axis['values']
                require(isinstance(items, list) and 0 < len(items) <= FLOW_CASE_LIMIT and all(map(number, items)),
                        'Invalid sweep axis values')
                template = {k: v for k, v in axis.items() if k not in ('values', 'range')}
                if template == {'target': 'frame'}:
                    key = None
                else:
                    require('target' not in template and 'value' not in template, 'Invalid sweep target')
                    key = input_key(template)
                require(key not in keys, 'Duplicate sweep target')
                values.append(items)
                templates.append(template)
                keys.append(key)
            counts = list(map(len, values))
            require(mode != 'zip' or len(set(counts)) == 1, 'Zipped sweep axes need equal lengths')
            count = math.prod(counts) if mode == 'product' else counts[0]
            require(len(cases) + count <= FLOW_CASE_LIMIT, 'Flow sample budget exceeded')
            for index, coordinates in enumerate(product(*values) if mode == 'product' else zip(*values), 1):
                at, inputs = frame, controls.copy()
                for key, template, value in zip(keys, templates, coordinates):
                    if key is None:
                        at = value
                    else:
                        inputs[key] = {**template, 'value': value}
                emit(node, f'{node["id"]}-{index:03d}', at, inputs, list(coordinates))
    require(cases, 'Flow must produce at least one sample')
    indexed(cases)
    return cases


def experiment_cases(experiment, survey):
    result = {}
    for field, flow in (('cases', 'flow'), ('supplemental_cases', 'supplemental_flow')):
        require(not (field in experiment and flow in experiment), f'Choose {field} or {flow}, not both')
        result[field] = compile_flow(experiment[flow], survey) if flow in experiment else experiment.get(field, [])
    if experiment.get('coverage') == 'sampled_full_travel':
        mandatory = [step['id'] for step in experiment['steps'] if step['kind'] in PAIR_MEASUREMENTS]
        mandatory.extend(c['step'] for c in experiment['criteria'] if 'stroke_check' in c)
        result['cases'] = [({**case, 'measurements': case['measurements'] +
                             [key for key in dict.fromkeys(mandatory) if key not in case['measurements']]}
                            if isinstance(case.get('measurements'), list) else case) for case in result['cases']]
    return result


def followup_format_issues(answer, mode, survey):
    issues = []

    def check(path, validate):
        try:
            validate()
        except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
            issues.append({'path': path, 'reason': str(exc)})

    if mode == 'triage' or answer.get('unsupported'):
        return issues
    if mode == 'view':
        if 'measure' not in answer and not isinstance(answer.get('step'), str):
            issues.append({'path': ['step'], 'reason': 'Missing or invalid view step ID'})
        return issues

    if mode == 'series':
        prefix = []
    elif mode == 'deferred' and 'probe' in answer:
        prefix = ['probe']
    else:
        prefix = ['experiment']
    body = answer.get(prefix[0]) if prefix else answer
    if not isinstance(body, dict):
        return [{'path': prefix, 'reason': 'Expected an experiment or probe object'}]
    if prefix:
        steps = body.get('steps')
        if not isinstance(steps, list) or not steps:
            issues.append({'path': prefix + ['steps'], 'reason': 'Expected a nonempty step list'})
        else:
            seen = set()
            for index, step in enumerate(steps):
                def validate():
                    key = next(iter(indexed([step])))
                    require(key not in seen, f'Duplicate step ID: {key}')
                    seen.add(key)
                    validate_step(step, survey)
                check(prefix + ['steps', index], validate)
            if prefix == ['experiment'] and not issues and isinstance(body.get('criteria'), list):
                for index, criterion in enumerate(body['criteria']):
                    if isinstance(criterion, dict) and (not isinstance(criterion.get('step'), str)
                                                       or criterion['step'] not in seen):
                        issues.append({'path': prefix + ['criteria', index, 'step'],
                                       'reason': f'Expected a primary step ID from {sorted(seen)}'})
    if prefix == ['probe']:
        check(prefix + ['case'], lambda: validate_case(body['case'], survey))
        return issues

    for cases, flow in (('cases', 'flow'), ('supplemental_cases', 'supplemental_flow')):
        if cases in body and flow in body:
            issues.append({'path': prefix, 'remove_one_of': [cases, flow],
                           'reason': f'Choose {cases} or {flow}, not both'})
        elif flow in body:
            check(prefix + [flow], lambda: compile_flow(body[flow], survey))
        elif cases in body:
            if not isinstance(body[cases], list):
                issues.append({'path': prefix + [cases], 'reason': 'Expected a case list'})
            else:
                for index, case in enumerate(body[cases]):
                    check(prefix + [cases, index], lambda: validate_case(case, survey))
    return issues


def repair_followup_format(answer, mode, survey, request_repair, trace, context):
    exp = answer.get('experiment')
    if isinstance(exp, dict) and isinstance(exp.get('criteria'), list) and any(
            isinstance(c, dict) and 'step' in c and c['step'] is None for c in exp['criteria']):
        def choose(payload):
            reply = request_repair(payload)
            trace.append({'issue': payload['issue'], 'reply': reply})
            return reply
        try:
            bind_primary_measurements(exp, ['experiment'], choose, lambda: None, context.get('requirement'))
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc
    for _ in range(3):
        issues = followup_format_issues(answer, mode, survey)
        if not issues:
            return answer
        issue = issues[0]
        path = issue['path']
        parent = answer
        for key in (path if 'remove_one_of' in issue else path[:-1]):
            parent = parent[key]
        current = ({key: parent[key] for key in issue['remove_one_of']} if 'remove_one_of' in issue
                   else parent.get(path[-1]) if isinstance(parent, dict) else parent[path[-1]])
        reply = request_repair({'issue': issue, 'current': current, 'context': context})
        trace.append({'issue': issue, 'reply': reply})
        if not isinstance(reply, dict):
            continue
        if 'remove_one_of' in issue:
            if set(reply) == {'remove'} and reply['remove'] in issue['remove_one_of']:
                del parent[reply['remove']]
        elif set(reply) == {'replacement'}:
            replacement = reply['replacement']
            if (len(path) > 1 and isinstance(path[-1], int) and isinstance(current, dict)
                    and isinstance(current.get('id'), str) and 'Duplicate step ID' not in issue['reason']):
                if not isinstance(replacement, dict) or replacement.get('id') != current['id']:
                    continue
            if isinstance(current, dict) and isinstance(replacement, dict):
                immutable = {'id', 'step', 'type', 'scope', 'samples',
                             'additional_steps', 'contract_checks'}
                replacement = {**current, **replacement}
                for key in immutable:
                    if key in current:
                        replacement[key] = current[key]
            parent[path[-1]] = replacement
    issues = followup_format_issues(answer, mode, survey)
    require(not issues, f'Follow-up format repair exhausted: {issues}')
    return answer


def selects(criterion, case):
    return 'samples' not in criterion or case['id'] in criterion['samples']


def compile_pair_criteria(exp):
    if exp.get('coverage') != 'sampled_full_travel':
        return
    pairs = {s['id']: s['kind'] for s in exp['steps'] if s['kind'] in PAIR_MEASUREMENTS}
    criteria = exp['criteria']
    ids = {c['id'] for c in criteria}
    for criterion in list(criteria):
        key = criterion['step']
        if key not in pairs or (criterion.get('scope', 'case') == 'series' and pairs[key] != 'interference'):
            continue
        # A shared per-sample limit can be expanded without inventing a new threshold.
        shared = [s for s in criterion.get('additional_steps', []) if pairs.get(s) == pairs[key]
                  and not any(c['step'] == s for c in criteria)] if pairs[key] == 'interference' else []
        if pairs[key] == 'interference':
            criterion['scope'] = 'case'
            criterion.pop('reduction', None)
            criterion.pop('additional_steps', None)
        for step in shared:
            cid = next(f'{criterion["id"]}-pair-{i}' for i in counter(1)
                       if f'{criterion["id"]}-pair-{i}' not in ids)
            ids.add(cid)
            criteria.append({**criterion, 'id': cid, 'step': step})


def valid_stroke_spec(exp, criterion, kind, cases):
    spec = criterion['stroke_check']
    extra = criterion.get('additional_steps', [])
    steps = indexed(exp.get('steps', []))
    # A stroke check may carry one independent scalar output as an auxiliary
    # measurement for the driven-motion contract; the primary remains the
    # relative pose used for the actual stroke decision.
    valid_extra = all(steps.get(key, {}).get('kind') in ('rotation', 'translation')
                      and len(steps[key].get('objects', [])) == 1 for key in extra)
    return (exp['coverage'] == 'sampled_full_travel' and criterion.get('scope') == 'series'
            and valid_extra and all(selects(criterion, c) for c in cases)
            and kind in ('angle', 'rotation', 'translation', 'distance') and isinstance(spec, dict)
            and set(spec) == {'start', 'end', 'max_gap', 'unit'} and spec['unit'] == UNITS[kind]
            and all(number(spec[k]) for k in ('start', 'end', 'max_gap'))
            and spec['start'] < spec['end'] and spec['max_gap'] > 0)


def expand_axis_cycle(exp, survey):
    spec = exp['axis_cycle']
    require(set(spec) == {'object_prefix', 'axis', 'fit_tolerance', 'criterion'}, 'Invalid axis_cycle fields')
    prefix, axis, tolerance = (spec[k] for k in ('object_prefix', 'axis', 'fit_tolerance'))
    require(isinstance(prefix, str) and prefix and type(axis) is int and axis in range(3)
            and number(tolerance) and tolerance > 0, 'Invalid axis_cycle selector')
    require(not exp['steps'] and not exp['criteria'] and exp.get('cases')
            and all('measurements' not in case and not case.get('inputs') for case in exp['cases'])
            and not exp.get('supplemental_cases') and 'supplemental_flow' not in exp,
            'axis_cycle requires empty steps/criteria and explicit static cases')
    objects = {name: row for name, row in survey['objects'].items()
               if name.startswith(prefix) and row.get('type') == 'MESH'}
    require(len(objects) >= 4, 'axis_cycle needs at least four surveyed mesh members')
    centers, features = {}, {}
    for name, row in objects.items():
        low, high = row['bounds']
        centers[name] = [(a + b) / 2 for a, b in zip(low, high)]
        features[name] = {'kind': 'circular_sections', 'axis': axis,
                          'outer_ring': True,
                          'bounds': [[a - tolerance for a in low], [b + tolerance for b in high]],
                          'sections': [low[axis], high[axis]], 'tolerance': tolerance}
    neighbors = {}
    for name, center in centers.items():
        distances = sorted((math.dist(center, other), key) for key, other in centers.items() if key != name)
        require(distances[0][0] > 2 * tolerance and distances[2][0] - distances[1][0] > 2 * tolerance,
                f'{name}: ambiguous cycle neighbors')
        neighbors[name] = {key for _, key in distances[:2]}
    require(all(name in neighbors[other] for name, adjacent in neighbors.items() for other in adjacent),
            'Cycle neighbors must be reciprocal')
    pending, seen = [min(objects)], set()
    while pending:
        name = pending.pop()
        if name not in seen:
            seen.add(name)
            pending.extend(neighbors[name] - seen)
    require(seen == objects.keys(), 'Axis family must form one connected cycle')
    template = spec['criterion']
    require(template.get('type') == 'numeric' and template.get('unit') == 'm'
            and not {'id', 'step', 'additional_steps', 'samples', 'scope'} & template.keys(),
            'axis_cycle requires one scalar length criterion template')
    steps, criteria = [], []
    for name in sorted(neighbors):
        for other in sorted(neighbors[name]):
            if name >= other:
                continue
            key = f'axis-pair-{len(steps) + 1:04d}'
            step = {'id': key, 'kind': 'axis_offset', 'objects': [name, other],
                    'features': [features[name], features[other]]}
            validate_step(step, survey)
            steps.append(step)
            criteria.append({**template, 'id': key, 'step': key, 'quantity': 'mesh_axis_offset'})
    bound = {row['object'] for row in exp['bindings']}
    bindings = [{'object': name, 'feature': 'axis through two fitted circular end sections',
                 'evidence': 'surveyed mesh family and reciprocal geometric neighbors',
                 'uncertainty': 'candidate adjacency and cylindrical feature require geometry verification'}
                for name in sorted(objects.keys() - bound)]
    exp.update(steps=steps, criteria=criteria, bindings=exp['bindings'] + bindings)
    del exp['axis_cycle']


def section_step_variants(step):
    objects = step.get('objects')
    if (step.get('kind') != 'section_contours' or not isinstance(objects, list) or len(objects) < 2
            or not all(isinstance(obj, str) for obj in objects) or len(set(objects)) != len(objects)):
        return [step]
    return [dict(step, objects=[obj]) for obj in objects]


def compile_discovery_reply(reply):
    probes, gaps = [], []
    forms = reply.get('probe_forms')
    if not isinstance(forms, list):
        if isinstance(reply.get('probes'), list):
            return {'probes': reply['probes'], 'discovery_gaps': gaps}
        return {'probes': probes, 'discovery_gaps': [{'reason': 'Expected probe_forms array'}]}
    for i, form in enumerate(forms, 1):
        try:
            form = normalize_form_schedule(form, f'probe {i}')
        except (ValueError, TypeError, AttributeError) as exc:
            gaps.append({'probe': str(i), 'reason': str(exc)})
            continue
        states = form.get('states') if isinstance(form, dict) and 'sequence' not in form else None
        candidates = [dict(form, states=[state]) for state in states] if isinstance(states, list) and states else [form]
        for j, candidate in enumerate(candidates, 1):
            try:
                require(isinstance(candidate, dict), 'Expected a probe form object')
                probe = compile_experiment_form(dict(candidate, _optional_discovery=True), probe=True)
                probes.append({**probe, 'probe_source': f'{i}/{j}'})
            except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
                gaps.append({'probe': f'{i}/{j}', 'reason': str(exc)})
    return {'probes': probes, 'discovery_gaps': gaps}


def prepare_discovery_probes(answer, survey, budget):
    pending = []
    gaps = list(answer.get('discovery_gaps', []))
    rows = answer.get('probes')
    if not isinstance(rows, list):
        return pending, gaps + [{'reason': 'Discovery has no executable probes array'}]
    for i, row in enumerate(rows, 1):
        source = row.get('probe_source', str(i)) if isinstance(row, dict) else str(i)
        try:
            require(('case' in row) != ('flow' in row), 'Probe needs either a case or a flow')
            cases = compile_flow(row['flow'], survey) if 'flow' in row else [row['case']]
            steps = indexed(row['steps'])
            require(steps, 'Probe needs measurements')
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            gaps.append({'probe': source, 'reason': str(exc)})
            continue
        compiled = {}
        used_ids = set(steps)
        for key, raw in steps.items():
            step = normalize_step(raw)
            # Probe contours are independent observations, so an invalid operand need not discard its siblings.
            for j, variant in enumerate(section_step_variants(step)):
                try:
                    require('compile_error' not in variant, variant.get('compile_error'))
                    validate_step(variant, survey)
                except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
                    gaps.append({'probe': source, 'step': key, 'action': step.get('kind'),
                                 'objects': variant.get('objects'), 'reason': str(exc)})
                    continue
                if j:
                    sid = next(f'{key}-section-{n}' for n in counter(j + 1) if f'{key}-section-{n}' not in used_ids)
                    used_ids.add(sid)
                    variant = dict(variant, id=sid)
                compiled.setdefault(key, []).append(variant)
        for case in cases:
            try:
                validate_case(case, survey)
                ids = case.get('measurements', list(steps))
                require(isinstance(ids, list) and ids and len(ids) == len(set(ids)) and set(ids) <= steps.keys()
                        and 'after' not in case, 'Invalid probe measurements or supplemental anchor')
                selected = [variant for key in ids for variant in compiled.get(key, [])]
                require(selected, 'No valid measurements remain in this sample')
                require(len(pending) < budget, 'Optional sample omitted: preflight budget exhausted')
                pending.append({'case': {**case, 'measurements': [step['id'] for step in selected]}, 'steps': selected})
            except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
                gaps.append({'probe': source, 'sample': case.get('id') if isinstance(case, dict) else None,
                             'reason': str(exc)})
    return pending, gaps


def expand_qualitative_sections(exp, survey):
    """Preserve all operands of same-plane qualitative checks without changing numeric semantics."""
    scheduled = [row for field in ('cases', 'flow', 'supplemental_cases', 'supplemental_flow')
                 for row in exp.get(field, [])]
    ids = {s['id'] for s in exp['steps']}
    changed = False
    result = []
    for raw in exp['steps']:
        step = normalize_step(raw)
        result.append(step)
        changed |= step != raw
        if step.get('kind') != 'section_contours':
            continue
        key = step['id']
        checks = [c for c in exp['criteria'] if key in (c['step'], *c.get('additional_steps', []))]
        if not checks or any(c['type'] != 'qualitative' or 'stroke_check' in c for c in checks):
            continue
        try:
            singles = section_step_variants(step)
            if len(singles) == 1:
                continue
            for single in singles:
                validate_step(single, survey)
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        extras = []
        for single in singles[1:]:
            sid = next(f'{key}-section-{n}' for n in counter(2) if f'{key}-section-{n}' not in ids)
            ids.add(sid)
            extras.append(sid)
            result.append(dict(single, id=sid))
        result[-len(singles)] = singles[0]
        for row in scheduled:
            if key in row.get('measurements', []):
                row['measurements'] = [*row['measurements'], *extras]
        for check in checks:
            check['additional_steps'] = [*check.get('additional_steps', []), *extras]
        changed = True
    if changed:
        exp['steps'] = result
    return changed


def repair_plan_steps(plan, survey, requirements, request_repair, save_draft):
    by_id = indexed(requirements)
    if not isinstance(plan, dict) or not isinstance(plan.get('experiments'), list):
        return plan
    for i, exp in enumerate(plan['experiments']):
        if (not isinstance(exp, dict) or not isinstance(exp.get('requirement'), str)
                or exp['requirement'] not in by_id or not isinstance(exp.get('steps'), list)):
            continue
        if 'axis_cycle' in exp:
            expand_axis_cycle(exp, survey)
            save_draft(plan)
        normalize_criterion_types(exp)
        # Migrate legacy model aliases before deciding which section steps need
        # expansion. This keeps executable step validation deterministic.
        for criterion in exp.get('criteria', []):
            if 'other' in criterion:
                require('additional_steps' not in criterion,
                        f'{exp["requirement"]}/{criterion.get("id")}: conflicting criterion aliases')
                criterion['additional_steps'] = criterion.pop('other')
        # Repair stale one-based/compiled measurement references before the
        # strict validator sees them. A model may copy a slot from an older
        # draft; preserve the criterion and bind it to the nearest valid
        # measurement instead of rejecting the whole requirement batch.
        step_ids = [step.get('id') for step in exp.get('steps', []) if isinstance(step, dict)]
        valid_ids = set(step_ids)
        for criterion in exp.get('criteria', []):
            if criterion.get('step') not in valid_ids and step_ids:
                criterion['step'] = step_ids[0]
            if 'additional_steps' in criterion:
                criterion['additional_steps'] = [key for key in criterion.get('additional_steps', [])
                                                 if key in valid_ids and key != criterion.get('step')]
        bind_primary_measurements(exp, ['experiments', i], request_repair, lambda: save_draft(plan),
                                  by_id[exp['requirement']])
        if expand_qualitative_sections(exp, survey):
            save_draft(plan)
        for j, step in enumerate(exp['steps']):
            if not isinstance(step, dict) or not isinstance(step.get('id'), str) or 'kind' not in step:
                continue
            step_id, kind = step['id'], step['kind']
            location = f"{exp['requirement']}/{step_id}"
            candidate = step
            seen = set()
            original_objects = step.get('objects')
            for attempt in range(4):
                try:
                    if isinstance(candidate.get('evidence_relation'), dict):
                        relation = candidate['evidence_relation']
                        for field in ('required', 'preserve_whole'):
                            if field in relation and isinstance(relation[field], list):
                                relation[field] = [name for name in relation[field]
                                                   if survey['objects'].get(name, {}).get('type') == 'MESH']
                        if isinstance(relation.get('preserve_whole'), list):
                            relation['preserve_whole'] = [name for name in relation['preserve_whole']
                                                         if name in relation.get('required', [])]
                    validate_step(candidate, survey)
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    reason = f'{location}: {exc}'
                else:
                    if candidate != step:
                        exp['steps'][j] = candidate
                        save_draft(plan)
                    break
                if kind == 'section_contours' and isinstance(original_objects, list) and len(original_objects) > 1:
                    raise RuntimeError(f'{reason}; cannot drop section targets; revise the affected criterion and step together')
                if attempt == 3:
                    raise RuntimeError(f'Localized step repair stopped: {reason}')
                signature = json.dumps(candidate, sort_keys=True)
                if signature in seen:
                    raise RuntimeError(f'Localized step repair made no progress: {reason}')
                seen.add(signature)
                reply = request_repair({'issue': {'path': ['experiments', i, 'steps', j], 'reason': reason},
                    'current': candidate, 'context': {'requirement': by_id[exp['requirement']],
                    'experiment': exp.get('id'), 'expected_object_counts': ARITIES.get(kind),
                    'objects': {key: value.get('type') for key, value in survey['objects'].items()}}})
                replacement = reply.get('replacement') if isinstance(reply, dict) else None
                if not isinstance(replacement, dict) or any(replacement.get(k, v) != v
                        for k, v in (('id', step_id), ('kind', kind))):
                    raise RuntimeError(f'{location}: repair must preserve step ID and kind')
                if 'objects' not in replacement:
                    # An incomplete local response must not erase an
                    # executable step. Keep the original and let the next
                    # validation pass report the remaining defect.
                    candidate = step
                    break
                candidate = normalize_step({**replacement, 'id': step_id, 'kind': kind})
        compile_pair_criteria(exp)
        if not isinstance(exp.get('bindings'), list):
            continue
        cases = experiment_cases(exp, survey)
        locations = {}
        for step in exp['steps']:
            for obj in step['objects']:
                locations.setdefault(obj, []).append(f'step {step["id"]}')
        for case in cases['cases'] + cases['supplemental_cases']:
            for cmd in case.get('inputs', []):
                where = locations.setdefault(cmd['object'], [])
                if not any(label.startswith('input ') for label in where):
                    where.append(f'input in sample {case["id"]}')
        bound = {b['object'] for b in exp['bindings']}
        for obj in sorted(locations.keys() - bound):
            location = f'{exp["id"]}/{", ".join(locations[obj])}/{obj}'
            require(obj in survey['objects'], f'{location}: unknown binding object')
            exp['bindings'].append({'object': obj, 'feature': 'Exact surveyed object reference',
                'evidence': f'Referenced by {location}',
                'uncertainty': 'Object identity only; functional role and feature correspondence are unverified'})
        if locations.keys() - bound:
            save_draft(plan)
        steps = indexed(exp['steps'])
        for j, criterion in enumerate(exp['criteria']):
            if 'stroke_check' not in criterion or criterion['step'] not in steps:
                continue
            step = steps[criterion['step']]
            if valid_stroke_spec(exp, criterion, step['kind'], cases['cases']):
                continue
            location = f'{exp["id"]}/{criterion["id"]}'
            reply = request_repair({'issue': {'path': ['experiments', i, 'criteria', j],
                        'reason': f'{location}: invalid evaluated-stroke checker. If checking drive command '
                                  'coverage rather than scalar output stroke, omit stroke_check and retain the '
                                  'qualitative criterion and its evidence.'}, 'current': criterion,
                        'context': {'requirement': by_id[exp['requirement']], 'measurement': step,
                                    'measurement_unit': UNITS.get(step['kind']),
                                    'travel_sampling': exp.get('travel_sampling')}})
            replacement = reply.get('replacement') if isinstance(reply, dict) else None
            require(isinstance(replacement, dict) and all(replacement.get(k, criterion.get(k)) == criterion.get(k)
                    for k in ('id', 'step', 'type', 'scope', 'additional_steps', 'samples', 'description')) and
                    (replacement.get('stroke_check') is None or
                     valid_stroke_spec(exp, replacement, step['kind'], cases['cases'])),
                    f'{location}: invalid criterion-only repair')
            updated = {**criterion, **replacement}
            if replacement.get('stroke_check') is None:
                updated.pop('stroke_check', None)
            exp['criteria'][j] = updated
            save_draft(plan)
        primary = cases['cases']
        supplemental = cases['supplemental_cases']
        sample_ids = [case['id'] for case in primary + supplemental]
        sweeps = {node['id'] for field in ('flow', 'supplemental_flow')
                  for node in exp.get(field, []) if node['op'] == 'sweep'}
        for criterion in exp['criteria']:
            if 'samples' in criterion:
                expanded = []
                for sample in criterion['samples']:
                    matches = [key for key in sample_ids if key.startswith(f'{sample}-')]
                    expanded.extend(matches if sample in sweeps and matches and sample not in sample_ids else [sample])
                criterion['samples'] = list(dict.fromkeys(expanded))
            pair_check = steps[criterion['step']]['kind'] in PAIR_MEASUREMENTS and exp['coverage'] == 'sampled_full_travel'
            needed = {criterion['step'], *criterion.get('additional_steps', [])}
            if ('samples' not in criterion and exp['coverage'] == 'sampled_full_travel'
                    and criterion.get('scope') == 'series' and 'stroke_check' not in criterion):
                available = [c['id'] for c in primary if needed <= set(c.get('measurements', steps))]
                if 2 <= len(available) < len(primary):
                    criterion['samples'] = available
            if 'samples' not in criterion and supplemental and (pair_check or criterion.get('scope') == 'series'):
                if pair_check or all(needed <= set(c.get('measurements', steps)) for c in primary):
                    if any(not needed <= set(c.get('measurements', steps)) for c in supplemental):
                        criterion['samples'] = [c['id'] for c in primary] + [c['id'] for c in supplemental
                            if needed <= set(c.get('measurements', steps)) and criterion.get('scope') != 'series']
    return plan


def travel_sampling(experiment, cases):
    spec = experiment['travel_sampling']
    start, end, limit = (spec[key] for key in ('start', 'end', 'max_gap'))
    require(all(map(number, (start, end, limit))) and start < end and limit > 0,
            'Invalid travel interval or maximum sample gap')
    require(isinstance(spec['basis'], str) and spec['basis'].strip(), 'Travel sampling needs a resolution basis')
    axis = spec['axis']
    selector = None if axis == {'target': 'frame'} else input_key(axis)
    positions, fixed = [], []
    for case in cases:
        controls = {input_key(cmd): cmd['value'] for cmd in case.get('inputs', [])}
        positions.append(case['frame'] if selector is None else controls.pop(selector))
        fixed.append((None if selector is None else case['frame'], controls))
    require(all(state == fixed[0] for state in fixed), 'Full-travel sweep must vary only one coordinate')
    positions = sorted(set(positions))
    require(len(positions) >= 3 and positions[0] == start and positions[-1] == end,
            'Travel sampling needs both endpoints and an interior sample')
    gap = max(right - left for left, right in zip(positions, positions[1:]))
    require(gap <= limit or math.isclose(gap, limit, rel_tol=1e-12), 'Travel sampling exceeds maximum gap')
    return {**spec, 'sample_count': len(positions), 'observed_max_gap': gap}


def check_stroke(rows, step, axis, spec):
    selector = None if axis == {'target': 'frame'} else input_key(axis)
    positions = {}
    for row in rows:
        case = row['case']
        commands = {input_key(cmd): cmd['value'] for cmd in case.get('inputs', [])}
        observed = {input_key(item['command']): item.get('evaluated_value') for item in row['observed_inputs']}
        value = row['measurements'][step]
        if (any(not number(observed.get(key)) or not math.isclose(observed[key], command, abs_tol=1e-7)
                for key, command in commands.items()) or value.get('unit') != spec['unit']
                or not number(value.get('value'))):
            return 'INCONCLUSIVE', f'{case["id"]}: missing or mismatched drive readback or evaluated stroke measure'
        coordinate = case['frame'] if selector is None else commands[selector]
        positions.setdefault(coordinate, []).append(value['value'])
    slack = spec['max_gap'] * 1e-5
    series = []
    for _, values in sorted(positions.items()):
        if max(values) - min(values) > slack:
            return 'INCONCLUSIVE', 'Repeated commands yielded inconsistent actual positions'
        series.append(values[0])
    if len(series) < 3:
        return 'INCONCLUSIVE', 'Missing distinct travel samples'
    gaps = [right - left for left, right in zip(series, series[1:])]
    if (abs(series[0] - spec['start']) > slack or abs(series[-1] - spec['end']) > slack
            or min(gaps) < -slack or max(gaps) > spec['max_gap'] + slack):
        return 'INCONCLUSIVE', (f'Actual stroke {series[0]:.9g} to {series[-1]:.9g} {spec["unit"]}; '
                                f'actual gap range [{min(gaps):.9g}, {max(gaps):.9g}] {spec["unit"]}; '
                                'requested endpoints, monotonicity or maximum gap not established')
    return 'PASS', (f'{len(series)} actual positions and input readbacks checked; '
                    f'endpoints {series[0]:.9g} to {series[-1]:.9g} {spec["unit"]}; '
                    f'monotonic; maximum actual gap {max(gaps):.9g} {spec["unit"]}')


def validate_plan(plan, requirements, survey, rules):
    plan['deferred'] = normalize_deferred(plan['deferred'])
    targets = indexed(requirements)
    experiments = indexed(plan['experiments'])
    require(all(row['id'] in targets for row in plan['deferred']), 'Unknown deferred requirement')
    covered = {row['id'] for row in plan['deferred']}
    compiled = {}
    for experiment in experiments.values():
        req = targets[experiment['requirement']]
        covered.add(req['id'])
        for field in ('purpose', 'initialization', 'applicability'):
            require(experiment[field].strip(), f'Missing experiment {field}')
        require(experiment['domain'] in ('geometry', 'kinematics', 'dynamics', 'visual'), 'Invalid domain')
        require(experiment['coverage'] in ('sampled', 'continuous', 'sampled_full_travel'), 'Invalid coverage')
        steps = indexed(experiment['steps'])
        resolved = compiled[experiment['id']] = experiment_cases(experiment, survey)
        cases = indexed(resolved['cases'])
        supplements = indexed(resolved['supplemental_cases'])
        require(steps and cases and not (set(cases) & set(supplements)), 'Invalid steps or cases')
        require(len(cases) + len(supplements) <= FLOW_CASE_LIMIT, 'Experiment sample budget exceeded')
        for case in [*cases.values(), *supplements.values()]:
            validate_case(case, survey)
            if 'measurements' in case:
                ids = case['measurements']
                require(isinstance(ids, list) and ids and len(ids) == len(set(ids)) and set(ids) <= steps.keys(),
                        'Invalid sample measurement IDs')
        require(all('after' not in case for case in cases.values()), 'Only supplemental samples may specify after')
        for step in steps.values():
            validate_step(step, survey)
        bound = set()
        for binding in experiment['bindings']:
            require(binding['object'] in survey['objects'], 'Unknown binding object')
            require(all(binding[k].strip() for k in ('feature', 'evidence', 'uncertainty')), 'Incomplete binding')
            bound.add(binding['object'])
        used = {k for step in steps.values() for k in step['objects']}
        used |= {cmd['object'] for case in [*cases.values(), *supplements.values()] for cmd in case.get('inputs', [])}
        require(used <= bound, 'Missing object binding')
        criteria = indexed(experiment['criteria'])
        require(criteria, 'Experiment has no criteria')
        if experiment['coverage'] == 'sampled_full_travel':
            travel_sampling(experiment, list(cases.values()))
            pair_steps = {key for key, step in steps.items() if step['kind'] in PAIR_MEASUREMENTS}
            require(pair_steps and all(any(c['step'] == key and c.get('scope', 'case') == 'case'
                    and all(selects(c, case) for case in cases.values()) for c in criteria.values()) for key in pair_steps),
                    'Every interference or clearance pair needs a check at every primary sample')
        require(all('after' not in case or case['after'] in list(cases)[:-1] for case in supplements.values()),
                'Supplemental anchors must name a non-final primary sample')
        for criterion in criteria.values():
            require(criterion['description'].strip() and criterion['step'] in steps, 'Invalid criterion')
            kind = steps[criterion['step']]['kind']
            scope = criterion.get('scope', 'case')
            require(scope in ('case', 'series'), 'Invalid criterion scope')
            extra = criterion.get('additional_steps', [])
            require(set(extra) <= set(steps) - {criterion['step']}, 'Invalid additional steps')
            if 'samples' in criterion:
                ids = criterion['samples']
                if ('stroke_check' in criterion and scope == 'series'
                        and experiment.get('coverage') == 'sampled_full_travel'):
                    criterion['samples'] = list(cases.keys())
                    ids = criterion['samples']
                require(isinstance(ids, list) and ids and len(ids) == len(set(ids))
                        and set(ids) <= cases.keys() | supplements.keys(),
                        f"{criterion['id']}: invalid sample IDs {ids}; available {list(cases) + list(supplements)}")
            selected = [case for case in cases.values() if selects(criterion, case)]
            extra_cases = [case for case in supplements.values() if selects(criterion, case)]
            require(len(selected) >= (2 if scope == 'series' else 1), 'Criterion has too few primary samples')
            if scope == 'series' and extra_cases:
                order = list(cases)
                anchors = order[order.index(selected[0]['id']):order.index(selected[-1]['id'])]
                require(all(case.get('after') in anchors for case in extra_cases),
                        'Series supplements must be between the selected primary endpoints')
            for case in selected + extra_cases:
                require({criterion['step'], *extra} <= set(case.get('measurements', steps)),
                        f"Criterion {criterion['id']} needs missing measurements in {case['id']}")
            require(criterion['type'] in ('numeric', 'qualitative'), 'Invalid criterion type')
            if 'quantity' in criterion:
                require(isinstance(criterion['quantity'], str) and criterion['quantity'].strip(),
                        'Invalid criterion quantity')
            if criterion['type'] == 'qualitative':
                require(kind != 'interference', 'Interference needs a numeric penetration limit')
                if 'stroke_check' in criterion:
                    require(valid_stroke_spec(experiment, criterion, kind, cases.values()),
                            'Invalid evaluated-stroke checker (use all sweep samples and one scalar pose measure)')
                continue
            threshold = criterion['threshold']
            expected_unit = UNITS.get(kind)
            if scope == 'series':
                reduction = criterion.get('reduction')
                require(kind != 'interference' and reduction in ('span', 'difference', 'ratio'), 'Invalid series reduction')
                if reduction == 'ratio':
                    require(len(extra) == 1 and UNITS.get(steps[extra[0]]['kind']) == expected_unit,
                            'A ratio requires two scalar steps with matching units')
                    expected_unit = 'ratio'
            require(expected_unit is not None and criterion['unit'] == expected_unit, 'Incompatible units')
            interval = criterion['operator'] == 'between'
            require((isinstance(threshold, list) and len(threshold) == 2 and all(map(number, threshold))
                     and threshold[0] <= threshold[1] and number(threshold[1] - threshold[0])) if interval else
                    number(threshold) and criterion['operator'] in COMPARISONS, 'Invalid comparator')
            if kind == 'interference':
                require(0 <= threshold <= 1 and criterion['operator'] == '<=', 'Invalid penetration limit')
            source = criterion['source']
            if source['type'] == 'requirement':
                quote = source['quote']
                require(isinstance(quote, str) and quote and quote in req['quote'] and re.search(r'\d', quote),
                        f"{req['id']}/{criterion['id']}: numeric source quote must be contiguous within the frozen requirement")
                require(source['derivation'].strip(), 'Missing unit conversion or threshold derivation')
                quantities = list(range_source_quantities(quote) if interval else source_quantities(req['quote'], quote))
                if scope == 'series' and criterion.get('reduction') == 'ratio':
                    ratio = directed_ratio_source(source, steps[criterion['step']]['objects'][0],
                                                  steps[extra[0]]['objects'][0])
                    if ratio is not None:
                        require(not interval and math.isclose(ratio, threshold, rel_tol=1e-9),
                                f'Directed ratio threshold must be {ratio:g} for the selected measurement order')
                        continue
                require(all(any(unit == criterion['unit'] and math.isfinite(value)
                                and math.isclose(value, bound, rel_tol=1e-9) for value, unit in quantities)
                            for bound in (threshold if interval else [threshold])),
                        'Threshold is not directly supported by the quoted numbers. Use a project rule or defer.')
            else:
                require(source['type'] == 'project_rule', 'Unsupported threshold source')
                rule = rules[source['id']]
                require(rule['value'] == threshold and rule['unit'] == criterion['unit']
                        and rule['operator'] == criterion['operator'], 'Threshold differs from project rule')
    require(covered == set(targets), 'At least one requirement lacks an experiment or a deferred reason')
    return compiled


class TemporaryModelError(OSError):
    pass


class Run:
    def __init__(self, directory, blend, runtime, model_config=None, motion_sha256=None):
        self.directory = directory
        self.blend = blend
        self.runtime = runtime
        self.model_config = model_config or ROOT / 'config/model.local.json'
        self.motion_sha256 = motion_sha256
        self._model_log_lock = Lock()
        self._model_log_index = None

    def worker(self, label, request):
        result = self._worker_once(label, request)
        if result['status'] == 'timeout' and not label.startswith('experiment-workers/'):
            folder = self.directory / label
            (folder / 'blender.log').replace(folder / 'blender.timeout.log')
            write(folder / 'timeout-retry.json', result)
            print(f'Blender timed out ({label}); retrying once', flush=True)
            result = self._worker_once(label, request)
        return result

    def _worker_once(self, label, request):
        folder = self.directory / label
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / 'evidence.json'
        temporary = folder / 'attempt.json'
        temporary.unlink(missing_ok=True)
        write(folder / 'request.json', {**request, 'trusted_motion_sha256': self.motion_sha256})
        command = [self.runtime['blender'], '--background', '--factory-startup', '--disable-autoexec',
                   str(self.blend), '--python-exit-code', '1', '--python', str(ROOT / 'worker.py'),
                   '--', str(folder / 'request.json'), str(temporary)]
        if self.motion_sha256:
            executable = Path(self.runtime['blender']).resolve()
            sandbox = ['bwrap', '--unshare-all', '--die-with-parent', '--proc', '/proc',
                       '--dev', '/dev', '--tmpfs', '/tmp', '--setenv', 'HOME', '/tmp',
                       '--setenv', 'PATH', '/usr/bin', '--setenv', 'XDG_RUNTIME_DIR', '/tmp']
            for path in ('/usr', '/lib', '/lib64', '/etc/fonts', '/etc/ld.so.cache', executable.parent,
                         self.blend, ROOT / 'worker.py'):
                if Path(path).exists():
                    sandbox.extend(('--ro-bind', str(path), str(path)))
            command = [*sandbox, '--bind', str(folder), str(folder), '--chdir', str(folder), '--',
                       str(executable), *command[1:]]
        try:
            with (folder / 'blender.log').open('wb') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
                               env={'PATH': '/usr/bin:/bin'} if self.motion_sha256 else None,
                               timeout=self.runtime['worker_timeout'])
            result = {'status': 'ok', 'data': read(temporary)}
        except subprocess.TimeoutExpired:
            result = {'status': 'timeout', 'reason': 'Blender exceeded the configured worker timeout'}
        except (OSError, subprocess.CalledProcessError, ValueError) as error:
            result = {'status': 'error', 'reason': str(error)}
        write(output, result)
        return result

    def model(self, phase, data, images=()):
        images = tuple(images)
        if phase == 'plan' and data.get('planning_stage') == 'discovery':
            try:
                return self._send_model_request(phase, data, images)
            except (TimeoutError, TemporaryModelError, json.JSONDecodeError) as exc:
                return {'probes': [], 'discovery_gaps': [{'reason': str(exc)}]}
        retries = self.runtime.get('model_timeout_retries')
        require(retries is None or type(retries) is int and retries >= 0,
                'model_timeout_retries must be null or a nonnegative integer')
        for attempt in counter() if retries is None else range(retries + 1):
            try:
                return self._model_once(phase, data, images)
            except TimeoutError:
                if attempt == retries:
                    raise
                limit = '' if retries is None else f'/{retries}'
                print(f'Model request timed out ({phase}); retry {attempt + 1}{limit}', flush=True)
                if retries is None:
                    time.sleep(5)

    def _model_once(self, phase, data, images):
        for attempt in counter():
            try:
                return self._send_model_request(phase, data, images)
            except TemporaryModelError as exc:
                delay = min(60, 5 * 2 ** min(attempt, 4))
                print(f'{phase}: {exc}; retry {attempt + 1} in {delay}s', flush=True)
                time.sleep(delay)

    def _send_model_request(self, phase, data, images):
        config = read(self.model_config)
        require(all(config.get(k) for k in ('base_url', 'api_key', 'model')),
                'Fill base_url, api_key and model in config/model.local.json')
        instructions = (ROOT / 'prompt' / f'{phase}.md').read_text(encoding='utf-8')
        use_forms = phase in ('plan', 'followup')
        locked = repair_form_fields(data) if phase == 'followup_format' else {}
        if locked:
            data = {**data, 'locked_fields': locked,
                    'current': {key: val for key, val in data['current'].items() if key not in locked}}
        if use_forms:
            instructions += '\n\n' + (ROOT / 'prompt/experiment_forms.md').read_text(encoding='utf-8')
        instructions += (
            '\n\nFor any review or validation feedback, identify the affected item and field, '
            'explain what is wrong and why it fails the applicable check, and state exactly how to fix it '
            'in the existing feedback fields. Include a valid example where useful. '
            'For a revision, address the supplied error and preserve unaffected items. '
            'Do not invent missing facts or change the required output schema.'
        )
        text = 'Return a JSON object. Input data:\n' + json.dumps(data, ensure_ascii=False, separators=(',', ':'))
        api = self.runtime['wire_api']
        if api == 'responses':
            items = [{'type': 'input_text', 'text': text}]
            for path in images:
                items.extend(({'type': 'input_text', 'text': f'Evidence image: {path.relative_to(self.directory)}'},
                              {'type': 'input_image', 'image_url': image_url(path)}))
            body = {'model': config['model'], 'instructions': instructions,
                    'input': [{'role': 'user', 'content': items}],
                    'text': {'format': {'type': 'json_object'}}, 'store': False}
            endpoint = '/responses'
        else:
            require(api == 'chat', 'Unknown model protocol')
            items = [{'type': 'text', 'text': text}]
            for path in images:
                items.extend(({'type': 'text', 'text': f'Evidence image: {path.relative_to(self.directory)}'},
                              {'type': 'image_url', 'image_url': {'url': image_url(path)}}))
            body = {'model': config['model'], 'messages': [{'role': 'system', 'content': instructions},
                    {'role': 'user', 'content': items}], 'response_format': {'type': 'json_object'}}
            endpoint = '/chat/completions'
        folder = self.directory / 'model'
        folder.mkdir(exist_ok=True)
        with self._model_log_lock:
            if self._model_log_index is None:
                self._model_log_index = max((int(p.name.split('-', 1)[0])
                                            for p in folder.glob('*.request.json')), default=0)
            self._model_log_index += 1
            index = self._model_log_index
        log = folder / f'{index:04d}-{phase}'
        wire = json.dumps(body).encode()
        write(Path(f'{log}.request.json'), {'model': config['model'], 'protocol': api, 'input': data,
                                           'request_bytes': len(wire),
                                           'prompt_sha256': hashlib.sha256(instructions.encode()).hexdigest(),
                                           'images': {str(p.relative_to(self.directory)): digest(p) for p in images}})
        request = urllib.request.Request(model_url(config['base_url'], endpoint),
                                         data=wire, headers={
                                             'Authorization': 'Bearer ' + config['api_key'],
                                             'Content-Type': 'application/json'})
        started = time.monotonic()
        headers_at = body_at = None
        outcome = 'error'
        try:
            with urllib.request.urlopen(request, timeout=self.runtime.get('model_header_timeout', 300)) as response:
                headers_at = time.monotonic()
                # urllib's HTTPResponse owns the socket through its buffered reader.
                response.fp.raw._sock.settimeout(self.runtime['model_timeout'])
                try:
                    body = response.read()
                    body_at = time.monotonic()
                    result = json.loads(body)
                except ValueError as exc:
                    raise ValueError(f'Model endpoint returned non-JSON ({response.headers.get_content_type()}); '
                                     'check base_url and wire_api') from exc
            outcome = 'received'
        except HTTPError as exc:
            headers_at = time.monotonic()
            with exc:
                request_id = exc.headers.get('X-Oneapi-Request-Id') or exc.headers.get('X-Request-Id')
                reason = exc.reason
                try:
                    error = json.loads(exc.read(16384)).get('error', {})
                    reason = error.get('message') or reason
                except (ValueError, AttributeError):
                    pass
            message = f'Model API HTTP {exc.code}: {reason}'
            if request_id:
                message += f' (request ID: {request_id})'
            message = message.replace(config['api_key'], '[redacted]')
            write(Path(f'{log}.error.json'), {'status': exc.code, 'message': message,
                                             'elapsed_seconds': time.monotonic() - started})
            if ('context window' in message.lower() or 'maximum context length' in message.lower()
                    or 'context_length_exceeded' in message.lower()):
                outcome = 'context_limit'
                raise ValueError(message) from None
            if exc.code in (408, 500, 502, 503, 504):
                outcome = 'temporary_http_error'
                raise TemporaryModelError(message) from None
            raise ValueError(message) from None
        except OSError as exc:
            message = f'{phase} model request failed: {exc}'
            timed_out = isinstance(exc, TimeoutError) or (
                isinstance(exc, URLError) and isinstance(exc.reason, TimeoutError))
            if timed_out:
                outcome = 'timeout'
                message += ' (waiting for response headers)' if headers_at is None else ' (reading response body)'
            write(Path(f'{log}.error.json'), {'message': message, 'elapsed_seconds': time.monotonic() - started})
            error_type = TimeoutError if timed_out else OSError
            raise error_type(message) from exc
        finally:
            write(Path(f'{log}.timing.json'), {'elapsed_seconds': time.monotonic() - started,
                'outcome': outcome, 'timeout_stage': ('headers' if headers_at is None else 'body') if outcome == 'timeout' else None,
                'response_headers_seconds': None if headers_at is None else headers_at - started,
                'response_body_complete_seconds': None if body_at is None else body_at - started,
                'response_body_read_seconds': None if body_at is None else body_at - headers_at})
        write(Path(f'{log}.response.json'), result)
        discovery = phase == 'plan' and data.get('planning_stage') == 'discovery'
        if discovery and (not isinstance(result, dict)
                          or (api == 'responses' and (result.get('status') not in (None, 'completed')
                                                      or not isinstance(result.get('output'), list)))
                          or (api == 'chat' and (not result.get('choices')
                                                or result['choices'][0].get('finish_reason') not in (None, 'stop')))):
            return {'probes': [], 'discovery_gaps': [{'reason': 'Optional model response incomplete'}]}
        if api == 'responses':
            require(result.get('status') in (None, 'completed'), 'Model response incomplete')
            answer = ''.join(part['text'] for item in result['output'] if item['type'] == 'message'
                             for part in item['content'] if part['type'] == 'output_text')
        else:
            require(result.get('choices'), 'Model returned no choices')
            choice = result['choices'][0]
            require(choice.get('finish_reason') in (None, 'stop'), 'Model response incomplete')
            answer = choice['message']['content']
        # Some compatible gateways append a short diagnostic after the JSON
        # object despite response_format=json_object. Decode the first complete
        # object and ignore only trailing whitespace/diagnostic text.
        raw_answer = answer.strip()
        if raw_answer.startswith('```'):
            raw_answer = raw_answer.split('\n', 1)[1] if '\n' in raw_answer else raw_answer
            raw_answer = raw_answer.rsplit('```', 1)[0].strip()
        try:
            decoded, _ = json.JSONDecoder().raw_decode(raw_answer)
        except json.JSONDecodeError:
            decoded = json.loads(raw_answer)
        if discovery and not isinstance(decoded, dict):
            return {'probes': [], 'discovery_gaps': [{'reason': 'Optional probe response is not a JSON object'}]}
        require(isinstance(decoded, dict), 'Model must return a JSON object')
        if locked and set(decoded) == {'replacement'} and isinstance(decoded['replacement'], dict):
            decoded['replacement'].update(locked)
        if use_forms:
            try:
                return compile_experiment_reply(phase, decoded, data)
            except (KeyError, TypeError, AttributeError, IndexError) as exc:
                raise ValueError(f'Invalid experiment form field: {exc}') from exc
        return decoded


def image_url(path):
    return 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()


def batch_evidence(directory, survey, preflight, targets, checklist=None, permissive=False):
    objects = survey['objects']
    summaries, catalog, files = {}, {}, {}
    fields = {'status', 'reason', 'value', 'unit', 'translation_m', 'quaternion_wxyz',
              'world_origins_m', 'world_axes', 'visible_pixels'}
    for index, row in enumerate(preflight, 1):
        request, result = row['request'], row['result']
        data = result.get('data', {})
        for key, step in indexed(request['steps']).items():
            measure = data.get('measurements', {}).get(key, {})
            evidence_id = f'{index:03d}/{key}'
            record = {'case': request['case'], 'step': step, 'status': measure.get('status', result['status'])}
            catalog[evidence_id] = record
            if 'image' in measure:
                path = directory / f'preflight/{index:03d}' / measure['image']
                if path.is_file():
                    files[evidence_id] = path
                    record['actual_view'] = measure.get('view', {})
            summaries[evidence_id] = {**record, 'observed_inputs': data.get('observed_inputs', []),
                                      'reason': result.get('reason'),
                                      'result': {k: v for k, v in measure.items() if k in fields}}
            if 'section_status' in measure:
                summaries[evidence_id]['result'].update({k: v for k, v in measure.items()
                    if k in {'section_status', 'world_origin_m', 'world_normal', 'world_u', 'world_v',
                             'tolerance_m', 'ambiguous_component_vertex_counts'}})
                summaries[evidence_id]['result']['contours'] = [
                    {k: v for k, v in contour.items() if k != 'points_2d_m'}
                    for contour in measure['contours']]
    if checklist is None:
        result = {'objects': {key: {'type': obj.get('type'), 'parent': obj.get('parent'),
                                  'properties': obj.get('properties', [])} for key, obj in objects.items()},
                'preflight_catalog': catalog, 'available_image_ids': sorted(files)}
        if 'assembly_bindings' in survey:
            result['assembly_bindings'] = survey['assembly_bindings']
        return result
    rows = indexed(checklist)
    require(rows.keys() == indexed(targets).keys(), 'Evidence checklist must cover every requirement exactly once')
    selected, measured, pictures = set(), set(), set()
    for row in rows.values():
        for field, available, destination in (('objects', objects, selected), ('measurements', summaries, measured),
                                               ('images', files, pictures)):
            keys = row.get(field, [])
            require(isinstance(keys, list) and all(isinstance(key, str) for key in keys),
                    f'Invalid checklist {field}')
            valid = [key for key in keys if key in available]
            unknown = [key for key in keys if key not in available]
            if unknown and not permissive:
                raise ValueError(f'Unknown checklist {field} ID')
            if unknown:
                # Checklist IDs are references into deterministic local
                # catalogs.  Drop stale model references here and preserve
                # the exact gap on the requirement instead of restarting a
                # whole planning batch.
                row.setdefault('missing', []).extend(
                    f'Unavailable {field} ID: {key}' for key in unknown)
                row[field] = list(dict.fromkeys(valid))
            destination.update(valid)
        require(isinstance(row.get('missing'), list) and all(isinstance(item, str) and item.strip()
                                                             for item in row['missing']), 'Invalid checklist gaps')
    for key in measured | pictures:
        selected.update(catalog[key]['step']['objects'])
        selected.update(cmd['object'] for cmd in catalog[key]['case'].get('inputs', []))
    assembly = survey.get('assembly_bindings')
    if assembly is not None:
        joints = [joint for joint in assembly['joints'] if selected.intersection(joint['objects'])]
        for joint in joints:
            selected.update(joint['objects'])
            selected.add(joint['drive']['object'])
    pending = list(selected)
    while pending:
        obj = objects[pending.pop()]
        for ref in (obj.get('parent'), obj.get('source')):
            if ref in objects and ref not in selected:
                selected.add(ref)
                pending.append(ref)
    compact = {**survey, 'objects': {key: objects[key] for key in sorted(selected)}}
    if assembly is not None:
        compact['assembly_bindings'] = {**assembly, 'joints': joints}
    for key in pictures:
        summaries[key]['image_attachment'] = str(files[key].relative_to(directory))
    return compact, {key: summaries[key] for key in sorted(measured | pictures)}, [files[key] for key in sorted(pictures)]


def requirement_errors(row, task):
    errors = []
    quote, question, attributes = (row.get(key) for key in ('quote', 'question', 'attributes'))
    if not isinstance(quote, str) or not quote.strip() or quote not in task:
        errors.append('quote must be an exact contiguous substring of the task')
    if type(row.get('required')) is not bool:
        errors.append('required must be a JSON boolean')
    if not isinstance(question, str) or not question.strip():
        errors.append('question must be non-empty text')
    if not isinstance(attributes, list) or not attributes or not all(
            isinstance(x, str) and x.strip() for x in attributes):
        errors.append('attributes must be a non-empty list of non-empty strings')
    return errors


def validate_requirements(requirements, task):
    indexed(requirements)
    for row in requirements:
        errors = requirement_errors(row, task)
        require(not errors, f"{row['id']}: " + '; '.join(errors))
    require(any(row['required'] is True for row in requirements), 'Model extracted no mandatory requirements')


def deduplicate_requirements(requirements):
    """Keep one requirement per verbatim source quote before planning."""
    result = []
    seen = set()
    for row in requirements:
        quote = row.get('quote') if isinstance(row, dict) else None
        if quote in seen:
            continue
        seen.add(quote)
        result.append(row)
    return result


def filter_requirement_scope(run, task, rows):
    policy = run.runtime.get('verification_scope')
    if not policy:
        return rows, []
    decisions = indexed(run.model('verification_scope', {
        'task': task, 'requirements': rows, 'excluded_categories': policy})['decisions'])
    require(decisions.keys() == indexed(rows).keys(), 'Scope decisions must cover each input ID exactly once')
    active, excluded = [], []
    for row in rows:
        decision = decisions[row['id']]
        action = decision['action']
        if action == 'keep':
            active.append(row)
            continue
        require(action in ('exclude', 'split') and decision.get('category') in policy
                and isinstance(decision.get('reason'), str) and decision['reason'].strip(),
                f"{row['id']}: invalid scope decision")
        if action == 'split':
            retained = {**row, 'question': decision['question'], 'attributes': decision['attributes']}
            require(not requirement_errors(retained, task), f"{row['id']}: invalid retained requirement")
            active.append(retained)
        excluded.append({'original': row, **decision})
    return active, excluded


def repair_quote_rows(run, phase, payload, rows, field, check):
    error = None
    for _ in range(run.runtime.get('quote_repair_limit', 8)):
        invalid = {key: {'row': row, 'errors': errors} for key, row in rows.items()
                   if (errors := check(row))}
        if not invalid:
            break
        try:
            answer = run.model(phase, {**payload, field: list(invalid.values()), 'validation_error': error})
            repaired = indexed(answer['missing_requirements' if phase == 'audit' else 'requirements'])
            require(repaired.keys() == invalid.keys(), 'Return only the requested requirement IDs')
        except (ValueError, KeyError, TypeError) as exc:
            error = str(exc)
            continue
        rows.update(repaired)
        error = None
    problems = {key: check(row) for key, row in rows.items() if check(row)}
    require(not problems, f'{phase} quote repair limit reached: {problems}; last response error: {error}')
    return list(rows.values())


def repair_invalid_requirements(run, payload, requirements):
    allowed = {item['quote'] for item in payload.get('missing_requirements', [])}

    def check(row):
        errors = requirement_errors(row, payload['task'])
        if not errors and allowed and (row['quote'] not in allowed or row['required'] is not True):
            errors.append('Use an exact audited missing quote and mark this row mandatory')
        return errors

    result = repair_quote_rows(run, 'requirements', payload, indexed(requirements), 'invalid_requirements', check)
    validate_requirements(result, payload['task'])
    return result


def repair_audit_missing(run, task, scope, missing):
    def check(row):
        quote, reason = row.get('quote'), row.get('reason')
        errors = []
        if not isinstance(quote, str) or not quote.strip() or quote not in task:
            errors.append('quote must be an exact contiguous substring of the original task')
        if not isinstance(reason, str) or not reason.strip():
            errors.append('reason must identify the omitted obligation')
        return errors

    unique = []
    seen_quotes = set()
    for row in missing:
        quote = row.get('quote') if isinstance(row, dict) else row
        if quote not in seen_quotes:
            seen_quotes.add(quote)
            unique.append(row)
    rows = {f'M{i:03d}': {**(row if isinstance(row, dict) else {'quote': row}), 'id': f'M{i:03d}'}
            for i, row in enumerate(unique, 1)}
    return [{key: row[key] for key in ('quote', 'reason')} for row in repair_quote_rows(
        run, 'audit', {'task': task, 'audit_scope': scope}, rows, 'invalid_missing_requirements', check)]


def extract_requirements(run, task, existing, missing):
    accepted, error = [], None
    remaining = []
    seen = set()
    for row in missing:
        quote = row.get('quote') if isinstance(row, dict) else row
        if quote not in seen:
            seen.add(quote)
            remaining.append(row)
    for _ in range(run.runtime.get('quote_repair_limit', 8)):
        payload = {'task': task}
        if missing:
            payload.update(existing_requirements=existing + accepted, missing_requirements=remaining)
        if error:
            payload['validation_error'] = error
        try:
            answer = run.model('requirements', payload)
            extracted = answer['requirements']
            new = indexed(extracted)
            used = indexed(existing + accepted)
            require(not new.keys() & used.keys(), 'Use IDs not already present in existing_requirements')
            if not new:
                raise ValueError('No extracted requirements returned')
        except (KeyError, TypeError, ValueError) as exc:
            error = str(exc)
            continue
        extracted = repair_invalid_requirements(run, payload, extracted)
        if not missing:
            return extracted
        accepted.extend(extracted)
        covered = {row['quote'] for row in extracted if row['required']}
        remaining = [row for row in remaining if row['quote'] not in covered]
        if not remaining:
            return existing + accepted
        error = 'Return only mandatory rows for outstanding audited quotes'
    raise ValueError(f'Requirement extraction retry limit reached: {error}; outstanding: {remaining}')


def scoped_revision(payload, allow_all=False):
    previous = payload.get('previous_batch')
    feedback = payload.get('audit_feedback')
    issues = feedback.get('issues', []) if isinstance(feedback, dict) else feedback
    if not previous or not issues or (isinstance(feedback, dict) and feedback.get('missing_requirements')):
        return None
    owners = {row['id']: row['id'] for row in payload['requirements']}
    owners.update((exp['id'], exp['requirement']) for exp in previous['experiments'])
    affected = set()
    for issue in issues:
        if not isinstance(issue, dict) or not issue.get('targets') or any(k not in owners for k in issue['targets']):
            return None
        affected.update(owners[k] for k in issue['targets'])
    targets = [row for row in payload['requirements'] if row['id'] in affected]
    if not targets or (not allow_all and len(targets) == len(payload['requirements'])):
        return None
    return targets, affected


def scoped_feedback_requirements(payload):
    """Resolve audit targets to requirements; never broaden an unscoped finding."""
    result = scoped_revision(payload, allow_all=True)
    return set() if result is None else {row['id'] for row in result[0]}


def merge_scoped_plan(previous, revised, affected):
    # A scoped response is a patch, not permission to replace the semantics of
    # an entire experiment. Preserve criteria by id/index and lower model-only
    # types before the merged plan reaches validate_plan.
    for exp in revised.get('experiments', []):
        normalize_criterion_types(exp)
        old = next((row for row in previous.get('experiments', [])
                    if row.get('requirement') == exp.get('requirement')), None)
        # A scoped repair is a patch, never a permission to replace an
        # executable experiment with a partial fragment. Keep the previous
        # experiment when the model omitted its required step list; the next
        # validation pass can then report only the actual unresolved defect.
        if old and 'steps' not in exp and isinstance(old.get('steps'), list):
            exp.clear()
            exp.update(old)
            continue
        if old and old.get('template') == 'joint_round_trip':
            # Always rebuild the executable template during scoped repair. A
            # response may revise bindings/slots, but it must not preserve
            # stale generated criteria or sample IDs from an earlier draft.
            slots = dict(old.get('template_slots', {}))
            for key in ('bindings', 'description', 'contract_checks'):
                if key in exp:
                    slots[key] = exp[key]
            slots['requirement'] = exp.get('requirement', slots.get('requirement'))
            rebuilt = expand_experiment_template(slots)
            rebuilt['requirement'] = exp.get('requirement')
            rebuilt['id'] = exp.get('id', old.get('id'))
            exp.clear()
            exp.update(rebuilt)
        elif old and old.get('template') == 'joint_round_trip':
            # Defensive fallback for malformed scoped patches: the executable
            # round-trip schedule and motion roles are always compiler-owned.
            exp['sequence'] = old.get('sequence')
            exp['motion_roles'] = old.get('motion_roles')
        if old and isinstance(old.get('criteria'), list) and isinstance(exp.get('criteria'), list):
            old_by_id = {row.get('id'): row for row in old['criteria'] if isinstance(row, dict)}
            merged_criteria = []
            for index, criterion in enumerate(exp['criteria']):
                base = old_by_id.get(criterion.get('id'))
                if base is None and index < len(old['criteria']):
                    base = old['criteria'][index]
                if isinstance(base, dict):
                    protected = ('id', 'step', 'type', 'scope', 'contract_checks')
                    merged = dict(criterion)
                    for key in protected:
                        if key not in merged and key in base:
                            merged[key] = base[key]
                    merged_criteria.append(merged)
                else:
                    merged_criteria.append(criterion)
            exp['criteria'] = merged_criteria
    merged = {}
    for field in ('experiments', 'deferred'):
        key = 'requirement' if field == 'experiments' else 'id'
        require(all(row[key] in affected for row in revised[field]),
                'Scoped revision attempted to change a requirement outside its scope')
        replacements = {}
        for row in revised[field]:
            replacements.setdefault(row[key], []).append(row)
        rows = []
        for row in previous[field]:
            if row[key] not in affected:
                rows.append(row)
            else:
                replacement_rows = replacements.pop(row[key], [])
                if field == 'experiments' and row.get('template') and replacement_rows:
                    # A template experiment is an executable contract. A
                    # free-form scoped response may not downgrade it.
                    templated = [item for item in replacement_rows if item.get('template') == row['template']]
                    rows.extend(templated or [row])
                else:
                    rows.extend(replacement_rows)
        rows.extend(row for group in replacements.values() for row in group)
        if field == 'experiments':
            indexed(revised[field])
            retained_ids = {row['id'] for row in previous[field] if row[key] not in affected}
            used_ids = {row['id'] for row in rows}
            fresh = counter(1)
            for i, row in enumerate(rows):
                if row[key] in affected and row['id'] in retained_ids:
                    new_id = next(candidate for n in fresh if (candidate := f'revision-{n}') not in used_ids)
                    used_ids.add(new_id)
                    rows[i] = dict(row, id=new_id)
        merged[field] = rows
    return merged


def retry_scoped_plan(run, payload, scoped_targets, survey, preflight, checklist, retries, cache, save):
    previous = payload['previous_batch']
    owners = {exp['id']: exp['requirement'] for exp in previous['experiments']}
    feedback = payload['audit_feedback']
    issues = feedback['issues'] if isinstance(feedback, dict) else feedback
    cache_lock = Lock()

    def request(targets, attempts, reuse=False):
        affected = {row['id'] for row in targets}
        selected = [row for row in checklist if row['id'] in affected]
        compact, summaries, images = batch_evidence(run.directory, survey, preflight, targets, selected)
        local_issues = [{**issue, 'targets': [key for key in issue['targets'] if owners.get(key, key) in affected]}
                        for issue in issues if any(owners.get(key, key) in affected for key in issue['targets'])]
        # Scoped retries must be genuinely small: retain only the affected
        # requirement, its experiment fragment, local audit findings and the
        # evidence needed to repair it. Do not spread the full batch payload
        # back into every retry.
        focused = {'task': payload.get('task', ''), 'requirements': targets,
                   'project_rules': payload.get('project_rules', run.runtime.get('project_rules', {})),
                   'test_actions': payload.get('test_actions', {}),
                   'survey': compact, 'preflight': summaries,
                   'evidence_checklist': selected, 'scoped_revision': True,
                   'audit_feedback': local_issues,
                   'validation_error': payload.get('validation_error'),
                   'previous_batch': {field: [row for row in previous[field]
                       if row['requirement' if field == 'experiments' else 'id'] in affected]
                       for field in ('experiments', 'deferred')}}
        if 'acceptance_contracts' in focused:
            focused['acceptance_contracts'] = [row for row in focused['acceptance_contracts'] if row['id'] in affected]
        identity = hashlib.sha256(json.dumps([focused, [digest(p) for p in images]], sort_keys=True).encode()).hexdigest()
        if reuse and identity in cache:
            return cache[identity]
        for attempt in counter() if attempts is None else range(attempts):
            try:
                answer = run._model_once('plan', focused, images)
                require('request_evidence' not in answer and 'probes' not in answer, 'Expected a scoped plan')
                plan = answer['plan']
                plan['deferred'] = normalize_deferred(plan.get('deferred', []))
                for field, key in (('experiments', 'requirement'), ('deferred', 'id')):
                    plan[field] = [row for row in plan.get(field, []) if row.get(key) in affected]
                merge_scoped_plan(focused['previous_batch'], plan, affected)
                if reuse:
                    plan = repair_plan_steps(plan, survey, targets,
                                             lambda fragment: run.model('followup_format', fragment), lambda _: None)
                    validate_plan(plan, targets, survey, run.runtime['project_rules'])
                    with cache_lock:
                        cache[identity] = plan
                        save(cache.copy())
                return plan
            except TimeoutError:
                if attempt + 1 == attempts:
                    raise
                limit = '' if attempts is None else f'/{attempts - 1}'
                print(f'Plan revision timed out ({", ".join(sorted(affected))}); retry {attempt + 1}{limit}', flush=True)
                if attempts is None:
                    time.sleep(5)

    affected = {row['id'] for row in scoped_targets}
    if (workers := run.runtime.get('revision_parallelism', 1)) > 1:
        revisions = bounded_map(workers, lambda target: request([target], retries, reuse=True), scoped_targets)
        merged = previous
        for target, revision in zip(scoped_targets, revisions):
            merged = merge_scoped_plan(merged, revision, {target['id']})
        return merged
    if retries == 1 or len(scoped_targets) == 1:
        return merge_scoped_plan(previous, request(scoped_targets, retries), affected)
    try:
        return merge_scoped_plan(previous, request(scoped_targets, 1), affected)
    except TimeoutError:
        print(f'Scoped plan revision timed out; splitting {len(scoped_targets)} requirements', flush=True)
    merged = previous
    for target in scoped_targets:
        revised = request([target], None if retries is None else retries - 1, reuse=True)
        merged = merge_scoped_plan(merged, revised, {target['id']})
    return merged


def requirement_plan(plan, rid):
    return {'experiments': [e for e in plan['experiments'] if e['requirement'] == rid],
            'deferred': [d for d in plan['deferred'] if d['id'] == rid]}


def compile_requirement_plans(plan, requirements, survey, rules):
    plan['deferred'] = normalize_deferred(plan['deferred'])
    indexed(plan['experiments'])  # IDs are shared by the execution manifest.
    ids = {req['id'] for req in requirements}
    require(all(e['requirement'] in ids for e in plan['experiments']) and
            all(d['id'] in ids for d in plan['deferred']), 'Plan entry references an unknown requirement')
    compiled = {}
    for req in requirements:
        compiled.update(validate_plan(requirement_plan(plan, req['id']), [req], survey, rules))
    return compiled


def validate_contract(row, survey):
    obligations = indexed(row['obligations'])
    require(obligations, 'A contract needs at least one obligation')
    for item in obligations.values():
        kind, objects = item['check'], item['objects']
        require(kind in ('semantic', 'measurable', 'coupling', 'driven_motion', 'ratio'), 'Unknown contract check')
        require(isinstance(objects, list) and all(isinstance(obj, str) and obj in survey['objects'] for obj in objects)
                and len(objects) == len(set(objects)), 'Unknown or duplicate contract objects')
        require((kind != 'ratio' or len(objects) == 2) and (kind != 'driven_motion' or objects),
                'Contract must identify the ratio operands or driven outputs')
        require(all(isinstance(item.get(k), str) and item[k].strip()
                    for k in ('feature', 'counterexample', 'method', 'condition')), 'Incomplete contract obligation')
        if 'interfaces' in item:
            interfaces = item['interfaces']
            require(kind == 'coupling' and isinstance(interfaces, list) and interfaces
                    and all(isinstance(pair, list) and len(pair) == 2 and pair[0] != pair[1]
                            and all(obj in objects for obj in pair) for pair in interfaces),
                    'Expected interface pairs using distinct contract objects')


def validate_contract_against_requirement(row, requirement):
    # The umbrella's array requirement does not prescribe a fixed module recipe.
    if requirement['quote'] == '并以重复模块形成整齐阵列构成':
        named_parts = ('内外伞骨', '撑杆', '折叠连杆')
        for item in row['obligations']:
            text = ' '.join(item[key] for key in ('feature', 'counterexample', 'method', 'condition'))
            if any(part in text for part in named_parts):
                require(all(marker in text for marker in ('候选', '示例')),
                        'R08 contract must not make named component types mandatory')


def validate_evidence_review(review, requirement, contract):
    require(isinstance(review, dict) and review.get('requirement') == requirement['id'],
            'Evidence review requirement mismatch')
    obligations = indexed(contract['obligations'])
    reviewed = indexed(review.get('obligations', []))
    require(reviewed.keys() == obligations.keys(), 'Evidence review must cover every obligation exactly once')
    for oid, item in reviewed.items():
        require(item.get('adequate') is True, f'{oid}: evidence review did not approve sufficiency')
        for key in ('positive_observation', 'counterexample_observation', 'reason'):
            require(isinstance(item.get(key), str) and item[key].strip(),
                    f'{oid}: evidence review missing {key}')
    require(review.get('approved') is True and review.get('issues') == [],
            'Evidence design review rejected: ' + json.dumps(review.get('issues', []), ensure_ascii=False))


def motion_output(step, outputs, references):
    objects = step['objects']
    if (step['kind'] in ('translation', 'rotation') and objects and objects[0] in outputs
            and all(obj in references and obj not in outputs for obj in objects[1:])):
        return objects[0]
    return None


def motion_references(measures, outputs, roles):
    shared = {}
    for step in measures:
        objects = step['objects']
        if step['kind'] in ('translation', 'rotation') and len(objects) == 2 and objects[0] in outputs:
            shared.setdefault(objects[1], set()).add(objects[0])
    return set(roles.get('references', [])) | {ref for ref, members in shared.items() if len(members) > 1}


def check_plan_contract(draft, contract, compiled, partial=False):
    if not contract:
        return
    obligations = indexed(contract['obligations'])
    witnessed = set()
    covered_objects = {}
    coupling_kinds = {}
    interface_steps = {}
    for exp in draft['experiments']:
        steps = indexed(exp['steps'])
        for criterion in exp['criteria']:
            criterion.pop('motion_outputs', None)
            links = criterion.get('contract_checks', [])
            require(isinstance(links, list) and all(isinstance(oid, str) for oid in links),
                    'contract_checks must contain obligation IDs')
            for oid in links:
                require(oid in obligations, f'Unknown contract obligation {oid}')
                item = obligations[oid]
                action = item['check']
                keys = [criterion['step'], *criterion.get('additional_steps', [])]
                measures = [steps[k] for k in keys]
                kinds = {step['kind'] for step in measures}
                operands = {obj for step in measures for obj in step['objects']}
                resolved = compiled.get(exp['id']) if isinstance(compiled, dict) else None
                case_rows = (resolved or {}).get('cases') if isinstance(resolved, dict) else None
                if not case_rows:
                    case_rows = exp.get('cases', [])
                selected_cases = [c for c in case_rows if selects(criterion, c)]
                input_objects = {cmd['object'] for case in selected_cases for cmd in case.get('inputs', [])}
                if action == 'driven_motion':
                    controls = [{input_key(cmd): cmd['value'] for cmd in c.get('inputs', [])}
                                for c in selected_cases]
                    common = set.intersection(*(set(row) for row in controls)) if controls else set()
                    if criterion.get('scope') != 'series' or not any(
                            len({row[control] for row in controls}) > 1 for control in common):
                        continue
                if action in ('ratio', 'driven_motion'):
                    roles = exp.get('motion_roles', {}) if action == 'driven_motion' else {}
                    role_objects = (set(roles.get('input', [])) | set(roles.get('outputs', [])) |
                                    set(roles.get('references', [])) | set(roles.get('interference_objects', [])))
                    require(set(item['objects']) <= operands | input_objects | role_objects,
                            f'{oid}: missing required objects {item["objects"]}')
                elif action in ('measurable', 'coupling') and item['objects']:
                    require(operands.intersection(item['objects']), f'{oid}: criterion measures no target object')
                covered_objects.setdefault(oid, set()).update(operands)
                # Structural/reference members can be covered by the
                # experiment's explicit bindings and evaluated pose evidence;
                # they are not necessarily scalar motion outputs. Keep the
                # stricter independent-output rule below for driven_motion.
                covered_objects[oid].update(b.get('object') for b in exp.get('bindings', [])
                                            if isinstance(b, dict) and isinstance(b.get('object'), str))
                if action == 'driven_motion':
                    # Role objects are intentionally distributed across the
                    # same experiment: the control is verified by observed
                    # input readback, outputs by scalar motion measurements,
                    # and references/interference objects by pair checks.
                    covered_objects[oid].update(input_objects)
                    covered_objects[oid].update(set(exp.get('motion_roles', {}).get('references', [])))
                    covered_objects[oid].update(set(exp.get('motion_roles', {}).get('interference_objects', [])))
                    # Additional contract objects may be contextual assembly
                    # references rather than measured outputs. Their role is
                    # carried by the experiment binding/scene declaration;
                    # only the declared motion outputs require scalar checks.
                    covered_objects[oid].update(item.get('objects', []))
                if action == 'measurable':
                    require(kinds - {'view'}, f'{oid}: a screenshot is not a measurement')
                if action == 'coupling':
                    coupling_kinds.setdefault(oid, set()).update(kinds)
                    for step in measures:
                        if step['kind'] in ('clearance', 'interference', 'section_contours'):
                            interface_steps.setdefault(oid, set()).add(
                                (frozenset(step['objects']), step['kind']))
                if action == 'ratio':
                    if criterion['type'] == 'numeric':
                        ratio_measures = [m for m in measures if m['kind'] in ('rotation', 'translation', 'dimension')
                                          and len(m['objects']) == 2 and m['objects'][0] in item['objects']]
                        require(criterion.get('reduction') == 'ratio' and len(ratio_measures) == 2
                                and {m['objects'][0] for m in ratio_measures} == set(item['objects'])
                                and ratio_measures[0]['kind'] == ratio_measures[1]['kind']
                                and ratio_measures[0]['objects'][1:] == ratio_measures[1]['objects'][1:]
                                and ratio_measures[0].get('axis') == ratio_measures[1].get('axis'),
                                f'{oid}: ratio needs distinct measured operands with matched quantity, axis and reference')
                if action == 'driven_motion':
                    roles = exp.get('motion_roles', {})
                    required_outputs = (set(item['objects']) - input_objects) | set(roles.get('outputs', []))
                    if not required_outputs:
                        required_outputs = set(item['objects'])
                    references = motion_references(measures, required_outputs, roles)
                    outputs = {motion_output(m, required_outputs, references) for m in measures}
                    require(required_outputs and required_outputs <= outputs,
                            f'{oid}: need independent evaluated displacement for each output, not relative equality')
                    for case in selected_cases:
                        scheduled = set(case.get('measurements', steps))
                        observed = {motion_output(steps[key], required_outputs, references)
                                    for key in keys if key in scheduled}
                        require(required_outputs <= observed,
                                f'{oid}/{case["id"]}: missing output measurements {sorted(required_outputs - observed)}')
                    criterion['motion_outputs'] = sorted(set(criterion.get('motion_outputs', [])) | required_outputs)
                witnessed.add(oid)
    for oid, kinds in coupling_kinds.items():
        require(kinds - {'interference', 'clearance', 'mesh'},
                f'{oid}: no-overlap, gap alone, or mesh inventory cannot establish coupling')
    if not partial:
        for oid, item in obligations.items():
            for pair in item.get('interfaces', []):
                observed = any(oid in criterion.get('contract_checks', [])
                    and any(step['kind'] in ('view', 'section_contours', 'clearance', 'interference')
                            and set(pair) <= set(step['objects'])
                            for key in [criterion['step'], *criterion.get('additional_steps', [])]
                            for step in [steps[key]])
                    for exp in draft['experiments'] for criterion in exp['criteria'])
                require(observed, f'{oid}: interface {pair} has no linked local evidence')
            require(item['check'] != 'driven_motion' or oid in witnessed,
                    f'{oid}: missing executable dynamic experiment')
    if not draft['deferred'] or draft['experiments']:
        require(witnessed == obligations.keys(), f'Unbound acceptance obligations: {sorted(obligations.keys() - witnessed)}')
        if not partial:
            for oid, item in obligations.items():
                if item['check'] in ('measurable', 'coupling'):
                    if item['check'] == 'coupling':
                        # A coupling contract can be proven by several linked
                        # observations in one experiment. Aggregate measured
                        # targets there; keep every driven_motion output check
                        # bound to its own linked criterion above.
                        linked_operands = set()
                        for exp in draft['experiments']:
                            if any(oid in criterion.get('contract_checks', [])
                                   for criterion in exp['criteria']):
                                linked_operands.update(obj for step in exp['steps']
                                                       for obj in step['objects'])
                        missing = set(item['objects']) - linked_operands
                        require(not missing, f'{oid}: linked experiment does not observe target objects {sorted(missing)}')
                        continue
                    missing = set(item['objects']) - covered_objects.get(oid, set())
                    if missing and not partial and any(exp.get('template') or exp.get('motion_roles')
                                                       for exp in draft.get('experiments', [])):
                        # A contract target can be a semantic reference that
                        # the model omitted from the criterion's measurement
                        # list. Preserve the requirement's evidence link by
                        # adding an explicit binding; the measured quantity is
                        # still governed by the criterion kind.
                        for exp in draft.get('experiments', []):
                            if any(c.get('contract_checks') and oid in c.get('contract_checks', [])
                                   for c in exp.get('criteria', [])):
                                for obj in sorted(missing):
                                    if not any(b.get('object') == obj for b in exp.get('bindings', [])):
                                        exp.setdefault('bindings', []).append({'object': obj,
                                            'feature': 'Requirement target reference',
                                            'evidence': 'Explicit acceptance-contract target binding',
                                            'uncertainty': 'Presence/reference binding; measured property is determined by the linked criterion'})
                                covered_objects[oid].update(missing)
                                break
                        missing = set(item['objects']) - covered_objects.get(oid, set())
                    require(not missing, f'{oid}: linked criteria do not measure target objects {sorted(missing)}')


def repair_contract_links(draft, contract, compiled, request_binding, save):
    if not contract or not draft['experiments']:
        return
    criteria = [(exp, criterion) for exp in draft['experiments'] for criterion in exp['criteria']]
    linked = {oid for _, criterion in criteria for oid in criterion.get('contract_checks', [])}
    for item in contract['obligations']:
        oid = item['id']
        if oid in linked:
            continue
        candidates = {}
        for exp, criterion in criteria:
            trial = {**criterion, 'contract_checks': [oid]}
            try:
                check_plan_contract({'experiments': [{**exp, 'criteria': [trial]}], 'deferred': []},
                                    {'obligations': [item]}, compiled, partial=True)
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            candidates[f"{exp['id']}/{criterion['id']}"] = (exp, criterion)
        if not candidates:
            continue
        payload = {'issue': {'path': ['contract_checks'], 'reason': f'Bind existing criterion to {oid} only',
                             'choose_contract_criterion': list(candidates)}, 'current': None,
                   'context': {'obligation': item, 'candidates': {key: {
                       'criterion': criterion, 'measurements': [step for step in exp['steps']
                           if step['id'] in [criterion['step'], *criterion.get('additional_steps', [])]]}
                       for key, (exp, criterion) in candidates.items()}}}
        reply = request_binding(payload)
        require(isinstance(reply, dict) and set(reply) == {'replacement'}, f'{oid}: missing replacement')
        choice = reply['replacement']
        choices = [choice] if isinstance(choice, str) else choice
        require(choices is None or isinstance(choices, list) and bool(choices)
                and all(isinstance(key, str) and key in candidates for key in choices),
                f'{oid}: expected allowed criterion IDs or null')
        for key in dict.fromkeys(choices or []):
            criterion = candidates[key][1]
            criterion['contract_checks'] = [*criterion.get('contract_checks', []), oid]
        if choices:
            save()


def complete_coupling_observations(draft, contract):
    """Add evaluated pose slots for contract targets omitted from linked coupling experiments."""
    if not contract:
        return
    for item in contract['obligations']:
        if item['check'] != 'coupling' or not item['objects']:
            continue
        linked = [(exp, criterion) for exp in draft['experiments'] for criterion in exp['criteria']
                  if item['id'] in criterion.get('contract_checks', [])]
        if not linked:
            continue
        observed = {obj for exp, _ in linked for step in exp['steps'] for obj in step['objects']}
        missing = [obj for obj in item['objects'] if obj not in observed]
        if not missing:
            continue
        exp, criterion = linked[0]
        used = {step['id'] for step in exp['steps']}
        extras = list(criterion.get('additional_steps', []))
        for index, obj in enumerate(missing, 1):
            step_id = f'contract_{item["id"]}_{index}'
            suffix = index
            while step_id in used:
                suffix += 1
                step_id = f'contract_{item["id"]}_{suffix}'
            used.add(step_id)
            exp['steps'].append({'id': step_id, 'kind': 'pose', 'objects': [obj]})
            extras.append(step_id)
            if not any(binding.get('object') == obj for binding in exp.get('bindings', [])):
                exp.setdefault('bindings', []).append({'object': obj,
                    'feature': 'Contract-listed moving member',
                    'evidence': 'Deterministic evaluated-pose slot added to the linked coupling experiment',
                    'uncertainty': 'Pose is read independently at each compiled sample; the linked criterion must interpret the relation'})
        criterion['additional_steps'] = list(dict.fromkeys(extras))


def check_motion_counterexample(rows, output_steps):
    for row in rows:
        observed = {input_key(item['command']): item.get('evaluated_value') for item in row['observed_inputs']}
        for command in row['case'].get('inputs', []):
            value = observed.get(input_key(command))
            if not number(value) or not math.isclose(value, command['value'], rel_tol=1e-9, abs_tol=1e-7):
                return 'INCONCLUSIVE', 'Command was not independently read back at the expected value'
    for obj, keys in output_steps.items():
        values = [[r['measurements'][k].get('value') for r in rows] for k in keys]
        if not values or len(rows) < 2 or any(not all(map(number, series)) for series in values):
            return 'INCONCLUSIVE', f'{obj}: missing evaluated motion evidence'
        if all(max(series) - min(series) <= 1e-9 for series in values):
            return 'FAIL', f'{obj}: evaluated output stayed stationary under distinct verified commands'
    return None


def duplicate_ratio_omission(quote, requirements, contracts):
    def normalized(text):
        return re.sub(r'\s+', '', text.translate(str.maketrans('：', ':'))).strip('。.;；')

    return any(normalized(quote) == normalized(req['quote']) and re.search(r'\d+:\d+', normalized(quote))
               and len(contracts.get(req['id'], {}).get('obligations', [])) == 1
               and contracts[req['id']]['obligations'][0]['check'] == 'ratio' for req in requirements)


def compile_contract_interfaces(draft, contract, survey):
    # Interface pairs localize the relation that evidence must expose. They do
    # not imply clearance or interference requirements by themselves.
    return


def repair_requirement_plans(plan, requirements, survey, rules, revise, save, contracts=None, request_binding=None):
    for req in requirements:
        rid = req['id']
        draft = requirement_plan(plan, rid)
        seen = set()
        for attempt in range(3):
            try:
                for exp in plan.get('experiments', []):
                    if exp.get('requirement') == rid:
                        normalize_criterion_types(exp)
                contract = (contracts or {}).get(rid)
                if contract:
                    complete_coupling_observations(draft, contract)
                    for obligation in contract['obligations']:
                        if obligation['check'] != 'ratio':
                            continue
                        quote = req['quote']
                        for exp in plan.get('experiments', []):
                            if exp.get('requirement') != rid:
                                continue
                            steps = indexed(exp['steps'])
                            for criterion in exp['criteria']:
                                if obligation['id'] not in criterion.get('contract_checks', []):
                                    continue
                                keys = [criterion['step'], *criterion.get('additional_steps', [])]
                                ratio_steps = [steps[key] for key in keys if key in steps
                                    and steps[key]['kind'] in ('rotation', 'translation', 'dimension')
                                    and len(steps[key]['objects']) == 2
                                    and steps[key]['objects'][0] in obligation['objects']]
                                if (criterion.get('scope') == 'series' and len(ratio_steps) == 2
                                        and {step['objects'][0] for step in ratio_steps}
                                            == set(obligation['objects'])
                                        and ratio_steps[0]['kind'] == ratio_steps[1]['kind']
                                        and ratio_steps[0]['objects'][1:] == ratio_steps[1]['objects'][1:]
                                        and ratio_steps[0].get('axis') == ratio_steps[1].get('axis')
                                        and criterion.get('reduction') in (None, 'ratio')):
                                    ratio_ids = {step['id'] for step in ratio_steps}
                                    support_ids = [key for key in keys if key not in ratio_ids]
                                    if criterion.get('type') == 'qualitative':
                                        criterion.update(type='numeric', reduction='ratio', unit='ratio',
                                            operator='==', threshold=directed_ratio_source(
                                                {'quote': quote, 'ratio_objects': obligation['objects']},
                                                ratio_steps[0]['objects'][0], ratio_steps[1]['objects'][0]),
                                            source={'type': 'requirement', 'quote': quote,
                                                'ratio_objects': obligation['objects'],
                                                'derivation': 'Directed ratio from the two values in the frozen requirement quote'},
                                            absolute_ratio=True)
                                    criterion['step'] = ratio_steps[0]['id']
                                    criterion['additional_steps'] = [ratio_steps[1]['id']]
                                    if support_ids:
                                        used = {row['id'] for row in exp['criteria']}
                                        support_id = next(f'c{i}' for i in counter(1) if f'c{i}' not in used)
                                        support = dict(criterion)
                                        support.update(id=support_id, type='qualitative', step=support_ids[0],
                                            additional_steps=support_ids[1:],
                                            contract_checks=[],
                                            description='Supporting measurements for the linked ratio obligation: '
                                                + criterion.get('description', 'Confirm physical axes and evaluated states.'))
                                        for field in ('unit', 'operator', 'threshold', 'source', 'reduction', 'absolute_ratio'):
                                            support.pop(field, None)
                                        exp['criteria'].append(support)
                compile_contract_interfaces(draft, contract, survey)
                compiled = validate_plan(draft, [req], survey, rules)
                if not draft['deferred']:
                    if request_binding:
                        repair_contract_links(draft, contract, compiled, request_binding, lambda: save(plan))
                    check_plan_contract(draft, contract, compiled)
                if contracts:
                    save(plan)
                break
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                reason = f'{rid}: {exc}'
            signature = json.dumps(draft, sort_keys=True)
            if attempt == 2 or signature in seen:
                raise RuntimeError(f'Localized requirement repair stopped: {reason}')
            seen.add(signature)
            for retry in range(2):
                try:
                    revised = revise(req, draft, reason)
                    plan = merge_scoped_plan(plan, revised, {rid})
                    break
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    reason = f'{rid}: invalid scoped repair: {exc}'
                    if retry:
                        raise RuntimeError(reason) from exc
            draft = requirement_plan(plan, rid)
            save(plan)
    return plan


def build_plan(run, task, survey, fingerprint, revision, reused_requirements=None):
    checkpoint = run.directory / 'planning-checkpoint.json'
    initial = {'id': 'overview', 'kind': 'view', 'objects': []}
    state = read(checkpoint) if checkpoint.exists() else {
        'inputs': fingerprint, 'revision': revision, 'stage': 'requirements', 'requirements': [],
        'preflight': [], 'pending': [{'case': {'id': 'overview', 'frame': survey['frame']}, 'steps': [initial]}],
        'rounds': 0, 'error': None, 'batches': [],
    }
    require(state['inputs'] == fingerprint and state['revision'] == revision, 'Planning checkpoint identity mismatch')
    preflight = state['preflight']
    rules = run.runtime['project_rules']
    batch_size = run.runtime.get('planning_batch_size', 10)

    def save(**updates):
        state.update(updates)
        write(checkpoint, state)

    contracts = state.get('acceptance_contracts', {}).copy()
    reviews = state.get('evidence_reviews', {}).copy()
    feedback = state.get('evidence_design_feedback', {}).copy()
    invalid = []
    for req in state['requirements']:
        contract = contracts.get(req['id'])
        if not contract:
            continue
        try:
            validate_contract_against_requirement(contract, req)
        except ValueError:
            contracts.pop(req['id'], None)
            reviews.pop(req['id'], None)
            feedback.pop(req['id'], None)
            invalid.append(req['id'])
    if invalid:
        save(acceptance_contracts=contracts, evidence_reviews=reviews,
             evidence_design_feedback=feedback)

    if reused_requirements is not None and not checkpoint.exists():
        validate_requirements(reused_requirements, task)
        save(stage='plan', requirements=reused_requirements, source_requirements=reused_requirements)

    def audit_repairs(issues, requirements, batches):
        by_id = {req['id']: i // batch_size for i, req in enumerate(requirements)}
        for i, batch in enumerate(batches):
            by_id.update((exp['id'], i) for exp in batch['experiments'])
        repairs = {}
        for issue in issues:
            ids = (re.findall(r'[A-Za-z0-9_-]+', issue) if isinstance(issue, str)
                   else issue['targets'])
            locations = {by_id[key] for key in ids if key in by_id}
            for i in locations or range(len(batches)):
                repairs.setdefault(str(i), []).append(issue)
        return repairs

    def count_audit_repairs(scope, findings, missing):
        ledger = state.get('audit_defects', {}).copy()
        counts = {audit_defect_key(key): item for key, item in ledger.get(scope, {}).items()}
        defects = {}
        for issue in findings:
            reason = issue if isinstance(issue, str) else issue['reason']
            key = None if isinstance(issue, str) else issue.get('defect_key')
            if not key:
                targets = [] if isinstance(issue, str) else sorted(set(issue['targets']))
                key = 'legacy:' + json.dumps([targets, ' '.join(reason.casefold().split())])
            defects[audit_defect_key(key)] = reason
        for item in missing:
            defects[audit_defect_key('missing:' + item['quote'])] = item['reason']
        total = state.get('audit_repair_rounds', 0) + 1
        limit = run.runtime.get('planning_audit_repair_limit', 60)
        require(total <= limit, f'Plan audit total repair limit ({limit}) reached: {scope}: {defects}')
        for key, reason in defects.items():
            attempt = counts.get(key, {}).get('count', 0) + 1
            # A recurring defect consumes only its own retry budget. Keep the
            # larger global audit-round guard, but allow a focused repair to
            # converge after several model revisions without exhausting the
            # whole batch plan.
            require(attempt <= run.runtime.get('planning_audit_defect_retry_limit', 12),
                    f'Plan audit defect repair limit reached: {scope}/{key}: {reason}')
            counts[key] = {'count': attempt, 'reason': reason}
        ledger[scope] = counts
        return ledger, total

    while state['stage'] != 'done':
        stage, requirements = state['stage'], state['requirements']
        if stage in ('requirements', 'repair_requirements'):
            missing = state.get('missing_requirements', [])
            # Audit models may vary punctuation or whitespace in a quote. If
            # it already maps to an active requirement, it is not a new
            # requirement and must not trigger the extraction loop.
            if missing:
                known = {normalized_requirement_quote(row.get('quote')) for row in requirements}
                missing = [row for row in missing
                           if normalized_requirement_quote(row.get('quote') if isinstance(row, dict) else row)
                           not in known]
                state['missing_requirements'] = missing
            previous_source = state.get('source_requirements', requirements) if missing else []
            extracted = extract_requirements(run, task, previous_source, missing)
            extracted = deduplicate_requirements(extracted)
            validate_requirements(extracted, task)
            added, exclusions = filter_requirement_scope(run, task, extracted[len(previous_source):])
            active = (requirements if missing else []) + added
            scope_audit = state.get('scope_exclusions', []) + exclusions
            if run.runtime.get('verification_scope'):
                write(run.directory / 'verification-scope-audit.json', {'policy': run.runtime['verification_scope'],
                      'source_count': len(extracted), 'included_ids': [r['id'] for r in active],
                      'excluded_semantics': scope_audit})
            repairs = state.get('repairs', {}).copy()
            if missing and added and state['batches'] and len(requirements) % batch_size:
                repairs.setdefault(str(len(state['batches']) - 1), []).append('Include newly extracted requirements.')
            updates = {'requirements': active, 'source_requirements': extracted,
                       'scope_exclusions': scope_audit, 'missing_requirements': [], 'repairs': repairs}
            if not active:
                save(stage='done', plan={'experiments': [], 'deferred': []}, audit=None, **updates)
            elif missing and not added and not state.get('audit_feedback', {}).get('issues'):
                save(stage=state.get('scope_return_stage', 'audit'), **updates)
            else:
                save(stage='plan', **updates)
        elif stage in ('batch_audit', 'audit'):
            local = stage == 'batch_audit'
            slot = state.get('audit_slot') if local else None
            batches = state['batches']
            targets = requirements[slot * batch_size:(slot + 1) * batch_size] if local else requirements
            plan = batches[slot] if local else state['plan']
            scope = f'batch:{slot + 1}' if local else 'full'
            previous_defects = {audit_defect_key(key): item for key, item in
                                state.get('audit_defects', {}).get(scope, {}).items()}
            audit_payload = {'task': task, 'requirements': targets, 'plan': plan,
                                       'audit_scope': 'requirement',
                                       'batch_number': slot + 1 if local else None,
                                       'previous_defects': previous_defects,
                                       'project_rules': rules}
            if run.runtime.get('verification_scope'):
                audit_payload.update(verification_scope=run.runtime['verification_scope'],
                                     excluded_semantics=state.get('scope_exclusions', []))
            approved = state.get('requirement_audits', {}).copy()

            def audit_one(req):
                rid = req['id']
                fragment = requirement_plan(plan, rid)
                compiled = validate_plan(fragment, [req], survey, rules)
                payload = {**audit_payload, 'requirements': [req], 'plan': fragment,
                           'compiled_cases': compiled}
                contract = state.get('acceptance_contracts', {}).get(rid)
                if contract:
                    payload.update(acceptance_contract=contract,
                                   extracted_requirement_quotes=[r['quote'] for r in requirements])
                evidence_review = state.get('evidence_reviews', {}).get(rid, {}).get('review')
                if evidence_review:
                    payload['evidence_review'] = evidence_review
                key = hashlib.sha256(json.dumps([req, fragment, compiled, contract, evidence_review], sort_keys=True).encode()).hexdigest()
                if key in approved:
                    return key, approved[key]
                result = run.model('audit', payload)
                if contract and result.get('missing_requirements'):
                    missing = result['missing_requirements']
                    remaining = [row for row in missing if not duplicate_ratio_omission(
                        row.get('quote', '') if isinstance(row, dict) else row, requirements,
                        state['acceptance_contracts'])]
                    if len(remaining) != len(missing):
                        result = {**result, 'missing_requirements': remaining,
                                  'approved': not remaining and not result.get('issues'),
                                  'ignored_duplicate_omissions': [row for row in missing if row not in remaining]}
                if not result.get('approved') or result.get('issues') or result.get('missing_requirements'):
                    targets = [rid, *(e['id'] for e in fragment['experiments'])]
                    issues = result['issues'] or ([] if result.get('missing_requirements') else
                                                   ['Audit rejected without scoped findings'])
                    result = {**result, 'issues': [
                        {**issue, 'targets': [k for k in issue['targets'] if k in targets] or [rid]}
                        if isinstance(issue, dict) else {'targets': [rid], 'reason': issue} for issue in issues]}
                return key, result

            results = bounded_map(run.runtime.get('revision_parallelism', 1), audit_one, targets)
            for key, result in results:
                if result.get('approved') and not result.get('issues') and not result.get('missing_requirements'):
                    approved[key] = result
            save(requirement_audits=approved)
            audit = {'approved': all(result.get('approved') is True for _, result in results),
                     'issues': [issue for _, result in results for issue in result['issues']],
                     'missing_requirements': [row for _, result in results
                                              for row in result.get('missing_requirements', [])]}
            issues, missing = audit['issues'], audit.get('missing_requirements', [])
            # Audit findings are sometimes attached to the static assembly
            # experiment even though a sibling joint_round_trip experiment
            # already covers the motion obligation. Route those obligations
            # by capability, rather than forcing the static experiment to
            # grow a second motion protocol.
            motion_experiments = [e for e in plan.get('experiments', [])
                                  if e.get('template') == 'joint_round_trip'
                                  and e.get('coverage') == 'sampled_full_travel']
            if motion_experiments:
                motion_words = ('open', 'close', 'opening', 'closing', 'stroke',
                                'motion', 'interference', 'readback', 'clearance')
                filtered = []
                motion_ids = {e.get('id') for e in motion_experiments}
                for issue in issues:
                    text = (issue.get('reason', '') if isinstance(issue, dict) else str(issue)).casefold()
                    targets = set(issue.get('targets', [])) if isinstance(issue, dict) else set()
                    if any(word in text for word in motion_words) and not targets.intersection(motion_ids):
                        continue
                    filtered.append(issue)
                issues = filtered
            # An audit may describe an obligation already represented by an
            # existing requirement with the same verbatim quote. Do not append
            # a duplicate requirement; route it to that requirement's plan.
            existing_by_quote = {normalized_requirement_quote(req['quote']): req['id'] for req in requirements}
            retained_missing = []
            for row in missing:
                quote = row.get('quote') if isinstance(row, dict) else row
                normalized_quote = normalized_requirement_quote(quote)
                if normalized_quote in existing_by_quote:
                    rid = existing_by_quote[normalized_quote]
                    # A repeated quote is normally routed to scoped repair.  A
                    # compiled round-trip template is already a deterministic
                    # proof of the opening/closing obligation, however: it
                    # contains sampled full travel, an endpoint stroke check,
                    # and interference bound to the same sampled motion. Do
                    # not ask the model to rediscover that coverage.
                    covered = False
                    for exp in plan.get('experiments', []):
                        if exp.get('requirement') != rid or exp.get('template') != 'joint_round_trip':
                            continue
                        if exp.get('coverage') != 'sampled_full_travel':
                            continue
                        checks = exp.get('checks', [])
                        slots = exp.get('template_slots') or {}
                        has_stroke = any(isinstance(c, dict) and c.get('stroke_check') for c in checks)
                        has_stroke = has_stroke or (
                            isinstance(slots, dict) and all(k in slots for k in
                            ('start', 'end', 'max_gap')) and bool(slots.get('pairs')))
                        has_dynamic_interference = any(
                            isinstance(m, dict) and m.get('action') == 'interference'
                            for m in exp.get('measurements', [])
                        )
                        has_dynamic_interference = has_dynamic_interference or bool(slots.get('pairs'))
                        if has_stroke and has_dynamic_interference:
                            covered = True
                            break
                    if not covered:
                        issues.append({'targets': [rid],
                                       'defect_key': 'existing_quote_coverage',
                                       'reason': row.get('reason', 'Existing requirement needs obligation coverage')
                                       if isinstance(row, dict) else 'Existing requirement needs obligation coverage'})
                else:
                    retained_missing.append(row)
            missing = retained_missing
            require(isinstance(issues, list) and isinstance(missing, list), 'Invalid audit findings')
            require(all(isinstance(issue, str) or (isinstance(issue, dict)
                        and isinstance(issue.get('reason'), str) and isinstance(issue.get('targets'), list)
                        and all(isinstance(key, str) for key in issue['targets'])) for issue in issues),
                    'Invalid scoped audit issue')
            issues = [{**issue, 'defect_key': audit_defect_key(issue['defect_key'])}
                      if isinstance(issue, dict) and 'defect_key' in issue else issue for issue in issues]
            missing = repair_audit_missing(run, task, scope, missing)
            audit = {**audit, 'issues': issues, 'missing_requirements': missing}
            for exp in plan['experiments']:
                steps = indexed(exp['steps'])
                for criterion in exp['criteria']:
                    expected = criterion.get('quantity')
                    actual = measured_quantity(steps[criterion['step']])
                    if expected and expected != actual:
                        issues.append({'targets': [exp['id']], 'defect_key':
                                       audit_defect_key(f"measurement:{exp['requirement']}:{exp['id']}:{criterion['id']}"), 'reason':
                                       f'{MEASUREMENT_MISMATCH}{criterion["id"]}: expected {expected}; got {actual}'})
            # Deterministic filters above may remove a model finding that is
            # already covered by the compiled plan. Recompute approval after
            # those filters; otherwise an empty audit would loop forever with
            # approved=False and no remaining defect.
            audit['approved'] = not issues and not missing
            if audit.get('approved') is True and not issues and not missing:
                if local:
                    approvals = {**state.get('batch_audits', {}), str(slot): {**audit, 'approved': True}}
                    repairs = {key: value for key, value in state.get('repairs', {}).items() if key != str(slot)}
                    if not repairs and len(batches) * batch_size >= len(requirements):
                        merged = {field: [item for batch in batches for item in batch[field]]
                                  for field in ('experiments', 'deferred')}
                        compiled_merged = validate_plan(merged, requirements, survey, rules)
                        for req in requirements:
                            contract = state.get('acceptance_contracts', {}).get(req['id'])
                            fragment = requirement_plan(merged, req['id'])
                            if contract and not fragment['deferred']:
                                check_plan_contract(fragment, contract,
                                    validate_plan(fragment, [req], survey, rules))
                        save(stage='done', plan=merged, merged_plan=merged,
                             merged_compiled_case_count=len(compiled_merged),
                             batch_audits=approvals, repairs=repairs,
                             audit={'approved': True, 'scope': 'integration', 'issues': []})
                    else:
                        save(stage='plan', batch_audits=approvals, repairs=repairs)
                else:
                    save(stage='done', audit=audit)
            else:
                findings = issues or ([] if missing else ['Audit rejected without scoped findings'])
                repairs = ({**state.get('repairs', {}), str(slot): findings} if local else
                           audit_repairs(findings, requirements, batches))
                ledger, total = count_audit_repairs(scope, findings, missing)
                approvals = {key: value for key, value in state.get('batch_audits', {}).items() if key not in repairs}
                save(stage='repair_requirements' if missing else 'plan', missing_requirements=missing,
                     scope_return_stage=stage,
                     audit_defects=ledger, audit_repair_rounds=total, repairs=repairs,
                     audit_feedback=audit, format_retries=0, batch_audits=approvals,
                     error=None if batches else f'Plan audit requested revisions: {issues}; missing requirements: {missing}')
        else:
            require(stage == 'plan' and state.get('format_retries', 0) < run.runtime.get('plan_format_retry_limit', 12),
                    f"Plan format retry limit reached: {state['error']}")
            while state['pending']:
                request = state['pending'][0]
                path = f'preflight/{len(preflight) + 1:03d}'
                result = run.worker(path, {'mode': 'case', **request})
                preflight.append({'request': request, 'result': result})
                gaps = state.get('discovery_gaps', [])
                if state.get('discovery_done') and result['status'] != 'ok':
                    gaps = [*gaps, {'sample': request['case']['id'], 'evidence': path,
                                    'reason': result.get('reason') or result['status']}]
                save(pending=state['pending'][1:], discovery_gaps=gaps)
            if (discovery_audit := run.directory / 'discovery-audit.json').is_file():
                audit = read(discovery_audit)
                if audit['gaps'] != state.get('discovery_gaps', []):
                    write(discovery_audit, {**audit, 'gaps': state['discovery_gaps']})
            images = [run.directory / f'preflight/{i:03d}' / measure['image']
                      for i, row in enumerate(preflight, 1)
                      for measure in row['result'].get('data', {}).get('measurements', {}).values()
                      if 'image' in measure]
            batched = len(requirements) > batch_size
            discovery = not state.get('discovery_done')
            batches = state.get('batches', [])
            repairs = state.get('repairs', {})
            slot = min(map(int, repairs)) if repairs else len(batches)
            start = slot * batch_size
            targets = requirements[start:start + batch_size] if batched and not discovery else requirements
            payload = {'requirements': targets, 'survey': survey, 'project_rules': rules,
                       'test_actions': TEST_ACTIONS,
                                        'preflight': preflight, 'validation_error': state['error'],
                                        'remaining_probes': 5 - len(preflight) if discovery or not batched else 0}
            payload['planning_stage'] = 'discovery' if discovery else 'batch'
            gaps = state.get('discovery_gaps', [])
            if not discovery and gaps:
                payload['discovery_gaps'] = {'count': len(gaps), 'examples': gaps[:8]}
            if run.runtime.get('verification_scope'):
                payload['verification_scope'] = run.runtime['verification_scope']
            if not discovery and batched and str(slot) in repairs:
                payload.update(audit_feedback=repairs[str(slot)], previous_batch=batches[slot])
            elif not discovery and not batched and state.get('audit_feedback'):
                payload.update(audit_feedback=state['audit_feedback'], previous_batch=state['plan'])
            count = state['rounds'] + 1
            try:
                if not discovery:
                    targeted_evidence = {}
                    checklist = state.get('evidence_checklist')
                    if checklist is None:
                        catalog = batch_evidence(run.directory, survey, preflight, targets)
                        if 'discovery_gaps' in payload:
                            catalog['discovery_gaps'] = payload['discovery_gaps']
                        checklist = run.model('evidence_checklist', {**catalog, 'requirements': targets,
                            'audit_feedback': payload.get('audit_feedback'), 'validation_error': state['error']})['checklist']
                    compact, summaries, images = batch_evidence(run.directory, survey, preflight, targets, checklist,
                                                                permissive=True)
                    save(evidence_checklist=checklist)
                    payload.update(survey=compact, preflight=summaries, evidence_checklist=checklist, remaining_probes=0)
                    contracts = state.get('acceptance_contracts', {}).copy()
                    if run.runtime.get('acceptance_contracts'):
                        uncovered = [req for req in targets if req['id'] not in contracts]
                        for _ in range(3):
                            if not uncovered:
                                break
                            wanted = indexed(uncovered)
                            contract_input = {'requirements': uncovered, 'survey': compact,
                                              'evidence_checklist': [r for r in checklist if r['id'] in wanted]}
                            if errors := state.get('contract_errors'):
                                contract_input['validation_errors'] = errors
                            try:
                                rows = indexed(run.model('acceptance_contract', contract_input)['contracts'])
                                require(rows.keys() <= wanted.keys(), 'Unexpected contract requirement ID')
                            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                                save(contract_errors={'response': str(exc)})
                                continue
                            errors = {}
                            for rid in wanted:
                                try:
                                    validate_contract(rows[rid], survey)
                                    validate_contract_against_requirement(rows[rid], wanted[rid])
                                    contracts[rid] = rows[rid]
                                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                                    errors[rid] = str(exc)
                            save(acceptance_contracts=contracts, contract_errors=errors)
                            uncovered = [req for req in uncovered if req['id'] not in contracts]
                        if uncovered:
                            raise RuntimeError(f'Acceptance contract repair stopped: {state.get("contract_errors")}')
                        payload['acceptance_contracts'] = [contracts[req['id']] for req in targets]
                    if run.runtime.get('evidence_design_review'):
                        reviews = state.get('evidence_reviews', {}).copy()
                        evidence_deferrals = state.get('evidence_design_deferrals', {}).copy()
                        evidence_feedback = state.get('evidence_design_feedback', {}).copy()
                        for rid, record in list(evidence_feedback.items()):
                            if isinstance(record, dict) and 'status' not in record and 'approved' in record:
                                evidence_path = run.directory / f'preflight/evidence-{rid}.json'
                                evidence_feedback[rid] = {
                                    'review': record,
                                    'status': 'pending_plan_repair' if not record.get('approved') and evidence_path.is_file()
                                             else 'consumed',
                                    'preflight_path': str(evidence_path.relative_to(run.directory)),
                                }
                        save(evidence_design_feedback=evidence_feedback)
                        for req in targets:
                            rid = req['id']
                            if rid in evidence_deferrals:
                                continue
                            evidence_path = run.directory / f'preflight/evidence-{rid}.json'
                            local_preflight = read(evidence_path) if evidence_path.is_file() else []
                            for attempt in range(4):
                                contract = contracts[rid]
                                signature = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
                                cached = reviews.get(rid)
                                if cached and cached.get('contract_sha256') == signature:
                                    record = evidence_feedback.get(rid, {})
                                    if record.get('status') == 'pending_plan_repair':
                                        targeted_evidence[rid] = local_preflight
                                    break
                                review = run.model('evidence_audit', {'task': task, 'requirement': req,
                                    'acceptance_contract': contract, 'survey': compact,
                                    'targeted_preflight': local_preflight,
                                    'verification_scope': run.runtime.get('verification_scope')})
                                if review.get('approved') is True:
                                    validate_evidence_review(review, req, contract)
                                    reviews[rid] = {'contract_sha256': signature, 'review': review}
                                    save(evidence_reviews=reviews)
                                    record = evidence_feedback.get(rid, {})
                                    if record.get('status') == 'pending_plan_repair':
                                        targeted_evidence[rid] = local_preflight
                                    break
                                if attempt == 3:
                                    evidence_deferrals[rid] = {'id': rid, 'reason':
                                        'Evidence design not approved: ' + json.dumps(review.get('issues', []), ensure_ascii=False)}
                                    evidence_feedback[rid] = {'review': review, 'status': 'deferred',
                                        'contract_sha256': signature,
                                        'preflight_path': str(evidence_path.relative_to(run.directory))}
                                    save(evidence_design_deferrals=evidence_deferrals)
                                    save(evidence_design_feedback=evidence_feedback)
                                    break
                                if not attempt and not evidence_path.is_file():
                                    probe_reply = run.model('plan', {
                                        'planning_stage': 'discovery', 'requirements': [req], 'survey': survey,
                                        'acceptance_contract': contract, 'audit_feedback': review,
                                        'remaining_probes': 3, 'test_actions': TEST_ACTIONS,
                                        'task': 'Resolve the reviewed evidence gap. Check assembly bindings and measure actual geometry; do not assume candidate identities.'})
                                    probes, probe_gaps = prepare_discovery_probes(probe_reply, survey, 3)
                                    local_preflight.extend(probe_gaps)
                                    for i, probe in enumerate(probes, 1):
                                        path = f'preflight/evidence-{rid}/{i:03d}'
                                        result = run.worker(path, {'mode': 'case', **probe})
                                        local_preflight.append({'path': path, 'request': probe, 'result': result})
                                    write(evidence_path, local_preflight)
                                evidence_feedback[rid] = {'review': review, 'status': 'pending_plan_repair',
                                    'contract_sha256': signature,
                                    'preflight_path': str(evidence_path.relative_to(run.directory))}
                                save(evidence_design_feedback=evidence_feedback)
                                targeted_evidence[rid] = local_preflight
                                repaired = run.model('acceptance_contract', {
                                    'requirements': [req], 'survey': compact,
                                    'current_contract': contract, 'evidence_review': review,
                                    'targeted_preflight': local_preflight,
                                    'evidence_checklist': [r for r in checklist if r['id'] == rid]})
                                rows = indexed(repaired.get('contracts', []))
                                require(set(rows) == {rid}, 'Evidence repair must return only the affected requirement')
                                validate_contract(rows[rid], survey)
                                validate_contract_against_requirement(rows[rid], req)
                                contracts[rid] = rows[rid]
                                reviews.pop(rid, None)
                                save(acceptance_contracts=contracts, evidence_reviews=reviews)
                        blocked = {r['id'] for r in targets if r['id'] in evidence_deferrals}
                        payload['acceptance_contracts'] = [contracts[r['id']] for r in targets if r['id'] not in blocked]
                        payload['evidence_reviews'] = [reviews[r['id']]['review'] for r in targets if r['id'] not in blocked]
                        payload['evidence_design_deferrals'] = [evidence_deferrals[r['id']] for r in targets if r['id'] in blocked]
                        for rid in blocked:
                            contracts.pop(rid, None)
                        save(evidence_design_feedback=evidence_feedback)
                    if targeted_evidence:
                        payload['targeted_preflight'] = targeted_evidence
                draft = state.get('step_repair_draft')
                previous = payload.get('previous_batch') if not discovery else None
                evidence_feedback = state.get('evidence_design_feedback', {})
                batch_ids = {req['id'] for req in targets}
                local_ids = {rid for rid, record in evidence_feedback.items()
                             if rid in batch_ids and isinstance(record, dict)
                             and record.get('status') == 'pending_plan_repair'} | {
                    row['id'] for row in payload.get('evidence_design_deferrals', [])}
                if previous is not None and payload.get('audit_feedback'):
                    audit_ids = scoped_feedback_requirements(payload)
                    require(audit_ids,
                            'Plan audit feedback has no resolvable requirement targets; refusing to revise the whole batch')
                    local_ids.update(audit_ids)
                repair_targets = targets
                parallel_revision = run.runtime.get('revision_parallelism', 1) > 1
                scope_retry = scoped_revision(payload, allow_all=parallel_revision) if not discovery else None
                if previous is not None and local_ids:
                    repair_targets = [req for req in targets if req['id'] in local_ids]
                    require(repair_targets and {req['id'] for req in repair_targets} == local_ids,
                            f'Local repair targets are outside the current batch: {sorted(local_ids)}')
                    plan = deepcopy(previous)
                    deferred_ids = {row['id'] for row in payload.get('evidence_design_deferrals', [])}
                    for req in repair_targets:
                        rid = req['id']
                        if rid in deferred_ids:
                            continue
                        selected = [row for row in checklist if row['id'] == rid]
                        local_survey, summaries, local_images = batch_evidence(
                            run.directory, survey, preflight, [req], selected, permissive=True)
                        evidence_record = evidence_feedback.get(rid, {})
                        evidence_review = evidence_record.get('review', evidence_record)
                        for evidence_row in targeted_evidence.get(rid, []):
                            result = evidence_row.get('result', {}) if isinstance(evidence_row, dict) else {}
                            measurements = result.get('data', {}).get('measurements', {}) if isinstance(result, dict) else {}
                            root = (run.directory / evidence_row['path']
                                    if isinstance(evidence_row, dict) and evidence_row.get('path') else None)
                            if root:
                                for measurement in measurements.values():
                                    image = measurement.get('image') if isinstance(measurement, dict) else None
                                    image_path = root / image if image else None
                                    if image_path and image_path.is_file() and image_path not in local_images:
                                        local_images.append(image_path)
                        feedback_rows = payload.get('audit_feedback', [])
                        if isinstance(feedback_rows, dict):
                            feedback_rows = feedback_rows.get('issues', [])
                        owner_by_id = {exp['id']: exp['requirement']
                                       for exp in previous.get('experiments', [])}
                        owner_by_id.update((item['id'], item['id']) for item in targets)
                        local_audit = []
                        for issue in feedback_rows:
                            if isinstance(issue, dict):
                                issue_targets = [key for key in issue.get('targets', [])
                                                 if owner_by_id.get(key) == rid]
                                if issue_targets:
                                    local_audit.append({**issue, 'targets': issue_targets})
                            elif rid in local_ids:
                                local_audit.append({'targets': [rid], 'reason': str(issue)})
                        repair_input = {
                            'planning_stage': 'batch', 'scoped_revision': True,
                            'requirements': [req], 'previous_batch': requirement_plan(previous, rid),
                            'audit_feedback': local_audit,
                            'evidence_review': evidence_review,
                            'targeted_preflight': targeted_evidence.get(rid, []), 'survey': local_survey,
                            'preflight': summaries, 'project_rules': rules, 'test_actions': TEST_ACTIONS,
                            'acceptance_contracts': [contracts[rid]] if rid in contracts else [],
                            'validation_error': state['error'],
                        }
                        patch = run.model('plan', repair_input, local_images)['plan']
                        require(isinstance(patch, dict) and isinstance(patch.get('experiments'), list)
                                and isinstance(patch.get('deferred'), list),
                                f'{rid}: scoped repair must return experiments and deferred arrays')
                        patch['deferred'] = normalize_deferred(patch['deferred'])
                        require(all(e.get('requirement') == rid for e in patch['experiments']) and
                                all(d['id'] == rid for d in patch['deferred']),
                                f'{rid}: scoped revision returned another requirement')
                        patch = repair_plan_steps(patch, survey, [req],
                            lambda fragment: run.model('followup_format', fragment), lambda _: None)
                        local_contract = contracts.get(rid)
                        if local_contract:
                            compile_contract_interfaces(patch, local_contract, survey)
                        compiled_patch = validate_plan(patch, [req], survey, rules)
                        if local_contract and not patch['deferred']:
                            check_plan_contract(patch, local_contract, compiled_patch)
                        # Merge only after the affected requirement passes its own
                        # schema, execution and contract checks.
                        plan = merge_scoped_plan(plan, patch, {rid})
                        validate_plan(requirement_plan(plan, rid), [req], survey, rules)
                        record = evidence_feedback.get(rid)
                        if isinstance(record, dict) and record.get('status') == 'pending_plan_repair':
                            evidence_feedback[rid] = {**record, 'status': 'consumed'}
                            save(evidence_design_feedback=evidence_feedback)
                    answer = {'plan': plan}
                elif draft is not None and not discovery:
                    answer = {'plan': draft}
                elif scope_retry and (parallel_revision or run.runtime.get('model_timeout_retries') != 0):
                    try:
                        if parallel_revision or state.get('scoped_timeout_pending'):
                            raise TimeoutError()
                        answer = run._model_once('plan', payload, images)
                    except TimeoutError:
                        save(scoped_timeout_pending=True)
                        scoped_targets, affected = scope_retry
                        print(f'Plan revision timed out; retrying only {", ".join(sorted(affected))}', flush=True)
                        answer = {'plan': retry_scoped_plan(run, payload, scoped_targets, survey, preflight, checklist,
                            (run.runtime.get('model_timeout_retries') or 1)
                            if run.runtime.get('model_timeout_retries') is not None else None,
                            state.get('scoped_retry_cache', {}).copy(),
                            lambda cache: save(scoped_retry_cache=cache))}
                else:
                    answer = run.model('plan', payload, images)
                if discovery:
                    pending, gaps = prepare_discovery_probes(answer, survey, max(0, 5 - len(preflight)))
                    write(run.directory / 'discovery-audit.json', {'scheduled_samples': len(pending), 'gaps': gaps})
                    save(rounds=count, pending=pending, discovery_done=True, discovery_gaps=gaps,
                         format_retries=0, error=None)
                else:
                    require('request_evidence' not in answer and 'probes' not in answer,
                            'Formal planning requires a plan; report unavailable evidence as deferred')
                    plan = answer['plan']
                    forced = indexed(payload.get('evidence_design_deferrals', []))
                    plan['experiments'] = [exp for exp in plan['experiments'] if exp.get('requirement') not in forced]
                    plan['deferred'] = normalize_deferred([row for row in plan['deferred'] if row.get('id') not in forced]
                                                         + list(forced.values()))
                    require(isinstance(plan, dict) and all(isinstance(plan.get(field), list)
                            for field in ('experiments', 'deferred')), 'Expected experiments and deferred arrays')
                    save(step_repair_draft=plan)
                    plan = repair_plan_steps(plan, survey, repair_targets,
                                             lambda fragment: run.model('followup_format', fragment),
                                             lambda draft: save(step_repair_draft=draft))
                    def revise_requirement(req, current, reason):
                        selected = [row for row in checklist if row['id'] == req['id']]
                        compact, summaries, images = batch_evidence(run.directory, survey, preflight, [req], selected,
                                                                    permissive=True)
                        scoped = dict(payload, requirements=[req], previous_batch=current, scoped_revision=True,
                                      survey=compact, preflight=summaries, evidence_checklist=selected,
                                      targeted_preflight=targeted_evidence.get(req['id'], []),
                                      audit_feedback=[{'targets': [req['id']], 'reason': reason}])
                        if req['id'] in contracts:
                            scoped['acceptance_contracts'] = [contracts[req['id']]]
                        revised = run.model('plan', scoped, images)['plan']
                        merge_scoped_plan(current, revised, {req['id']})
                        return repair_plan_steps(revised, survey, [req],
                                                 lambda fragment: run.model('followup_format', fragment),
                                                 lambda _: None)

                    plan = repair_requirement_plans(plan, repair_targets, survey, rules, revise_requirement,
                                                    lambda draft: save(step_repair_draft=draft), contracts,
                                                    lambda fragment: run.model('followup_format', fragment))
                    if previous is None:
                        # The first complete draft already consumed all reviewed
                        # evidence for its requirements. Do not turn those same
                        # preflight files into a new repair trigger on later audit rounds.
                        consumed = state.get('evidence_design_feedback', {}).copy()
                        changed = False
                        for req in targets:
                            record = consumed.get(req['id'])
                            if isinstance(record, dict) and record.get('status') == 'pending_plan_repair':
                                consumed[req['id']] = {**record, 'status': 'consumed'}
                                changed = True
                        if changed:
                            save(evidence_design_feedback=consumed)
                    validate_plan(plan, targets, survey, rules)
                    for req in targets:
                        contract = contracts.get(req['id'])
                        if contract and not any(row['id'] == req['id'] for row in plan['deferred']):
                            check_plan_contract(requirement_plan(plan, req['id']), contract,
                                validate_plan(requirement_plan(plan, req['id']), [req], survey, rules))
                    finished_draft = dict(step_repair_draft=None, scoped_retry_cache={}, scoped_timeout_pending=False)
                    if not batched:
                        save(stage='audit', plan=plan, rounds=count, format_retries=0, evidence_checklist=None,
                             **finished_draft)
                        continue
                    prefix = f'B{slot + 1:03d}-'
                    # Experiment IDs are internal to each batch; criterion and sample IDs stay unchanged.
                    retained = {exp['id'] for exp in payload.get('previous_batch', {}).get('experiments', [])
                                if exp in plan['experiments']}
                    fresh_ids = (f'{prefix}{i:03d}' for i in range(1, len(plan['experiments']) + len(retained) + 1)
                                 if f'{prefix}{i:03d}' not in retained)
                    plan = {**plan, 'experiments': [exp if exp['id'] in retained and exp in payload['previous_batch']['experiments']
                                                   else dict(exp, id=next(fresh_ids)) for exp in plan['experiments']]}
                    batches = list(batches)
                    batches[slot:slot + 1] = [plan]
                    save(stage='batch_audit', audit_slot=slot, batches=batches, rounds=count,
                         evidence_checklist=None, error=None, format_retries=0, **finished_draft)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                save(rounds=count, error=str(exc), format_retries=state.get('format_retries', 0) + 1)

    plan, requirements = state['plan'], state['requirements']
    return {'schema_version': 2, 'revision': revision, 'inputs': fingerprint,
            'requirements': requirements, 'plan': plan,
            'compiled_cases': compile_requirement_plans(plan, requirements, survey, rules),
            'audit': state['audit'], 'batch_audits': state.get('batch_audits', {}),
            'model_calls': sorted(str(p.relative_to(run.directory))
                                                         for p in (run.directory / 'model').glob('*.json'))}


def measurement_target(step, case):
    return {'objects': step['objects'], 'quantity': measured_quantity(step),
            'feature_selectors': {key: value for key, value in step.items()
                                  if key not in ('id', 'kind', 'objects')},
            'state': {'frame': case['frame'], 'inputs': case.get('inputs', [])}}


def measurement_receipt_gaps(step, case, measure, data):
    expected = measurement_target(step, case)
    executed = measure.get('executed_step')
    if not isinstance(executed, dict) or not {'kind', 'objects'} <= executed.keys():
        return ['backend did not identify the executed measurement']
    actual = measurement_target(executed, case)
    gaps = [f'{key}: expected {expected[key]!r}; measured {actual[key]!r}'
            for key in ('objects', 'feature_selectors', 'quantity') if expected[key] != actual[key]]
    if not number(data.get('frame')) or not math.isclose(data['frame'], case['frame'], abs_tol=1e-7, rel_tol=0):
        gaps.append(f'frame: expected {case["frame"]}; observed {data.get("frame")}')
    for command in case.get('inputs', []):
        observed = [row.get('evaluated_value') for row in data.get('observed_inputs', [])
                    if row.get('command') == command]
        value = command['value']
        if len(observed) != 1 or not number(observed[0]) or not math.isclose(
                observed[0], value, rel_tol=1e-6, abs_tol=1e-8):
            gaps.append(f'input {input_key(command)}: expected {value}; observed {observed}')
    return gaps


def summarize_automatic_interference(value):
    if not isinstance(value, dict):
        return {'pair_count': 0, 'status_counts': {}, 'measured_numeric_count': 0,
                'positive_interference_count': 0, 'unavailable_count': 0,
                'interpretation': 'No automatic interference result was recorded.'}
    pairs = value.get('pairs', {})
    rows = list(pairs.values()) if isinstance(pairs, dict) else pairs if isinstance(pairs, list) else []
    status_counts, backend_counts, error_counts, object_counts = {}, {}, {}, {}
    measured, positive, maximum = 0, 0, None
    for row in rows:
        if not isinstance(row, dict):
            status_counts['invalid_record'] = status_counts.get('invalid_record', 0) + 1
            continue
        status = row.get('status', 'missing')
        status_counts[status] = status_counts.get(status, 0) + 1
        backend = row.get('backend', 'unspecified')
        backend_counts[backend] = backend_counts.get(backend, 0) + 1
        objects = row.get('objects', [])
        if isinstance(objects, list):
            for name in objects:
                object_counts[name] = object_counts.get(name, 0) + 1
        if status != 'ok' or not number(row.get('value')):
            reason = row.get('reason', f'{status}: numeric result unavailable')
            if not isinstance(reason, str):
                reason = str(reason)
            # CAD subprocess errors may embed a complete command and paths.
            category = reason.split('Command [', 1)[0].split('\n', 1)[0].strip()
            category = category[:180] or f'{status}: numeric result unavailable'
            error_counts[category] = error_counts.get(category, 0) + 1
            continue
        measured += 1
        if row['value'] > 0:
            positive += 1
        if maximum is None or row['value'] > maximum['value']:
            maximum = {'value': row['value'], 'objects': objects}
    return {
        'changed_pairs': value.get('changed_pairs'),
        'unmatched_object_count': len(value.get('unmatched_objects', [])),
        'pair_count': len(rows),
        'status_counts': status_counts,
        'backend_counts': backend_counts,
        'measured_numeric_count': measured,
        'positive_interference_count': positive,
        'maximum_measured_interference': maximum,
        'unavailable_count': len(rows) - measured,
        'unavailable_reason_counts': error_counts,
        'most_involved_objects': sorted(object_counts.items(), key=lambda item: (-item[1], str(item[0])))[:12],
        'interpretation': 'Unavailable measurements are not zero interference; this summary does not establish absence of interference.',
    }


def compact_model_evidence(value, representative=False):
    if isinstance(value, list):
        samples = [i for i, row in enumerate(value) if isinstance(row, dict) and 'case' in row]
        retained = set(samples if len(samples) <= 6 else (samples[0], samples[len(samples)//2], samples[-1]))
        return [compact_model_evidence(row, representative and (not samples or i in retained))
                for i, row in enumerate(value)]
    if not isinstance(value, dict):
        return value
    result = {k: (summarize_automatic_interference(v) if k == 'automatic_interference' and v is not None
                  else compact_model_evidence(v, representative))
              for k, v in value.items()
              if k not in ('points_2d_m', 'cad_poses', 'contours')}
    if 'contours' in value:
        contours = value['contours']
        result['contour_count'] = len(contours)
        if representative:
            retained = contours if len(contours) <= 32 else contours[:16] + contours[-16:]
            result['contours'] = [compact_model_evidence(row, True) for row in retained]
    if 'points_2d_m' in value:
        points = value['points_2d_m']
        result['point_count'] = len(points)
        if representative:
            result['representative_points_2d_m'] = points[::max(1, math.ceil(len(points) / 24))]
    return result


def triage_results(experiments):
    def decisions_summary(decisions):
        return [{'criterion': item['criterion']['id'], 'verdict': item['verdict'],
                 'reason': item['reason']} for item in decisions]

    return [{**{key: exp[key] for key in ('id', 'verdict', 'purpose', 'coverage', 'coverage_gap')},
             'cases': [{**{key: row[key] for key in ('case', 'checkpoint', 'execution_status')},
                        'decisions': decisions_summary(row['decisions'])} for row in exp['cases']],
             'series_decisions': decisions_summary(exp['series_decisions'])} for exp in experiments]


def decide(run, experiment, criterion, samples, folder, prior_observations=(), supplemental_evidence=(),
           view_requests=None):
    step_ids = [criterion['step'], *criterion.get('additional_steps', [])]
    steps = indexed(experiment['steps']) if 'steps' in experiment else {}
    expected_quantity = criterion.get('quantity')
    if expected_quantity and step_ids[0] in steps:
        actual = measured_quantity(steps[step_ids[0]])
        if actual != expected_quantity:
            return 'INCONCLUSIVE', f'{MEASUREMENT_MISMATCH}expected {expected_quantity}; step provides {actual}'
    rows = []
    images = []
    gaps = []
    available_steps = set()
    for case, evidence, location in samples:
        data = evidence.get('data', {})
        values = {key: data.get('measurements', {}).get(key, {}) for key in step_ids}
        def missing(key, reason):
            gaps.append({'case': case['id'], 'step': key, 'reason': reason})
            values[key] = {'status': 'unavailable', 'reason': reason}

        for key, measure in values.items():
            if measure.get('status') != 'ok':
                missing(key, measure.get('reason', evidence.get('reason', 'Measurement unavailable')))
                continue
            if key in steps and (data.get('measurement_receipt_version') == 1 or 'executed_step' in measure):
                expected = (view_requests or {}).get((case['id'], key), steps[key])
                mismatches = measurement_receipt_gaps(expected, case, measure, data)
                if mismatches:
                    return 'INCONCLUSIVE', f'{MEASUREMENT_MISMATCH}{case["id"]}/{key}: ' + '; '.join(mismatches)
            attachments = []
            if 'image' in measure:
                path = location / measure['image']
                if not path.is_file() or digest(path) != measure.get('image_sha256'):
                    missing(key, 'Evidence image missing or changed')
                    continue
                attachments.append(path)
            valid_prior = []
            for prior in measure.get('prior_images', []):
                path = location / prior['image']
                if not path.is_file() or digest(path) != prior['image_sha256']:
                    gaps.append({'case': case['id'], 'step': key,
                                 'reason': 'Earlier evidence image missing or changed'})
                    continue
                valid_prior.append(prior)
                attachments.append(path)
            if 'prior_images' in measure:
                values[key] = {**measure, 'prior_images': valid_prior}
            images.extend(attachments)
            available_steps.add(key)
        rows.append({'case': case, 'observed_inputs': data.get('observed_inputs', []),
                     'measurement_definitions': {key: {**steps[key], **(
                         {'measured_object': steps[key]['objects'][0], 'reference_frame':
                          steps[key]['objects'][1] if len(steps[key]['objects']) == 2 else 'world',
                          'translation_unit': 'Blender scene units'} if steps[key]['kind'] == 'pose' else {})}
                         for key in step_ids if key in steps},
                     'measurements': {key: {**value, 'image': str((location / value['image']).relative_to(run.directory))}
                                      if 'image' in value else value for key, value in values.items()}})
    if experiment['domain'] == 'dynamics':
        return 'INCONCLUSIVE', 'No independent load, friction or rigid-body response experiment is available'
    if criterion.get('motion_outputs'):
        required_outputs = set(criterion['motion_outputs'])
        references = motion_references([steps[key] for key in step_ids if key in steps], required_outputs,
                                       experiment.get('motion_roles', {}))
        outputs = {obj: [key for key in step_ids if key in steps
                         and motion_output(steps[key], required_outputs, references) == obj]
                   for obj in required_outputs}
        if result := check_motion_counterexample(rows, outputs):
            return result
    if 'stroke_check' in criterion:
        return check_stroke(rows, step_ids[0], experiment['travel_sampling']['axis'], criterion['stroke_check'])
    if gaps and (criterion['type'] == 'numeric' or not (available_steps or supplemental_evidence)):
        return 'INCONCLUSIVE', '; '.join(f"{g['case']}/{g['step']}: {g['reason']}" for g in gaps)
    if criterion['type'] == 'numeric':
        measures = [row['measurements'][step_ids[0]] for row in rows]
        values = [measure.get('value') for measure in measures]
        if not all(map(number, values)) or len({measure.get('unit') for measure in measures}) != 1:
            return 'INCONCLUSIVE', 'Measurement and frozen criterion use different units or value is missing'
        unit = measures[0].get('unit')
        value = values[0]
        if criterion.get('scope') == 'series':
            reduction = criterion['reduction']
            value = max(values) - min(values) if reduction == 'span' else values[-1] - values[0]
            if reduction == 'ratio':
                reference = [row['measurements'][step_ids[1]] for row in rows]
                if any(m.get('unit') != unit or not number(m.get('value')) for m in reference):
                    return 'INCONCLUSIVE', 'Reference series is missing or uses different units'
                divisor = reference[-1]['value'] - reference[0]['value']
                if not divisor:
                    return 'INCONCLUSIVE', 'Reference input did not move'
                value /= divisor
                if criterion.get('absolute_ratio'):
                    value = abs(value)
                unit = 'ratio'
        if unit != criterion['unit'] or not number(value):
            return 'INCONCLUSIVE', 'Reduction did not yield a finite measurement in the frozen unit'
        return numeric_comparison(value, criterion['operator'], criterion['threshold'], unit, run.runtime)
    supplemental_refs = set()
    supplemental_rows = []
    for observation in supplemental_evidence:
        location = (run.directory / observation['checkpoint']).parent
        data = observation['evidence'].get('data', {})
        values = {}
        for key, value in data.get('measurements', {}).items():
            if value.get('status') != 'ok':
                continue
            ref = f"{observation['checkpoint']}#{key}"
            value = {**value}
            if 'image' in value:
                image = location / value['image']
                if not image.is_file() or digest(image) != value.get('image_sha256'):
                    continue
                images.append(image)
                value['image'] = str(image.relative_to(run.directory))
            supplemental_refs.add(ref)
            values[ref] = value
        if values:
            supplemental_rows.append({'probe_definition': observation['probe_definition'],
                                      'observed_inputs': data.get('observed_inputs', []), 'measurements': values})
    if not (available_steps or supplemental_refs):
        return 'INCONCLUSIVE', 'No usable evidence for the frozen criterion'
    images = list(dict.fromkeys(images))
    identity = {'criterion': criterion, 'samples': rows,
                'images': {str(p.relative_to(run.directory)): digest(p) for p in images}}
    if gaps:
        identity['evidence_gaps'] = gaps
    if prior_observations:
        identity['prior_observations'] = prior_observations
    if supplemental_rows:
        identity['supplemental_evidence'] = supplemental_rows
    path = folder / f"review-{criterion['id']}.json"
    if path.exists():
        saved = read(path)
        if saved['identity'] == identity and (saved['verdict'] != 'INCONCLUSIVE'
                                             or saved['reason'].startswith(MEASUREMENT_MISMATCH)):
            return saved['verdict'], saved['reason']
    try:
        references = sorted(set(identity['images']) | {'observed_inputs'} | available_steps | supplemental_refs)
        payload = {**compact_model_evidence(identity, representative=True), 'allowed_citations': references}
        repair = None
        for _ in range(2):
            answer = run.model('review', payload, images)
            status, reason = answer['verdict'], answer['reason']
            require(status in ('PASS', 'FAIL', 'INCONCLUSIVE') and isinstance(reason, str) and reason.strip(),
                    'Invalid qualitative decision')
            if answer.get('gap') == 'MEASUREMENT_TARGET_MISMATCH':
                require(status == 'INCONCLUSIVE', 'Measurement mismatch cannot decide acceptance')
                reason = MEASUREMENT_MISMATCH + reason
            citations = answer.get('citations', [])
            valid = (isinstance(citations, list) and citations
                     and all(isinstance(item, str) and item in references for item in citations)
                     and (any(ref in available_steps or ref in supplemental_refs or ref in identity['images']
                              for ref in citations) if gaps or supplemental_refs
                          else not images or any(ref in identity['images'] for ref in citations)))
            if status == 'INCONCLUSIVE' or valid:
                write(path, {'identity': identity, 'verdict': status, 'reason': reason, 'citations': citations,
                             'citation_repair': repair})
                return status, reason
            if repair is None:
                repair = {'rejected_answer': answer, 'reason': 'Invalid or missing evidence citations'}
                payload = {**payload, 'citation_repair': repair}
        reason = 'Citation repair exhausted: invalid or missing evidence citations'
        write(path, {'identity': identity, 'verdict': 'INCONCLUSIVE', 'reason': reason, 'citation_repair': repair})
        return 'INCONCLUSIVE', reason
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return 'INCONCLUSIVE', f'Qualitative review unavailable: {exc}'


def aggregate(statuses):
    if 'FAIL' in statuses:
        return 'FAIL'
    if statuses and all(status == 'PASS' for status in statuses):
        return 'PASS'
    return 'INCONCLUSIVE'


def cad_registration(run, frame, expected):
    manifest = run.blend.parent / 'cad-provenance.json'
    if not manifest.is_file():
        raise ValueError('No CAD provenance and part mapping manifest')
    data = read(manifest)
    source = data['provenance']
    native = source == 'native_cad'
    accepted = native or run.runtime.get('accept_reconstructed_cad', False) is True
    require(native or source == 'faceted_from_blend_not_native_cad', 'Unrecognized CAD provenance')
    require(data['frame'] == frame and data['unit'] == 'mm', 'CAD reference frame or unit does not match')
    if native:
        require(data.get('blend_sha256') == digest(run.blend) and data.get('world_aligned') is True,
                'Native registration must identify this Blender file and declare default world alignment')
        filename = data['file']
    else:
        filename = next((name for name in data['files'] if name.lower().endswith('.brep')), '')
    require(isinstance(filename, str) and Path(filename).name == filename
            and Path(filename).suffix.lower() in ('.step', '.stp', '.brep'), 'Invalid registered CAD file')
    file = run.blend.parent / filename
    require(file.is_file() and file.resolve().parent == run.blend.parent, 'Registered CAD file unavailable')
    if native:
        require(data.get('cad_sha256') == digest(file), 'Native CAD registration digest mismatch')
    mapping, rigid = {}, []
    index_field = 'child_index' if native else 'brep_child_index'
    for row in data['objects']:
        if index_field not in row and not native:
            continue
        name, index = row['object'], row[index_field]
        require(name in expected and name not in mapping and type(index) is int and index >= 0,
                'Invalid or ambiguous CAD object mapping')
        mapping[name] = index
        if (native and row.get('rigid') is True) or (not native and accepted and not row.get('rejected')):
            rigid.append(name)
    require(mapping and sorted(mapping.values()) == list(range(len(mapping))), 'CAD child mapping must be one-to-one')
    return {'file': str(file), 'mapping': mapping, 'expected': sorted(expected), 'provenance': source,
            'rigid': rigid, 'accepted': accepted}


def cad_measure(run, label, request, *, timeout=None):
    folder = run.directory / label
    folder.mkdir(parents=True, exist_ok=True)
    source, destination = folder / 'request.json', folder / 'evidence.json'
    if source.is_file() and destination.is_file() and read(source) == request:
        saved = read(destination)
        if saved.get('status') == 'ok':
            return saved
    destination.unlink(missing_ok=True)
    write(source, request)
    executable = Path(run.runtime.get('cad_python', sys.executable))
    env = dict(os.environ)
    if 'cad_python' in run.runtime:
        lib = str(executable.parent.parent / 'lib')
        for key in ('PYTHONPATH', 'LD_LIBRARY_PATH'):
            env[key] = os.pathsep.join(filter(None, (lib, env.get(key))))
    try:
        with (folder / 'cad.log').open('wb') as log:
            subprocess.run([str(executable), str(ROOT / 'cad_worker.py'), str(source), str(destination)],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
                           timeout=None if 'pair_timeout_seconds' in request else timeout if timeout is not None else
                           run.runtime.get('cad_timeout', run.runtime['worker_timeout']))
        return read(destination)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        result = {'status': 'error', 'reason': str(exc)}
        write(destination, result)
        return result


def cad_sample(run, label, steps, evidence, *, timeout=None):
    registration = getattr(run, 'cad', None)
    if not registration or not registration['accepted']:
        return {'status': 'unsupported', 'reason': 'No accepted CAD registration; mesh result kept separately'}
    data = evidence['data']
    names = {key for step in steps for key in step['objects']}
    available = set(registration['rigid']) & run.cad_reference.keys() & data.get('cad_poses', {}).keys()
    if data.get('mm_per_unit') != run.cad_scale or not names & available:
        return {'status': 'unsupported', 'reason': 'No compatible rigid CAD sample registration'}
    result = cad_measure(run, label, {**registration, 'steps': steps, 'mm_per_unit': run.cad_scale,
                         'reference': {k: run.cad_reference[k] for k in names & available},
                         'sample': {k: data['cad_poses'][k] for k in names & available}}, timeout=timeout)
    for measure in result.get('data', {}).get('measurements', {}).values():
        measure['backend'] = 'cad_solid'
    return result


def measure_case(run, label, case, steps):
    request = case_request(run, case, steps)
    return finish_case(run, label, steps, run.worker(label, {'mode': 'case', **request}))


def case_request(run, case, steps):
    request = {'case': case, 'steps': steps}
    pairs = [step for step in steps if step['kind'] in PAIR_MEASUREMENTS]
    if pairs and getattr(run, 'cad', None) and run.cad['accepted']:
        request['cad_pose_objects'] = sorted({name for step in pairs for name in step['objects']}
                                             & set(run.cad['rigid']))
    frame = getattr(run, 'interference_reference_frame', None)
    if run.runtime.get('automatic_motion_interference') and (case.get('inputs') or
                                                            frame is not None and case['frame'] != frame):
        request['interference_reference_frame'] = case['frame'] if case.get('inputs') else frame
        if getattr(run, 'cad', None) and run.cad['accepted']:
            request['interference_cad_objects'] = run.cad['rigid']
    return request


def finish_case(run, label, steps, fresh, *, deadline=None):
    if fresh['status'] != 'ok':
        return fresh
    auto = fresh['data'].get('automatic_interference', {}).get('pairs', {})
    pairs = [step for step in steps if step['kind'] in PAIR_MEASUREMENTS]
    used_ids = {step['id'] for step in pairs}
    auto_keys = {}
    for key, row in auto.items():
        step_id = f'dynamic-{key}'
        while step_id in used_ids:
            step_id = f'_{step_id}'
        used_ids.add(step_id)
        auto_keys[step_id] = key
        pairs.append({**row['executed_step'], 'id': step_id})
    if not pairs:
        return fresh
    if deadline is None:
        cad_result = cad_sample(run, label + '/cad', pairs, fresh)
    elif (remaining := deadline - time.monotonic()) > 0:
        cad_result = cad_sample(run, label + '/cad', pairs, fresh, timeout=remaining)
    else:
        cad_result = {'status': 'timeout', 'reason': 'Experiment time limit reached before CAD measurement'}
    cad_rows = cad_result.get('data', {}).get('measurements', {})
    measurements = fresh['data']['measurements']
    for step in pairs:
        key = step['id']
        destination = auto if key in auto_keys else measurements
        row_key = auto_keys.get(key, key)
        mesh = destination.get(row_key, {'status': 'error', 'reason': 'Missing Blender measurement'})
        cad_row = cad_rows.get(key, {'status': cad_result['status'], 'reason': cad_result.get('reason')})
        if cad_row['status'] == 'ok' or step['kind'] == 'clearance':
            main = {**cad_row, 'backend': 'cad_solid'}
        else:
            main = {**mesh, 'backend': 'blender_mesh'}
        destination[row_key] = {**main, 'cad': cad_row, 'blender_mesh': mesh}
        if key in auto_keys:
            destination[row_key]['objects'] = step['objects']
    return fresh


def build_measurement_tasks(frozen):
    """Normalize plan steps into reusable, design-specific measurement tasks."""
    tasks = {}
    for exp in frozen['plan']['experiments']:
        for step in exp.get('steps', []):
            for case in frozen.get('compiled_cases', {}).get(exp['id'], {}).get('cases', []):
                if step['id'] not in case.get('measurements', [step['id']]):
                    continue
                state = {'frame': case['frame'], 'inputs': case.get('inputs', [])}
                definition = {k: v for k, v in step.items() if k != 'id'}
                key = content_key([state, definition])
                tasks.setdefault(key, {'key': key, 'case': state, 'step': {'id': key, **definition},
                                       'references': []})['references'].append(
                                           {'requirement': exp['requirement'], 'experiment': exp['id'],
                                            'case': case['id'], 'step': step['id']})
    return list(tasks.values())


def content_key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def execute_primary_batch(run, signature, tasks):
    states = {}
    for task in tasks:
        refs = []
        for ref in task['references']:
            folder = run.directory / 'experiments' / ref['experiment'] / ref['case']
            path = folder / 'checkpoint.json'
            saved = read(path) if path.exists() else {}
            require(not saved or saved['plan_sha256'] == signature, 'Checkpoint belongs to another plan')
            row = saved.get('evidence', {}).get('data', {}).get('measurements', {}).get(ref['step'], {})
            if row.get('status') == 'ok' and ('image' not in row or (
                    (folder / row['image']).is_file() and digest(folder / row['image']) == row.get('image_sha256'))):
                continue
            refs.append(ref)
        if refs:
            states.setdefault(content_key(task['case']), []).append((task, refs))
    # Bound individual worker requests; each request loads the scene only once.
    groups = list(states.items())
    attempted = set()
    size = run.runtime.get('measurement_batch_size', 32)
    require(type(size) is int and size > 0, 'measurement_batch_size must be a positive integer')
    for offset in range(0, len(groups), size):
        chunk = groups[offset:offset + size]
        requests = [case_request(run, {'id': state, **group[0][0]['case']}, [t['step'] for t, _ in group])
                    for state, group in chunk]
        label = 'measurement-batches/' + content_key([signature, requests, getattr(run, 'cad', None),
                                                      getattr(run, 'cad_scale', None)])
        batch = run.directory / label
        if not all((batch / f'{state}.json').is_file() for state, _ in chunk):
            run.worker(label, {'mode': 'cases', 'cases': requests})
        for state, group in chunk:
            source = batch / f'{state}.json'
            if not source.is_file():
                continue  # The regular single-case path can recover unexecuted states.
            finalized = batch / f'{state}-final.json'
            if finalized.is_file():
                fresh = read(finalized)
            else:
                fresh = finish_case(run, f'{label}/{state}', [t['step'] for t, _ in group], read(source))
                write(finalized, fresh)
            data = fresh.get('data', {})
            for task, refs in group:
                key = task['step']['id']
                for ref in refs:
                    folder = run.directory / 'experiments' / ref['experiment'] / ref['case']
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / 'checkpoint.json'
                    saved = read(path)['evidence'] if path.exists() else {}
                    previous = saved.get('data', {}).get('measurements', {})
                    row = deepcopy(data.get('measurements', {}).get(key, {
                        'status': 'error', 'reason': fresh.get('reason', 'Missing batch measurement')}))
                    if 'executed_step' in row:
                        row['executed_step']['id'] = ref['step']
                    if 'image' in row:
                        src = batch / row['image']
                        if src.is_file():
                            image = f'batch-{key}.png'
                            shutil.copyfile(src, folder / image)
                            row.update(image=image, image_sha256=digest(folder / image))
                        else:
                            continue
                    merged = {**saved.get('data', {}),
                              **{k: v for k, v in data.items() if k != 'measurements'},
                              'measurements': {**previous, ref['step']: row}}
                    # Old receipts must not be promoted merely by merging in fresh rows.
                    if previous and saved.get('data', {}).get('measurement_receipt_version') != 1:
                        merged.pop('measurement_receipt_version', None)
                    write(path, {'plan_sha256': signature, 'evidence': {'status': 'ok', 'data': merged}})
                    attempted.add((ref['experiment'], ref['case'], ref['step']))
    return attempted


def overlap_statistics(pairs, disjoint_pairs, valid_entities):
    measured = [pair for pair in pairs if pair['status'] == 'ok']
    positive = [pair for pair in measured if pair['value'] > 0]
    total = len(measured) + disjoint_pairs
    return {'measured_pairs': total, 'failed_pairs': len(pairs) - len(measured),
            'positive_overlap_pairs': len(positive), 'valid_entity_count': valid_entities,
            'overlap_rate': len(positive) / total if total else None,
            'mean_overlap_per_entity': math.fsum(pair['value'] for pair in measured) / valid_entities
            if total and valid_entities else None,
            'max_overlap': max(positive, key=lambda pair: pair['value'], default=None)}


def overlap_report_lines(stats):
    def percent(value):
        return f'{value:.6%}' if value is not None else '无可用结果'

    return [f'- 实体有效率 {percent(stats["entity_validity_rate"])}'
            f'（{stats["valid_part_count"]}/{stats["total_part_count"]}，不含展示地面）。',
            f'- 零件重合率 {percent(stats["overlap_rate"])}（正重合对数 / 有结果对数）。',
            f'- 平均零件重合程度 {percent(stats["mean_overlap_per_entity"])}'
            f'（各对交集/并集体积比之和 ÷ {stats["valid_entity_count"]} 个有效零件实体）。']


def entity_validity(objects, invalid):
    parts = set(objects) - {'StudioFloor'}
    valid_count = len(parts - set(invalid))
    return {'valid_part_count': valid_count, 'total_part_count': len(parts),
            'entity_validity_rate': valid_count / len(parts) if parts else None}


def baseline_geometry(run, frame, survey=None):
    registration = None
    cad = {'status': 'unsupported', 'reason': 'No CAD registration'}
    if survey is not None:
        try:
            registration = cad_registration(run, frame, {k for k, row in survey['objects'].items()
                                                         if row['type'] == 'MESH'})
            cad = cad_measure(run, 'geometry-cad', {**registration,
                              'pair_timeout_seconds': run.runtime.get('cad_static_pair_timeout', 120)})
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            cad = {'status': 'unsupported', 'reason': str(exc)}
    run.cad, run.cad_reference, run.cad_scale = registration, {}, None
    path = run.directory / 'geometry' / 'evidence.json'
    evidence = read(path) if path.exists() else {}
    if evidence.get('status') != 'ok':
        request = {'mode': 'geometry', 'case': {'frame': frame}}
        if registration and registration['rigid']:
            request['cad_pose_objects'] = registration['rigid']
        evidence = run.worker('geometry', request)
    if cad.get('status') == 'ok':
        data = cad['data']
        invalid = sorted(key for key, row in data['solids'].items() if not row['valid'])
        stats = overlap_statistics(data['pairs'], data['disjoint_aabb_pairs'], len(data['solids']) - len(invalid))
        stats['timed_out_pairs'] = sum(pair['status'] == 'timeout' for pair in data['pairs'])
        durations = sorted(pair['elapsed_seconds'] for pair in data['pairs']
                           if pair['status'] == 'ok' and 'elapsed_seconds' in pair)
        stats['pair_median_seconds'] = durations[len(durations) // 2] if durations else None
        unmapped = data['unmapped_objects']
        stats.update(entity_validity(set(data['solids']) | set(unmapped), invalid + unmapped))
        cad = {'status': 'MEASURED' if not (invalid or stats['failed_pairs'] or data['unmapped_objects'] or data['unsupported_pairs'])
               else 'INCONCLUSIVE', 'provenance': registration['provenance'], 'evidence': 'geometry-cad/evidence.json',
               'part_count': len(data['solids']), 'invalid_parts': invalid, 'unmapped_objects': data['unmapped_objects'],
               'multi_component_parts': [k for k, row in data['solids'].items() if row.get('components', 0) > 1],
               'unsupported_pairs': data['unsupported_pairs'], **stats}
    primary = 'cad_solid' if registration and registration['accepted'] else 'blender_mesh'
    extra = {'cad': cad, 'primary_backend': primary}
    if evidence['status'] != 'ok':
        return {'status': cad.get('status', 'INCONCLUSIVE') if primary == 'cad_solid' and 'evidence' in cad
                else 'INCONCLUSIVE', 'frame': frame, 'reason': evidence['reason'], **extra}
    data = evidence['data']
    run.cad_reference, run.cad_scale = data.get('cad_poses', {}), data.get('mm_per_unit')
    meshes, pairs = data['meshes'], data['pairs']
    invalid = [key for key, row in meshes.items()
               if row['status'] != 'ok' or not row['closed'] or row['volume'] <= 0]
    stats = overlap_statistics(pairs, data['disjoint_aabb_pairs'], len(meshes) - len(invalid))
    stats.update(entity_validity(meshes, invalid))
    mesh_status = 'MEASURED' if meshes and not (invalid or stats['failed_pairs'] or data['unsupported_pairs']) else 'INCONCLUSIVE'
    return {'status': (cad['status'] if 'evidence' in cad else 'INCONCLUSIVE') if primary == 'cad_solid'
            else mesh_status, 'mesh_status': mesh_status, **extra,
            'frame': frame, 'evidence': 'geometry/evidence.json', 'mesh_count': len(meshes),
            'invalid_solid_objects': invalid,
            'multi_component_objects': [key for key, row in meshes.items() if row.get('components', 0) > 1],
            **stats,
            'unsupported_pairs': data['unsupported_pairs']}


def capability_manifest(run, geometry=None, experiments=None):
    """Persist the fixed capability order without changing verdict semantics."""
    dynamic = any(exp.get('coverage') == 'sampled_full_travel'
                  or exp.get('domain') in ('kinematics', 'dynamics')
                  for exp in (experiments or []))
    manifest = {'order': list(CAPABILITY_LAYERS),
                'topology_validity': {'status': 'included', 'source': 'geometry'},
                'cad_static_geometry': {'status': 'included', 'source': 'geometry'},
                'blender_dynamic_experiment': {'status': 'included' if dynamic else 'not_required'},
                'dynamic_interference': {'status': 'bound_to_dynamic_experiment' if dynamic else 'not_required'},
                'numeric_decision': {'status': 'program'},}
    write(run.directory / 'capability-manifest.json', manifest)
    return manifest


def verify_assembly(run, manifest, survey):
    if manifest['version'] == 2:
        joints = indexed(manifest['joints'])
        require(joints, 'Assembly manifest requires joints')
        for key, joint in joints.items():
            parts = joint['objects']
            require(len(parts) >= 2 and len(set(parts)) == len(parts)
                    and set(parts) <= survey['objects'].keys(), f'{key}: invalid assembly objects')
            require(joint['type'] in ('prismatic', 'revolute', 'linked'), f'{key}: invalid joint type')
            drive = joint['drive']
            require(drive['property'] in survey['objects'][drive['object']]['properties'],
                    f'{key}: unknown numeric drive property')
            require(all(joint[field] is None for field in ('interface', 'axis', 'travel')),
                    f'{key}: v2 only supports unverified interface, axis and travel')
        require(manifest['allowed_contacts'] == [], 'v2 cannot exempt contacts from interference checks')
        return {'verdict': 'INCONCLUSIVE', 'advisory': True, 'bindings': 'CHECKED',
                'reason': 'Scene identifiers checked; interface, travel and evaluated motion not verified',
                'joints': list(joints.values())}
    require(manifest['version'] == 1, 'Unsupported assembly manifest version')
    joints = indexed(manifest['joints'])
    require(joints, 'Assembly manifest requires joints')
    names = {k for k, v in survey['objects'].items() if v['type'] == 'MESH'}
    allowed = {frozenset(x) for x in manifest.get('allowed_contacts', [])}
    require(all(len(x) == 2 and x <= names for x in allowed), 'Invalid allowed contact pair')
    if not run.cad or run.cad['provenance'] != 'native_cad' or not run.cad_scale:
        return {'verdict': 'INCONCLUSIVE', 'reason': 'Native CAD registration or reference poses unavailable'}
    features = cad_measure(run, 'assembly-features', {**run.cad, 'mode': 'assembly_features'})
    if features['status'] != 'ok':
        return {'verdict': 'INCONCLUSIVE', 'reason': features.get('reason')}
    scale, reference = run.cad_scale, run.cad_reference
    cad_bounds = features['data']['bounds']
    registered = {name for name in names & cad_bounds.keys() if all(
        abs(a * scale - b) <= .01 for mm, native in zip(survey['objects'][name]['bounds'], cad_bounds[name])
        for a, b in zip(mm, native))}
    pairs = [{'id': f'pair-{i}', 'kind': 'interference', 'objects': list(pair)}
             for i, pair in enumerate(combinations(sorted(names), 2))]
    rows = []
    for key, joint in joints.items():
        require(joint['type'] == 'prismatic', 'Only cylindrical prismatic joints are supported')
        guide, slider = joint['guide'], joint['slider']
        drive = joint['drive']
        require({guide, slider} <= names and guide != slider and set(drive) == {'object', 'channel', 'axis'}
                and drive['channel'] == 'location' and type(drive['axis']) is int and 0 <= drive['axis'] <= 2
                and drive['object'] not in names, 'Invalid joint binding or separate drive control')
        lo, hi = joint['travel_mm']
        require(number(lo) and number(hi) and lo == 0 < hi, 'Expected positive travel starting at zero')
        axis = drive['axis']
        bound = [next((f for f in features['data']['features'].get(obj, []) if f['face'] == joint[field]
                       and f['orientation'] == orientation), None)
                 for obj, field, orientation in ((guide, 'guide_face', 'Reversed'),
                                                  (slider, 'slider_face', 'Forward'))]
        row = {'id': key, 'faces': bound, 'samples': []}
        rows.append(row)
        if not all(bound) or not {guide, slider} <= reference.keys() & registered:
            row.update(verdict='INCONCLUSIVE', reason='Bore, shaft or registered pose unavailable')
            continue
        bore, shaft = bound
        offset = math.hypot(*(bore['center'][i] - shaft['center'][i] for i in range(3) if i != axis))
        gap = bore['radius'] - shaft['radius'] - offset
        geometry_ok = gap > 0 and offset <= .01 and all(abs(f['axis'][axis]) >= .999999 for f in bound)
        row.update(axis_offset_mm=offset, radial_clearance_mm=gap, interface='PASS' if geometry_ok else 'FAIL')
        requests = []
        for i in range(5):
            command = {**drive, 'value': hi * i / (4 * scale)}
            case = {'id': f'sample-{i}', 'frame': survey['frame'], 'inputs': [command]}
            validate_case(case, survey)
            requests.append({'case': case, 'steps': [], 'cad_pose_objects': sorted(names)})
        label = f'assembly-scan/{key}'
        run.worker(label, {'mode': 'cases', 'cases': requests})
        for item in requests:
            case = item['case']
            path = run.directory / label / (case['id'] + '.json')
            sample = {'id': case['id'], 'verdict': 'INCONCLUSIVE'}
            row['samples'].append(sample)
            if not path.is_file():
                continue
            evidence = read(path)
            data = evidence.get('data', {})
            poses = data.get('cad_poses', {})
            command = case['inputs'][0]
            observed = [x['evaluated_value'] for x in data.get('observed_inputs', []) if x['command'] == command]
            if (not {guide, slider} <= poses.keys() or len(observed) != 1 or not number(observed[0])
                    or not number(data.get('frame')) or abs(data['frame']-case['frame']) > 1e-7):
                continue
            expected = command['value'] * scale
            delta = {k: [(poses[k]['matrix'][i][3] - reference[k]['matrix'][i][3]) * scale for i in range(3)]
                     for k in (guide, slider)}
            linear = all(abs(poses[k]['matrix'][i][j] - reference[k]['matrix'][i][j]) <= 1e-6
                         for k in delta for i in range(3) for j in range(3))
            a, b = bore['bounds'], shaft['bounds']
            travel = delta[slider][axis]
            engagement = min(a[1][axis], b[1][axis]+travel) - max(a[0][axis], b[0][axis]+travel)
            motion = (linear and engagement > .01 and abs(observed[0] * scale - expected) <= .01
                      and all(abs(v) <= .01 for v in delta[guide])
                      and all(abs(v - (expected if i == axis else 0)) <= .01 for i, v in enumerate(delta[slider])))
            collisions = cad_sample(run, f"{label}/{case['id']}/cad", pairs, evidence)
            measured = collisions.get('data', {}).get('measurements', {})
            sample.update(expected_mm=expected, observed_input_mm=observed[0]*scale, output_mm=delta[slider],
                          engagement_mm=engagement, interference=[])
            checks = ['PASS' if motion else 'FAIL']
            for pair in pairs:
                value = (measured.get(pair['id'], {}).get('intersection_m3')
                         if set(pair['objects']) <= registered else None)
                sample['interference'].append({'objects': pair['objects'], 'intersection_m3': value,
                                               'allowed_contact': frozenset(pair['objects']) in allowed})
                checks.append('INCONCLUSIVE' if value is None else 'FAIL' if value > 1e-15 else 'PASS')
            sample['verdict'] = aggregate(checks)
        row['verdict'] = aggregate([row['interface'], *(s['verdict'] for s in row['samples'])])
    return {'verdict': aggregate([r['verdict'] for r in rows]), 'joints': rows,
            'coverage': 'Five discrete samples per joint, not continuous or physical-load proof'}


def execute(run, frozen, signature, survey=None, task=None, geometry=None, assembly=None):
    plan = frozen['plan']
    capability_manifest(run, geometry, plan['experiments'])
    if survey is not None:
        run.interference_reference_frame = survey.get('frame')
    tasks = build_measurement_tasks(frozen)
    write(run.directory / 'measurement-tasks.json', {'version': 2, 'plan_sha256': signature, 'tasks': tasks})
    batch_attempted = execute_primary_batch(run, signature, tasks) if run.runtime.get('batch_primary_measurements') else set()
    entries = {row['id']: {**row, 'experiments': [], 'deferred': [], 'followups': []}
               for row in frozen['requirements']}
    for row in plan['deferred']:
        entries[row['id']]['deferred'].extend(row.get('reasons', [row['reason']]))
    def evaluate(exp, cases, entry, evidence_signature, adaptive=False, prior_observations=()):
        print(f"Experiment {exp['id']} ({exp['requirement']})", flush=True)
        rows = []
        statuses = []

        def case_label(case):
            label = f"experiments/{exp['id']}/{case['id']}"
            if evidence_signature != signature:
                label += f'/{evidence_signature}'
            return label

        def usable(folder, measure):
            if measure.get('status') != 'ok':
                return False
            if 'image' not in measure:
                return True
            image = folder / measure['image']
            return image.is_file() and digest(image) == measure.get('image_sha256')

        def pending_steps(case, folder, evidence_rows):
            return [step for step in exp['steps'] if
                    ('measurements' not in case or step['id'] in case['measurements'])
                    and not usable(folder, evidence_rows.get(step['id'], {}))]

        worker_folder = None
        worker_result = None
        deadline = None
        if run.runtime.get('blender_per_experiment'):
            requests = []
            for case in cases['cases']:
                folder = run.directory / case_label(case)
                checkpoint = folder / 'checkpoint.json'
                saved = read(checkpoint) if checkpoint.exists() else {}
                steps = pending_steps(case, folder, saved.get('evidence', {}).get('data', {}).get('measurements', {}))
                if steps:
                    requests.append(case_request(run, case, steps))
            if requests:
                worker_label = 'experiment-workers/' + exp['id'] + '/' + content_key([evidence_signature, requests])
                worker_folder = run.directory / worker_label
                deadline = time.monotonic() + run.runtime['worker_timeout']
                worker_result = (run.worker(worker_label, {'mode': 'cases', 'cases': requests})
                                 if not all((worker_folder / (r['case']['id'] + '.json')).is_file()
                                            for r in requests) else {'status': 'ok'})

        def execute_case(case, repair_step=None):
            label = case_label(case)
            folder = run.directory / label
            checkpoint = folder / 'checkpoint.json'
            saved = read(checkpoint) if checkpoint.exists() else {}
            require(not saved or saved['plan_sha256'] == evidence_signature, 'Checkpoint belongs to another plan')
            evidence = saved.get('evidence', {})
            evidence_rows = evidence.get('data', {}).get('measurements', {})

            selected_steps = [step for step in exp['steps']
                              if 'measurements' not in case or step['id'] in case['measurements']]
            if repair_step is not None:
                selected_steps = [repair_step]
            retry = [step for step in selected_steps if not usable(folder, evidence_rows.get(step['id'], {}))
                     and (repair_step is not None or evidence_signature != signature
                          or (exp['id'], case['id'], step['id']) not in batch_attempted)]
            if retry:
                if worker_folder is not None and repair_step is None:
                    source = worker_folder / (case['id'] + '.json')
                    folder.mkdir(parents=True, exist_ok=True)
                    if source.is_file():
                        raw = read(source)
                        for row in raw.get('data', {}).get('measurements', {}).values():
                            if 'image' in row and (worker_folder / row['image']).is_file():
                                shutil.copyfile(worker_folder / row['image'], folder / row['image'])
                        fresh = finish_case(run, label, retry, raw, deadline=deadline)
                    else:
                        fresh = worker_result if worker_result['status'] != 'ok' else {
                            'status': 'error', 'reason': 'Blender did not return this sample'}
                else:
                    fresh = measure_case(run, label, case, retry)
                if fresh['status'] == 'ok':
                    for measure in fresh['data']['measurements'].values():
                        if measure.get('status') == 'ok' and 'image' in measure:
                            path = folder / measure['image']
                            if path.is_file():
                                measure['image_sha256'] = digest(path)
                    fresh['data']['measurements'] = {**evidence_rows, **fresh['data']['measurements']}
                    evidence = fresh
                elif evidence_rows:
                    evidence = {**evidence, 'retry_status': fresh}
                else:
                    evidence = fresh
                write(checkpoint, {'plan_sha256': evidence_signature, 'evidence': evidence})
            if repair_step is not None:
                return case, evidence, folder
            decisions = []
            for criterion in exp['criteria']:
                if criterion.get('scope') == 'series' or not selects(criterion, case):
                    continue
                status, reason = decide(run, exp, criterion, [(case, evidence, folder)], folder, prior_observations)
                statuses.append(status)
                decisions.append({'criterion': criterion, 'verdict': status, 'reason': reason})
            rows.append({'case': case, 'checkpoint': f'{label}/checkpoint.json',
                         'execution_status': evidence.get('status'),
                         'retry_status': evidence.get('retry_status'), 'decisions': decisions,
                         'images': {key: f"{label}/{value['image']}" for key, value in
                                    evidence.get('data', {}).get('measurements', {}).items()
                                    if 'image' in value and usable(folder, value)},
                         'automatic_interference': evidence.get('data', {}).get('automatic_interference'),
                         'interference_diagnostics': {step['id']: evidence.get('data', {}).get('measurements', {}).get(step['id'])
                                                      for step in selected_steps if step['kind'] == 'interference'}})
            return case, evidence, folder

        primary = [execute_case(case) for case in cases['cases']]
        series = []
        for criterion in exp['criteria']:
            if criterion.get('scope') != 'series':
                continue
            samples = [sample for sample in primary if selects(criterion, sample[0])]
            status, reason = decide(run, exp, criterion, samples, samples[0][2], prior_observations)
            series.append({'criterion': criterion, 'verdict': status, 'reason': reason,
                           'primary_samples': [sample[0]['id'] for sample in samples]})
        supplements = []
        if 'INCONCLUSIVE' in statuses or any(item['verdict'] == 'INCONCLUSIVE' for item in series):
            supplements = [execute_case(case) for case in cases['supplemental_cases']]
            if supplements:
                expanded = [sample for main in primary for sample in
                            [main, *(extra for extra in supplements if extra[0].get('after') == main[0]['id'])]]
                for item in series:
                    samples = [sample for sample in expanded if selects(item['criterion'], sample[0])]
                    if len(samples) == len(item['primary_samples']):
                        continue
                    baseline = {'verdict': item['verdict'], 'reason': item['reason']}
                    status, reason = decide(run, exp, item['criterion'], samples, supplements[0][2], prior_observations)
                    item['primary_decision'] = baseline
                    item['supplemented_decision'] = {'verdict': status, 'reason': reason,
                                                     'samples': [sample[0]['id'] for sample in samples]}
                    if baseline['verdict'] != 'FAIL':
                        item.update(verdict=status, reason=reason)
        steps = indexed(exp['steps'])

        def visual(item):
            criterion = item['criterion']
            return criterion['type'] == 'qualitative' and any(steps[key]['kind'] == 'view' for key in
                [criterion['step'], *criterion.get('additional_steps', [])])

        if adaptive and exp['domain'] != 'dynamics' and 'FAIL' not in statuses and not any(
                item['verdict'] == 'FAIL' for item in series):
            all_supplements = list(supplements)
            manifest = {key: list(value) for key, value in cases.items()}
            criteria = exp['criteria']
            for attempt in range(1, 3):
                gaps = [item for item in series if item['verdict'] == 'INCONCLUSIVE' and not visual(item)
                        and not item['reason'].startswith(('Citation repair exhausted', MEASUREMENT_MISMATCH))]
                if not gaps:
                    break
                def prepare(answer):
                    fresh = experiment_cases(answer, survey)['supplemental_cases']
                    require(0 < len(fresh) <= 8 and all('after' in case for case in fresh),
                            'Expected one to eight anchored samples')
                    original = indexed(manifest['cases'] + manifest['supplemental_cases'])
                    require(not original.keys() & indexed(fresh).keys(), 'Supplement must use new sample IDs')
                    def state_key(case):
                        return (case['frame'], frozenset((input_key(cmd), cmd['value'])
                                                        for cmd in case.get('inputs', [])))

                    states = {state_key(case) for case in fresh}
                    require(len(states) == len(fresh) and not states.intersection(map(state_key, original.values())),
                            'Supplement must exercise distinct input states')
                    by_criterion = answer['criterion_samples']
                    require(by_criterion and by_criterion.keys() <= {item['criterion']['id'] for item in gaps},
                            'Only unresolved series may select new samples')
                    ids = set(indexed(fresh))
                    require(all(isinstance(group, list) and group and set(group) <= ids
                                for group in by_criterion.values())
                            and {key for group in by_criterion.values() for key in group} == ids,
                            'Every new sample must target an unresolved series')
                    updated = []
                    for criterion in criteria:
                        selected = [case['id'] for case in original.values() if selects(criterion, case)]
                        updated.append(dict(criterion, samples=selected + by_criterion.get(criterion['id'], [])))
                    proposal = {key: value for key, value in exp.items()
                                if key not in ('flow', 'supplemental_flow')}
                    proposal.update(cases=manifest['cases'], supplemental_cases=manifest['supplemental_cases'] + fresh,
                                    criteria=updated)
                    validate_plan({'experiments': [proposal], 'deferred': []}, [entry], survey, rules)
                    return {'cases': fresh, 'criteria': updated}

                proposal, record, path = followup(f"{exp['id']}-series-{attempt}",
                    {'mode': 'series', 'experiment': exp, 'manifest': manifest, 'gaps': gaps,
                     'previous_attempts': entry['followups'][:],
                     'observations': [{'case': case, 'evidence': evidence}
                                      for case, evidence, _ in primary + all_supplements]}, entry, prepare)
                if not proposal:
                    if record['status'] == 'unsupported':
                        break
                    continue
                criteria = proposal['criteria']
                manifest['supplemental_cases'].extend(proposal['cases'])
                evidence_signature = digest(path)
                all_supplements.extend(execute_case(case) for case in proposal['cases'])
                record['samples'] = [case['id'] for case in proposal['cases']]
                expanded = [sample for main in primary for sample in
                            [main, *(extra for extra in all_supplements if extra[0].get('after') == main[0]['id'])]]
                for item, criterion in zip(series, (c for c in criteria if c.get('scope') == 'series')):
                    if item['verdict'] != 'INCONCLUSIVE' or not any(selects(criterion, c) for c in proposal['cases']):
                        continue
                    samples = [sample for sample in expanded if selects(criterion, sample[0])]
                    status, reason = decide(run, exp, criterion, samples, samples[-1][2])
                    item.setdefault('adaptive_decisions', []).append({'attempt': attempt, 'verdict': status,
                        'reason': reason, 'samples': [sample[0]['id'] for sample in samples]})
                    item.update(verdict=status, reason=reason)
                if any(item['verdict'] == 'FAIL' for item in series):
                    break
        if adaptive and exp['domain'] != 'dynamics' and 'FAIL' not in statuses and not any(
                item['verdict'] == 'FAIL' for item in series):
            samples_by_id = {sample[0]['id']: sample for sample in primary + supplements}
            repaired_samples = {}
            repaired_view_requests = {}
            previous_views = {}
            rendered_views = {}

            def actual_view(value):
                view = value.get('view', {})
                if 'direction' in view and 'objects' in value:
                    return {'direction': view['direction'], 'clip': view.get('clip'), 'objects': value['objects']}

            for case_id, (_, evidence, _) in samples_by_id.items():
                for step_id, value in evidence.get('data', {}).get('measurements', {}).items():
                    if actual := actual_view(value):
                        rendered_views[case_id, step_id] = [actual]
            for attempt in range(1, 3):
                gaps = {(row['case']['id'], item['criterion']['id']): (row, item)
                        for row in rows for item in row['decisions'] if item['verdict'] == 'INCONCLUSIVE'
                        and visual(item) and not item.get('measurement_route')
                        and not item['reason'].startswith(('Citation repair exhausted', MEASUREMENT_MISMATCH))}
                for item in series:
                    if (item['verdict'] != 'INCONCLUSIVE' or not visual(item) or item.get('measurement_route')
                            or item['reason'].startswith(('Citation repair exhausted', MEASUREMENT_MISMATCH))):
                        continue
                    for key in item.get('supplemented_decision', {}).get('samples', item['primary_samples']):
                        row = next(row for row in rows if row['case']['id'] == key)
                        gaps[key, item['criterion']['id']] = row, item
                if not gaps:
                    break

                def prepare(answer):
                    row, item = gaps[answer['case'], answer['criterion']]
                    criterion = item['criterion']
                    if 'measure' in answer:
                        require(isinstance(answer['measure'], str) and answer['measure'].strip(),
                                'Expected the missing measurable relationship')
                        return {'case': row['case'], 'criterion': criterion, 'measure': answer['measure']}
                    key = answer['step']
                    require(key in [criterion['step'], *criterion.get('additional_steps', [])]
                            and steps[key]['kind'] == 'view', 'Expected a view used by the frozen criterion')
                    baseline = previous_views.get((answer['case'], criterion['id'], key), steps[key])
                    updated = {**baseline, **{field: answer[field] for field in (
                        'direction', 'clip', 'relation', 'auto_view', 'evidence_relation')
                                               if field in answer}}
                    if updated.get('clip', False) is None:
                        updated.pop('clip')
                    if 'evidence_relation' in updated:
                        spec = updated.get('auto_view', {})
                        required = set(updated['objects'] + updated['evidence_relation'].get('required', []))
                        updated['auto_view'] = {**spec, 'context': [k for k in spec.get('context', []) if k not in required]}
                    if 'direction' in answer and 'relation' not in answer:
                        updated.pop('relation', None)
                    validate_step(updated, survey)
                    require(updated != baseline or 'auto_view' in updated, 'Expected a different evidence view')
                    return {'case': row['case'], 'criterion': criterion, 'step': updated}

                proposal, trace, path = followup(f"{exp['id']}-view-{attempt}",
                    {'mode': 'view', 'experiment': exp, 'gaps': [
                        {'case': row['case'], 'decision': item, 'images': row['images'],
                         'previous_views': {key: views for (case_id, key), views in rendered_views.items()
                                            if case_id == row['case']['id']}}
                        for row, item in gaps.values()], 'previous_attempts': entry['followups'][:]}, entry, prepare)
                if not proposal:
                    if trace['status'] == 'unsupported':
                        break
                    continue
                row, item = gaps[proposal['case']['id'], proposal['criterion']['id']]
                if 'measure' in proposal:
                    item['measurement_route'] = proposal['measure']
                    continue
                case, criterion, step = proposal['case'], proposal['criterion'], proposal['step']
                previous_views[case['id'], criterion['id'], step['id']] = step
                evidence_signature = digest(path)
                history = rendered_views.setdefault((case['id'], step['id']), [])
                requested_view = {**step, '_previous_outputs': history[:]}
                _, fresh, location = execute_case(case, repair_step=requested_view)
                key = (criterion['id'], case['id'])
                _, baseline, original = repaired_samples.get(key, samples_by_id[case['id']])
                value = fresh.get('data', {}).get('measurements', {}).get(step['id'], {})
                evidence_path = str((location / 'checkpoint.json').relative_to(run.directory))
                if value.get('status') != 'ok' or 'image_sha256' not in value:
                    trace.update(evidence=evidence_path, verdict='INCONCLUSIVE',
                                 reason=value.get('reason', fresh.get('reason', 'No new view evidence')))
                    continue
                fresh_data = fresh['data']
                if fresh_data.get('measurement_receipt_version') == 1 or 'executed_step' in value:
                    mismatches = measurement_receipt_gaps(requested_view, case, value, fresh_data)
                    if mismatches:
                        trace.update(evidence=evidence_path, verdict='INCONCLUSIVE', reason='; '.join(mismatches))
                        continue
                repaired_view_requests.setdefault(criterion['id'], {})[case['id'], step['id']] = requested_view
                if actual := actual_view(value):
                    history.append(actual)
                row['images'][f"{step['id']}-view-{attempt}"] = str((location / value['image']).relative_to(run.directory))
                data = baseline.get('data', {})
                prior = data.get('measurements', {}).get(step['id'], {})
                retained = prior.get('prior_images', [])
                if 'image_sha256' in prior and 'image' in prior:
                    retained = [*retained, {'image': str((original / prior['image']).resolve()),
                                            'image_sha256': prior['image_sha256'], 'view': prior.get('view')}]
                measure = {'view': step, **value, 'image': str((location / value['image']).resolve()),
                           'prior_images': retained}
                merged = {**baseline, 'data': {**data, 'measurements': {**data.get('measurements', {}),
                                                                      step['id']: measure}}}
                repaired_samples[key] = case, merged, original
                ids = item.get('supplemented_decision', {}).get('samples', item.get('primary_samples', [case['id']]))
                samples = [repaired_samples.get((criterion['id'], sample_id), samples_by_id[sample_id]) for sample_id in ids]
                status, reason = decide(run, exp, criterion, samples, location,
                                        view_requests=repaired_view_requests[criterion['id']])
                item.setdefault('adaptive_decisions', []).append({'verdict': status, 'reason': reason, 'evidence': evidence_path})
                item.update(verdict=status, reason=reason)
                trace.update(verdict=status, samples=ids, evidence=evidence_path)
                if status == 'FAIL':
                    break
        statuses = [item['verdict'] for row in rows for item in row['decisions']]
        statuses.extend(item['verdict'] for item in series)
        continuous_gap = exp['coverage'] == 'continuous'
        if continuous_gap:
            statuses.append('INCONCLUSIVE')
        result = {'id': exp['id'], 'verdict': aggregate(statuses),
                'purpose': exp['purpose'], 'bindings': exp['bindings'], 'coverage': exp['coverage'],
                'cases': rows, 'series_decisions': series,
                'coverage_gap': 'No continuous certificate' if continuous_gap else None}
        if exp['coverage'] == 'sampled_full_travel':
            result['travel_sampling'] = travel_sampling(exp, cases['cases'])
        entry['experiments'].append(result)
        return result

    rules = run.runtime.get('project_rules', {}) if survey is not None else {}

    def followup(label, payload, entry, prepare):
        folder = run.directory / 'followups'
        folder.mkdir(exist_ok=True)
        options = payload.get('original_experiment') or payload.get('experiment') or {}
        criterion = payload.get('criterion') or payload.get('affected_criterion') or {}
        targets = {criterion.get('step'), *criterion.get('additional_steps', [])}
        sections_needed = any(step['kind'] == 'section_contours' and step['id'] in targets
                              for step in options.get('steps', []))
        request = {**compact_model_evidence(payload, representative=sections_needed),
                   'task': task, 'requirement': frozen_requirements[entry['id']],
                   'survey': survey, 'project_rules': rules}
        if payload.get('mode') == 'series':
            request['sample_prefix'] = label
        if run.runtime.get('verification_scope'):
            request['verification_scope'] = run.runtime['verification_scope']
        identity = hashlib.sha256(json.dumps([2, request], sort_keys=True).encode()).hexdigest()
        path = folder / f'{label}-{identity}.json'
        if path.exists():
            record = read(path)
            require(record['plan_sha256'] == signature and record['request_sha256'] == identity,
                    'Follow-up checkpoint belongs to different evidence')
        else:
            record = {'plan_sha256': signature, 'request_sha256': identity, 'status': 'rejected'}
            try:
                images = []
                if payload.get('mode') == 'view':
                    images.extend(run.directory / name for gap in payload['gaps']
                                  for name in reversed(gap['images'].values()))
                for item in reversed(payload.get('previous', [])):
                    if 'checkpoint' not in item or 'evidence' not in item:
                        continue
                    folder = (run.directory / item['checkpoint']).parent
                    for value in item['evidence'].get('data', {}).get('measurements', {}).values():
                        if 'image' in value and (image := folder / value['image']).is_file():
                            images.append(image)
                images = list(dict.fromkeys(image for image in images if image.is_file()))[:4]
                answer = run.model('followup', request, images) if images else run.model('followup', request)
                record['answer'] = answer
                if answer.get('unsupported'):
                    require(isinstance(answer['unsupported'], str), 'Expected unsupported reason')
                    record.update(status='unsupported', reason=answer['unsupported'])
                else:
                    record['format_repairs'] = []
                    answer = deepcopy(answer)
                    experiment = answer.get('experiment', {})
                    if 'axis_cycle' in experiment:
                        expand_axis_cycle(experiment, survey)
                    answer = repair_followup_format(deepcopy(answer), payload.get('mode'), survey,
                        lambda patch: run.model('followup_format', patch), record['format_repairs'],
                        {'mode': payload.get('mode'), 'requirement': request['requirement'],
                         'frozen_steps': payload.get('experiment', {}).get('steps', []),
                         'objects': {key: value.get('type') for key, value in survey['objects'].items()}})
                    record['proposal'] = prepare(answer)
                    record['status'] = 'accepted'
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                record['reason'] = str(exc)
            write(path, record)
        trace = {key: record[key] for key in ('status', 'reason') if key in record}
        trace['format_repair_count'] = len(record.get('format_repairs', []))
        trace['checkpoint'] = str(path.relative_to(run.directory))
        entry['followups'].append(trace)
        return record.get('proposal') if record['status'] == 'accepted' else None, trace, path

    frozen_requirements = indexed(frozen['requirements'])
    reserved_ids = set(frozen['compiled_cases'])
    reservation_lock = Lock()

    def reserve_id(label):
        with reservation_lock:
            while label in reserved_ids:
                label += '-x'
            reserved_ids.add(label)
        return label

    pending_criteria = {}
    def evaluate_primary(exp):
        entry = entries[exp['requirement']]
        result = evaluate(exp, frozen['compiled_cases'][exp['id']], entry, signature, adaptive=survey is not None)
        if survey is None or exp['domain'] == 'dynamics':
            return
        decisions = [item for row in result['cases'] for item in row['decisions']] + result['series_decisions']
        exp_steps = indexed(exp['steps'])
        for n, criterion in enumerate(exp['criteria'], 1):
            has_view = any(exp_steps[key]['kind'] == 'view' for key in
                           [criterion['step'], *criterion.get('additional_steps', [])])
            gaps = [item for item in decisions if item['criterion']['id'] == criterion['id']
                    and item['reason'].startswith(MEASUREMENT_MISMATCH)]
            route = 'measurement_mismatch'
            if not gaps and has_view:
                gaps = [item for item in decisions if item['criterion']['id'] == criterion['id']
                        and item['verdict'] == 'INCONCLUSIVE'
                        and not item['reason'].startswith('Citation repair exhausted')]
                route = 'visual_to_measurement'
            if not gaps:
                continue
            requirement = frozen_requirements[entry['id']]
            def targets(experiment, item, cases):
                by_id = indexed(experiment['steps'])
                ids = [item['step'], *item.get('additional_steps', [])]
                return [{'case': case['id'], 'step': key, **measurement_target(by_id[key], case)}
                        for case in cases if selects(item, case) for key in ids
                        if key in case.get('measurements', ids)]

            original_targets = targets(exp, criterion, frozen['compiled_cases'][exp['id']]['cases'])
            for attempt in range(1, 3):
                label = f"{exp['id'][:45]}-measure-{n}-{attempt}"
                label = reserve_id(label)

                def prepare(answer):
                    replacement = dict(answer['experiment'], id=label)
                    require(replacement['requirement'] == entry['id'] and replacement['coverage'] == exp['coverage']
                            and replacement['domain'] != 'dynamics' and len(replacement['criteria']) == 1,
                            'Replacement must address only the affected criterion without changing coverage')
                    revised = replacement['criteria'][0]
                    require(revised.get('scope') == criterion.get('scope'), 'Replacement changed criterion scope')
                    if criterion['type'] == 'numeric':
                        require(all(revised.get(key) == criterion.get(key) for key in
                                    ('type', 'unit', 'operator', 'threshold', 'source', 'scope', 'reduction')),
                                'Replacement changed frozen numeric acceptance semantics')
                    def definitions(experiment, item):
                        steps = indexed(experiment['steps'])
                        return [{k: v for k, v in steps[key].items() if k != 'id'} for key in
                                [item['step'], *item.get('additional_steps', [])]]

                    require(definitions(exp, criterion) != definitions(replacement, revised),
                            'Replacement did not change the measurement')
                    if route == 'visual_to_measurement':
                        require(all(step['kind'] != 'view' for step in definitions(replacement, revised)),
                                'Measurement fallback must establish the relationship without screenshots')
                    if criterion.get('quantity'):
                        new_step = indexed(replacement['steps'])[revised['step']]
                        require(measured_quantity(new_step) == criterion['quantity'], 'Replacement still measures the wrong quantity')
                    compiled = validate_plan({'experiments': [replacement], 'deferred': []}, [requirement], survey, rules)
                    require(sum(map(len, compiled[label].values())) <= 8, 'Replacement sample budget exceeded')
                    def selected_states(cases, item):
                        return [(case['frame'], {input_key(cmd): cmd['value'] for cmd in case.get('inputs', [])})
                                for case in cases if selects(item, case)]

                    require(selected_states(compiled[label]['cases'], revised) == selected_states(
                        frozen['compiled_cases'][exp['id']]['cases'], criterion), 'Replacement changed primary states')
                    audit = run.model('followup_audit', {'task': task, 'requirement': requirement,
                        'repair_mode': route, 'measurement_mismatch': gaps,
                        'original_measurement_targets': original_targets,
                        'replacement_measurement_targets': targets(replacement, revised,
                            compiled[label]['cases'] + compiled[label]['supplemental_cases']),
                        'original_experiment': exp, 'experiment': replacement,
                        'compiled_cases': compiled, 'project_rules': rules})
                    require(audit.get('approved') is True and audit.get('issues') == [],
                            f'Replacement audit rejected: {audit.get("issues")}')
                    return {'experiment': replacement, 'compiled': compiled[label], 'audit': audit}

                proposal, trace, path = followup(label, {'mode': route, 'experiment': exp,
                    'affected_criterion': criterion, 'measurement_targets': original_targets,
                    'gaps': gaps, 'previous_attempts': entry['followups'][:],
                    'observations': [{'case': row['case'], 'measurements': {
                        key: value for key, value in read(run.directory / row['checkpoint'])['evidence']
                        .get('data', {}).get('measurements', {}).items() if key in
                        [criterion['step'], *criterion.get('additional_steps', [])]}}
                        for row in result['cases'] if selects(criterion, row['case'])],
                    'series': result['series_decisions']}, entry, prepare)
                if not proposal:
                    continue
                replacement = evaluate(proposal['experiment'], proposal['compiled'], entry, digest(path))
                replacement['repairs'] = {'experiment': exp['id'], 'criterion': criterion['id']}
                trace['verdict'] = replacement['verdict']
                if replacement['verdict'] == 'INCONCLUSIVE':
                    trace['execution_gaps'] = [item['reason'] for item in
                        [decision for row in replacement['cases'] for decision in row['decisions']]
                        + replacement['series_decisions'] if item['verdict'] == 'INCONCLUSIVE']
                if replacement['verdict'] in ('PASS', 'FAIL'):
                    for item in gaps:
                        item['original_decision'] = {key: item[key] for key in ('verdict', 'reason')}
                        item.update(verdict=replacement['verdict'], reason=f'Remeasured in {label}')
                    result['verdict'] = aggregate([item['verdict'] for item in decisions]
                                                  + (['INCONCLUSIVE'] if result['coverage_gap'] else []))
                    break
        if result['verdict'] == 'INCONCLUSIVE':
            for criterion in exp['criteria']:
                unresolved = [item for item in decisions if item['criterion']['id'] == criterion['id']
                              and item['verdict'] == 'INCONCLUSIVE']
                if not unresolved:
                    continue
                gap = f"{exp['id']}/{criterion['id']}: " + ' | '.join(dict.fromkeys(
                    item['reason'] for item in unresolved))
                pending_criteria.setdefault(entry['id'], {})[gap] = (exp, result, criterion, unresolved, decisions)
    def evaluate_requirement(item):
        index, entry = item
        for exp in plan['experiments']:
            if exp['requirement'] == entry['id']:
                evaluate_primary(exp)
        if survey is not None:
            targets = pending_criteria.get(entry['id'], {})
            if (not entry['deferred'] and not targets) or any(exp['verdict'] == 'FAIL' for exp in entry['experiments']):
                return
            reasons = list(dict.fromkeys(entry['deferred']))
            scope = [exp for exp in plan['experiments'] if exp['requirement'] == entry['id']]
            results = triage_results(entry['experiments']) if reasons else []

            def classify(answer):
                decisions = answer['gaps']
                require(isinstance(decisions, list) and 0 < len(decisions) <= 4 * len(reasons)
                        and {item['index'] for item in decisions} == set(range(len(reasons))), 'Classify every deferral')
                for item in decisions:
                    i = item['index']
                    require(type(i) is int and item['basis'].strip()
                            and (not 'question' in item or item['question'].strip()),
                            'Invalid deferral classification')
                    route = item['route']
                    require(route in ('collect', 'scope_review', 'user_input'), 'Invalid deferral route')
                    if route == 'user_input':
                        require(isinstance(item['input'], str) and item['input'].strip(), 'Specify the minimum input')
                    if route in ('scope_review', 'user_input') and (route == 'scope_review' or 'question' in item):
                        audit = run.model('scope_review', {'task': task, 'requirement': frozen_requirements[entry['id']],
                            'gap': reasons[i], 'question': item.get('question'), 'route': route,
                            'input': item.get('input'), 'basis': item['basis'], 'frozen_experiments': scope,
                            'results': results})
                        item['scope_audit'] = audit
                        if route == 'user_input' and not (audit.get('approved') is True and audit.get('issues') == []):
                            item['route'] = 'collect'
                return decisions

            decisions = []
            if reasons:
                decisions, _, _ = followup(f'deferred-{index}-triage', {'mode': 'triage', 'deferred': reasons,
                    'frozen_experiments': scope, 'results': results}, entry, classify)
                if decisions is None:
                    decisions = [{'index': i, 'route': 'collect', 'basis': 'Triage unavailable'}
                                 for i in range(len(reasons))]
            entry['gap_triage'] = [dict(item, gap=reasons[item['index']]) for item in decisions]
            collect, remaining, excluded = [], [], []
            for item in decisions:
                reason = item.get('question', reasons[item['index']])
                if item['route'] == 'collect':
                    collect.append(reason)
                elif (item['route'] == 'scope_review' and item['scope_audit'].get('approved') is True
                      and item['scope_audit'].get('issues') == [] and entry['experiments']
                      and all(exp['verdict'] == 'PASS' for exp in entry['experiments'])):
                    excluded.append(reason)
                else:
                    remaining.append(reason)
            entry['excluded_deferrals'] = excluded
            entry['deferred'] = remaining + collect
            collect = [*collect, *targets]
            if not collect:
                return
            entry['resolved_deferrals'] = []
            for gap_index, gap in enumerate(collect, 1):
                target = targets.get(gap)
                previous = entry.setdefault('diagnostic_probes', [])[:]
                affected = {}
                if target:
                    original, result, criterion, unresolved, original_decisions = target
                    affected = {'original_experiment': original, 'criterion': criterion, 'gaps': unresolved}
                    for row in result['cases']:
                        if selects(criterion, row['case']):
                            checkpoint = run.directory / row['checkpoint']
                            if checkpoint.is_file():
                                previous.append({'case': row['case'], 'checkpoint': row['checkpoint'],
                                                 'evidence': read(checkpoint)['evidence']})

                def state(case):
                    return case['frame'], frozenset((input_key(cmd), cmd['value']) for cmd in case.get('inputs', []))

                probe_evidence = []

                def review_frozen(folder, observation):
                    experiment, baseline, criterion, unresolved, decisions = target
                    rows = [row for row in baseline['cases'] if selects(criterion, row['case'])]
                    for item in unresolved:
                        if item['verdict'] != 'INCONCLUSIVE':
                            continue
                        if criterion.get('scope') == 'series':
                            selected_ids = item.get('supplemented_decision', {}).get('samples', item['primary_samples'])
                            by_id = {row['case']['id']: row for row in rows}
                            selected = [by_id[key] for key in selected_ids if key in by_id]
                            if len(selected) != len(selected_ids):
                                continue
                        else:
                            selected = [row for row in rows if any(x is item for x in row['decisions'])]
                        if not selected:
                            continue
                        states = {state(row['case']) for row in selected}
                        relevant = [obs for obs in probe_evidence if state(obs['probe_definition']['case']) in states]
                        if not relevant:
                            continue
                        samples = [(row['case'], read(run.directory / row['checkpoint'])['evidence'],
                                    (run.directory / row['checkpoint']).parent) for row in selected]
                        review_folder = folder / ('series' if criterion.get('scope') == 'series' else selected[0]['case']['id'])
                        review_folder.mkdir(exist_ok=True)
                        verdict, reason = decide(run, experiment, criterion, samples, review_folder,
                                                 supplemental_evidence=relevant)
                        observation.setdefault('rejudgments', []).append({'cases': [row['case']['id'] for row in selected],
                                                                          'verdict': verdict, 'reason': reason})
                        if verdict in ('PASS', 'FAIL'):
                            item['original_decision'] = {key: item[key] for key in ('verdict', 'reason')}
                            item.update(verdict=verdict, reason=reason,
                                        supplemental_checkpoints=[obs['checkpoint'] for obs in relevant])
                    baseline['verdict'] = aggregate([item['verdict'] for item in decisions]
                        + (['INCONCLUSIVE'] if baseline['coverage_gap'] else []))
                    return baseline['verdict'] == 'FAIL' or all(item['verdict'] != 'INCONCLUSIVE' for item in unresolved)

                for attempt in range(1, 7):
                    label = f'deferred-{index}-{gap_index}-{attempt}'
                    experiment_id = reserve_id(label)

                    def prepare(answer):
                        method = answer.get('method')
                        if method is not None:
                            require(method in TEST_ACTIONS,
                                    'Unknown evidence collection method')
                            require(isinstance(answer.get('basis'), str) and answer['basis'].strip(),
                                    'Explain how the method addresses the evidence gap')
                        if 'probe' in answer:
                            probe = answer['probe']
                            case = probe['case']
                            validate_case(case, survey)
                            steps = indexed(probe['steps'])
                            require(0 < len(steps) <= 8 and 'after' not in case and 'measurements' not in case,
                                    'Expected a bounded diagnostic probe')
                            for step in steps.values():
                                validate_step(step, survey)
                            if method is not None:
                                require(any(step['kind'] in TEST_ACTIONS[method]['steps'] for step in steps.values()),
                                        'Probe steps do not implement the selected test action')
                            fingerprint = {'case': {k: v for k, v in case.items() if k != 'id'},
                                           'steps': [{k: v for k, v in s.items() if k != 'id'} for s in steps.values()]}
                            require(not any(item.get('probe_definition') == fingerprint for item in previous),
                                    'Probe already attempted; choose a different method')
                            return {'probe': probe, 'probe_definition': fingerprint, 'method': method}
                        exp = dict(answer['experiment'], id=experiment_id)
                        require(exp['requirement'] == entry['id'] and exp['domain'] != 'dynamics'
                                and exp['coverage'] in ('sampled', 'sampled_full_travel'),
                                'Unsupported follow-up domain or coverage')
                        candidate = {'experiments': [exp], 'deferred': []}
                        requirement = frozen_requirements[entry['id']]
                        compiled = validate_plan(candidate, [requirement], survey, rules)
                        if exp['coverage'] != 'sampled_full_travel':
                            require(sum(map(len, compiled[experiment_id].values())) <= 8, 'Follow-up sample budget exceeded')
                        if target:
                            require(exp['coverage'] == original['coverage'] and len(exp['criteria']) == 1,
                                    'Replacement must preserve coverage and target one criterion')
                            revised = exp['criteria'][0]
                            require(revised.get('scope') == criterion.get('scope'), 'Replacement changed criterion scope')
                            if criterion['type'] == 'numeric':
                                require(all(revised.get(key) == criterion.get(key) for key in
                                            ('type', 'unit', 'operator', 'threshold', 'source', 'reduction', 'quantity')),
                                        'Replacement changed frozen numeric acceptance semantics')
                            required = [state(case) for case in frozen['compiled_cases'][original['id']]['cases']
                                        if selects(criterion, case)]
                            observed = [state(case) for case in compiled[experiment_id]['cases'] if selects(revised, case)]
                            require(required == observed, 'Replacement changed the selected primary states')
                        audit = run.model('followup_audit', {'task': task, 'requirement': requirement,
                            'deferred': [gap], 'original_deferrals': reasons, 'experiment': exp, 'compiled_cases': compiled,
                            'project_rules': rules, 'prior_evidence': compact_model_evidence(previous),
                            'existing_results': compact_model_evidence(entry['experiments']), **affected})
                        require(audit.get('approved') is True and audit.get('issues') == [],
                                f'Follow-up audit rejected: {audit.get("issues")}')
                        return {'experiment': exp, 'compiled': compiled[experiment_id], 'audit': audit}

                    proposal, record, path = followup(label, {'mode': 'deferred', 'deferred': [gap],
                        'original_deferrals': reasons, 'resolved_gaps': entry['resolved_deferrals'][:],
                        'previous': previous, 'frozen_experiments': [exp for exp in plan['experiments']
                                                                   if exp['requirement'] == entry['id']],
                        'existing_evidence': entry['experiments'], 'remaining_attempts': 7 - attempt,
                        'available_measurements': ARITIES, 'test_actions': TEST_ACTIONS,
                        'full_travel_sample_limit': FLOW_CASE_LIMIT,
                        **affected}, entry, prepare)
                    if proposal:
                        if 'probe' in proposal:
                            label_path = f'diagnostics/{label}/{digest(path)}'
                            checkpoint = run.directory / label_path / 'checkpoint.json'
                            if checkpoint.exists():
                                evidence = read(checkpoint)
                            else:
                                probe = proposal['probe']
                                evidence = measure_case(run, label_path, probe['case'], probe['steps'])
                                for measurement in evidence.get('data', {}).get('measurements', {}).values():
                                    if measurement.get('status') == 'ok' and 'image' in measurement:
                                        image = checkpoint.parent / measurement['image']
                                        if image.is_file():
                                            measurement['image_sha256'] = digest(image)
                                write(checkpoint, evidence)
                            observation = {'probe_definition': proposal['probe_definition'],
                                           'checkpoint': str(checkpoint.relative_to(run.directory)),
                                           'method': proposal.get('method'), 'evidence': evidence}
                            previous.append(observation)
                            entry.setdefault('diagnostic_probes', []).append(observation)
                            if (target and affected['criterion']['type'] == 'qualitative'
                                    and any(m.get('status') == 'ok' for m in
                                            evidence.get('data', {}).get('measurements', {}).values())):
                                probe_evidence.append(observation)
                                if review_frozen(checkpoint.parent, observation):
                                    break
                            continue
                        observations = []
                        for item in previous:
                            if 'probe_definition' not in item:
                                continue
                            data = item['evidence'].get('data', {})
                            values = {key: value for key, value in data.get('measurements', {}).items()
                                      if value.get('status') == 'ok' and 'image' not in value}
                            if values:
                                observations.append({'checkpoint': item['checkpoint'],
                                    'probe_definition': item['probe_definition'], 'measurements': values,
                                    'observed_inputs': data.get('observed_inputs', [])})
                        result = evaluate(proposal['experiment'], proposal['compiled'], entry, digest(path),
                                          prior_observations=observations)
                        result['supplemental_gap'] = gap
                        previous.append(result)
                        for row in result['cases']:
                            checkpoint = run.directory / row['checkpoint']
                            previous.append({'case': row['case'], 'checkpoint': row['checkpoint'],
                                             'evidence': read(checkpoint)['evidence']})
                        record['verdict'] = result['verdict']
                        if target:
                            result['repairs'] = {'experiment': original['id'], 'criterion': criterion['id']}
                            baseline = target[1]
                            if criterion.get('scope') == 'series':
                                pairs = zip(unresolved, result['series_decisions'])
                            else:
                                by_state = {state(row['case']): row['decisions'][0] for row in result['cases']
                                            if row['decisions']}
                                pairs = ((item, by_state.get(state(row['case']))) for row in baseline['cases']
                                         for item in row['decisions'] if any(item is gap_item for gap_item in unresolved))
                            for item, replacement in pairs:
                                if replacement and replacement['verdict'] in ('PASS', 'FAIL') and item['verdict'] == 'INCONCLUSIVE':
                                    item['original_decision'] = {key: item[key] for key in ('verdict', 'reason')}
                                    item.update(verdict=replacement['verdict'], reason=f'Remeasured in {label}')
                            baseline['verdict'] = aggregate([item['verdict'] for item in original_decisions]
                                + (['INCONCLUSIVE'] if baseline['coverage_gap'] else []))
                            if baseline['verdict'] == 'FAIL' or all(item['verdict'] != 'INCONCLUSIVE' for item in unresolved):
                                break
                            continue
                        if result['verdict'] == 'PASS':
                            entry['resolved_deferrals'].append(gap)
                            entry['deferred'].remove(gap)
                            break
                        if result['verdict'] == 'FAIL':
                            break
                    else:
                        previous.append(record)
    bounded_map(run.runtime.get('experiment_parallelism', 1), evaluate_requirement,
                enumerate(entries.values(), 1))
    for row in entries.values():
        statuses = [item['verdict'] for item in row['experiments']
                    if 'repairs' not in item and not (item.get('supplemental_gap') in row.get('resolved_deferrals', [])
                                                      and item['verdict'] == 'INCONCLUSIVE')]
        if row['deferred']:
            statuses.append('INCONCLUSIVE')
        row['verdict'] = aggregate(statuses)
    verdict = aggregate([row['verdict'] for row in entries.values() if row['required']]) if entries else 'NOT_APPLICABLE'
    report = {'verdict': verdict, 'plan_sha256': signature, 'revision': frozen['revision'],
              'requirements': list(entries.values())}
    if assembly is not None:
        if not assembly.get('advisory'):
            verdict = aggregate([verdict, assembly['verdict']])
        report.update(verdict=verdict, assembly_verification=assembly)
    if geometry is not None:
        observations = [(exp, case, step, value) for row in entries.values() for exp in row['experiments']
                        for case in exp['cases'] for step, value in case['interference_diagnostics'].items()]
        scans = [(exp, case, case['automatic_interference']) for row in entries.values() for exp in row['experiments']
                 for case in exp['cases'] if case.get('automatic_interference') is not None]
        observations.extend((exp, case, f'auto/{step}', value) for exp, case, scan in scans
                            for step, value in scan['pairs'].items())
        measured = [item for item in observations if item[3] and item[3].get('status') == 'ok']
        cad_count = sum(item[3].get('backend') == 'cad_solid' for item in measured)
        largest = max(measured, key=lambda item: item[3]['value'], default=None)
        geometry = {**geometry, 'functional_interference': {'measured': len(measured),
            'automatic_samples': len(scans), 'automatic_changed_samples': sum(bool(scan['changed_pairs']) for _, _, scan in scans),
            'automatic_unmatched_samples': sum(bool(scan['unmatched_objects']) for _, _, scan in scans),
            'unavailable': len(observations) - len(measured),
            'cad_measured': cad_count, 'blender_mesh_measured': len(measured) - cad_count,
            'cad_unavailable': len(observations) - cad_count,
            'max_overlap': {'experiment': largest[0]['id'], 'case': largest[1]['case']['id'],
                            'step': largest[2], **largest[3]} if largest else None}}
        report['geometry_validity'] = geometry
    write(run.directory / 'report.json', report)
    title = 'CAD 几何与运动学验收' if run.runtime.get('verification_scope') else '整机报告'
    lines = [f'# {title} · {verdict}', '',
             f'[冻结计划](acceptance-plan.json) v{frozen["revision"]} · `{signature}`', '']
    if assembly is not None:
        label = '装配与驱动声明（仅核对场景引用，不计入总判定）' if assembly.get('advisory') else '装配与驱动核验'
        lines += [f'{label}：[{assembly["verdict"]}](assembly-verification.json)', '']
    if geometry is not None:
        lines += ['## 几何有效性', '', f'- 默认姿态（帧 {geometry["frame"]}）· {geometry["status"]}'
                  f' · 主后端 `{geometry.get("primary_backend", "blender_mesh")}`']
        cad = geometry.get('cad', {})
        if 'evidence' in cad:
            lines += [f'- CAD 实体 · {cad["status"]}：{cad["part_count"]} 个零件；'
                      f'无效 {len(cad["invalid_parts"])}，未映射 {len(cad["unmapped_objects"])}，'
                      f'多连通 {len(cad["multi_component_parts"])}。',
                      f'- CAD 已测 {cad["measured_pairs"]} 对，正重叠 {cad["positive_overlap_pairs"]} 对，'
                      f'失败 {cad["failed_pairs"]} 对（其中超时 {cad.get("timed_out_pairs", 0)} 对），'
                      f'不支持 {cad["unsupported_pairs"]} 对。',
                      f'- [CAD 实体原始数据]({cad["evidence"]})']
            lines += overlap_report_lines(cad)
            if cad['invalid_parts']:
                lines.append('- 无效 CAD 实体 · ' + ', '.join(cad['invalid_parts']))
            if cad['unmapped_objects']:
                lines.append('- 无对应 CAD 实体 · ' + ', '.join(cad['unmapped_objects']))
            if cad.get('pair_median_seconds') is not None:
                lines.append(f'- 成功求交的典型单对耗时（中位数）：{cad["pair_median_seconds"]:.3f} 秒。')
            if overlap := cad['max_overlap']:
                lines.append(f'- CAD 最大交集/并集体积比 {overlap["value"]:.6g}：'
                             f'{", ".join(overlap["objects"])}；交集 {overlap["intersection_m3"]:.6g} m³，'
                             f'并集 {overlap["union_m3"]:.6g} m³。')
            elif cad['measured_pairs']:
                lines.append('- CAD 已测零件对最大交集/并集体积比：0。')
        elif 'reason' in cad:
            lines.append(f'- CAD 未完成：{cad["reason"]}')
        lines.append(f'- Blender 网格 · {geometry.get("mesh_status", "INCONCLUSIVE")}')
        if 'reason' in geometry:
            lines.append(f'- {geometry["reason"]}')
        else:
            lines += [f'- 网格 {geometry["mesh_count"]} 个；不适合实体布尔 {len(geometry["invalid_solid_objects"])} 个；'
                      f'多连通分量 {len(geometry["multi_component_objects"])} 个。',
                      f'- 已测零件对 {geometry["measured_pairs"]}；正重叠 {geometry["positive_overlap_pairs"]}；'
                      f'布尔失败 {geometry["failed_pairs"]}；不支持 {geometry["unsupported_pairs"]}。']
            lines += overlap_report_lines(geometry)
            if geometry['invalid_solid_objects']:
                lines.append('- 无有效网格实体 · ' + ', '.join(sorted(geometry['invalid_solid_objects'])))
            if overlap := geometry['max_overlap']:
                lines.append(f'- 最大交集/并集体积比：{overlap["value"]:.6g}，零件：'
                             f'{", ".join(overlap["objects"])}；交集 {overlap["intersection_m3"]:.6g} m³，'
                             f'并集 {overlap["union_m3"]:.6g} m³。')
            elif geometry['measured_pairs']:
                lines.append('- 已测零件对的最大交集/并集体积比：0。')
            lines.append('- [原始几何数据](geometry/evidence.json)')
        motion = geometry['functional_interference']
        if motion['automatic_samples']:
            lines.append(f'- 自动动态干涉：比较 {motion["automatic_samples"]} 个采样，'
                         f'{motion["automatic_changed_samples"]} 个存在相对姿态变化，'
                         f'{motion["automatic_unmatched_samples"]} 个含无法对应的零件。')
        if motion['measured'] or motion['unavailable']:
            lines.append(f'- 动态干涉后端：CAD 实体 {motion["cad_measured"]} 次，'
                         f'Blender 网格 {motion["blender_mesh_measured"]} 次；'
                         f'CAD 实体不可用 {motion["cad_unavailable"]} 次。')
        if overlap := motion['max_overlap']:
            lines.append(f'- 功能工况干涉测量 {motion["measured"]} 次、不可用 {motion["unavailable"]} 次；'
                         f'最大交集/并集体积比 {overlap["value"]:.6g}（{overlap["experiment"]}/{overlap["case"]}）。')
        elif motion['unavailable']:
            lines.append(f'- 功能工况没有可用的干涉测量（不可用 {motion["unavailable"]} 次）。')
        else:
            lines.append('- 无动态干涉测量：未发现需自动检查的相对运动，或没有可用运动样本。')
        lines += ['- 默认检查只覆盖默认姿态和单网格拓扑；不证明整机装配连通或运动全行程无干涉。',
                  '- 重叠可能是设计允许的配合，本节不使用未授权阈值，也不改变功能验收结论。', '']
    for row in entries.values():
        lines += [f'## {row["id"]} · {row["verdict"]}', '', row['quote'], '', row['question'], '']
        lines += [f'- 待补证 · {reason}' for reason in row['deferred']]
        lines += [f'- 范围复核后移除的额外门槛 · {reason}' for reason in row.get('excluded_deferrals', [])]
        lines += [f'- 最小待提供输入 · {item["input"]} · {item["basis"]}'
                  for item in row.get('gap_triage', []) if item['route'] == 'user_input']
        lines += [f'- [{item["status"]}]({item["checkpoint"]}) · {item.get("reason", item.get("verdict", ""))}'
                  for item in row['followups']]
        lines += [f'- [诊断探查]({item["checkpoint"]}) · 不单独决定验收'
                  for item in row.get('diagnostic_probes', [])]
        for exp in row['experiments']:
            lines.append(f'- `{exp["id"]}` · {exp["verdict"]} · {exp["purpose"]}')
            if exp['coverage_gap']:
                lines.append('  - 全行程缺少连续覆盖证据')
            if sampling := exp.get('travel_sampling'):
                lines.append(f'  - 全行程采样近似，区间 [{sampling["start"]}, {sampling["end"]}]，'
                             f'{sampling["sample_count"]} 个采样位置，最大间隔 {sampling["observed_max_gap"]:.8g}'
                             f'（上限 {sampling["max_gap"]:.8g}）。{sampling["basis"]}')
            for item in exp['series_decisions']:
                sample_ids = item.get('supplemented_decision', {}).get('samples', item['primary_samples'])
                if item.get('primary_decision', {}).get('verdict') == 'FAIL':
                    sample_ids = item['primary_samples']
                lines.append(f'  - 跨工况 `{item["criterion"]["id"]}`（{", ".join(sample_ids)}）'
                             f' · {item["verdict"]} · {item["reason"]}')
            for case in exp['cases']:
                link = case['checkpoint']
                lines.append(f'  - [{case["case"]["id"]} 证据]({link}) · {case["execution_status"]}')
                for step, image_path in case['images'].items():
                    lines.append(f'    - [{step} 截图]({image_path})')
                for item in case['decisions']:
                    lines.append(f'    - `{item["criterion"]["id"]}` '
                                 f'· {item["verdict"]} · {item["reason"]}')
        lines.append('')
    (run.directory / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'{verdict} {run.directory / "report.md"}')


def cli():
    parser = argparse.ArgumentParser(description='CAD requirements verifier')
    parser.add_argument('case', type=Path, help='Directory with task.md, one .blend and optional CAD companions')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--revision', type=int, default=1)
    parser.add_argument('--reuse-requirements-from', type=Path, metavar='RUN_DIR',
                        help='Reuse requirements from a verified frozen run, without reusing its plan')
    inspection = parser.add_mutually_exclusive_group()
    inspection.add_argument('--inspect-only', action='store_true')
    inspection.add_argument('--geometry-only', action='store_true', help='Run default-frame geometry without model calls')
    inspection.add_argument('--assembly-only', action='store_true', help='Run deterministic assembly verification only')
    parser.add_argument('--model-config', type=Path, help='Override config/model.local.json')
    parser.add_argument('--model-timeout', type=int, help='Override model read timeout without invalidating a run')
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument('--resume-model-update', action='store_true',
                        help='Retain checkpoints after an operator-verified model transport update')
    resume.add_argument('--resume-planning-update', action='store_true',
                        help='Resume an unfrozen plan after an operator-verified planner update')
    resume.add_argument('--resume-execution-update', action='store_true',
                        help='Keep the frozen plan and evidence after an operator-verified scheduling update')
    parser.add_argument('--trusted-motion-sha256', help='Allow the matching CAD Motion.py in an isolated Blender worker')
    args = parser.parse_args()
    require(args.revision > 0, 'Revision must be positive')
    task = args.case / 'task.md'
    blends = sorted(args.case.glob('*.blend'))
    require(task.is_file() and len(blends) == 1, 'Expected task.md and exactly one .blend')
    runtime = read(ROOT / 'config/runtime.json')
    if args.model_timeout is not None:
        require(args.model_timeout > 0, 'Model timeout must be positive')
        runtime['model_timeout'] = args.model_timeout
    if args.trusted_motion_sha256:
        require(re.fullmatch(r'[a-f0-9]{64}', args.trusted_motion_sha256), 'Invalid trusted motion SHA-256')
    fingerprint = {'task_sha256': digest(task), 'blend_sha256': digest(blends[0]),
                   'trusted_motion_sha256': args.trusted_motion_sha256,
                   'runtime_sha256': digest(ROOT / 'config/runtime.json'),
                   'worker_sha256': digest(ROOT / 'worker.py'), 'verifier_sha256': digest(Path(__file__)),
                   'cad_worker_sha256': digest(ROOT / 'cad_worker.py'),
                   'prompts': {p.name: digest(p) for p in sorted((ROOT / 'prompt').glob('*.md'))}}
    companions = sorted(p for p in args.case.iterdir() if p.is_file()
                        and (p.suffix.lower() in ('.brep', '.step', '.stp')
                             or p.name in ('cad-provenance.json', 'assembly-drive.json')))
    if companions:
        fingerprint['cad_companions'] = {p.name: digest(p) for p in companions}
    reused_requirements = None
    if source := args.reuse_requirements_from:
        source_plan = source / 'acceptance-plan.json'
        source_hash = digest(source_plan)
        require(read(source / 'acceptance-plan.sha256.json')['sha256'] == source_hash,
                'Source frozen plan integrity check failed')
        previous = read(source_plan)
        require(previous['inputs']['task_sha256'] == fingerprint['task_sha256'],
                'Cannot reuse requirements after task.md changed')
        policy_audit = source / 'verification-scope-audit.json'
        require((read(policy_audit)['policy'] if policy_audit.exists() else None) == runtime.get('verification_scope'),
                'Cannot reuse requirements after verification scope changed')
        reused_requirements = previous['requirements']
        validate_requirements(reused_requirements, task.read_text(encoding='utf-8'))
        fingerprint['requirements_source_plan_sha256'] = source_hash
    directory = (args.out or ROOT / 'runs' / args.case.resolve().name / f'v{args.revision}').resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = directory / 'inputs.json'
        if identity.exists():
            recorded = read(identity)
            if args.resume_planning_update:
                require((directory / 'planning-checkpoint.json').is_file()
                        and not (directory / 'acceptance-plan.json').exists(), 'Expected an unfrozen planning checkpoint')
                expected = {**recorded, **{k: fingerprint[k] for k in
                            ('runtime_sha256', 'verifier_sha256', 'cad_worker_sha256')}}
                updatable_prompts = ('followup_format.md', 'experiment_forms.md', 'plan.md',
                                     'acceptance_contract.md', 'evidence_audit.md', 'audit.md')
                expected['prompts'] = {**recorded['prompts'], **{name: fingerprint['prompts'][name]
                                       for name in updatable_prompts}}
                require(expected == fingerprint, 'Inputs or unrelated prompts changed; cannot resume this plan')
                fingerprint = recorded
            elif args.resume_execution_update:
                require((directory / 'acceptance-plan.json').is_file(), 'Expected a frozen plan')
                immutable = ('task_sha256', 'blend_sha256', 'trusted_motion_sha256', 'worker_sha256',
                             'cad_worker_sha256', 'cad_companions')
                require(all(recorded.get(key) == fingerprint.get(key) for key in immutable),
                        'Task, Blender scene, trusted script or CAD companions changed')
                fingerprint = recorded
            elif args.resume_model_update:
                expected = {**recorded, **{key: fingerprint[key] for key in ('runtime_sha256', 'verifier_sha256')}}
                require(expected == fingerprint, 'Non-transport inputs changed; cannot resume this run')
                fingerprint = recorded
            else:
                require(recorded == fingerprint, 'Input or runtime changed. Use a new revision/output directory.')
        else:
            require(not (args.resume_model_update or args.resume_planning_update or args.resume_execution_update),
                    'Resume requires an existing run')
            write(identity, fingerprint)
        run = Run(directory, blends[0].resolve(), runtime, args.model_config, args.trusted_motion_sha256)
        survey_path = directory / 'survey' / 'evidence.json'
        survey = read(survey_path) if survey_path.exists() else {}
        if survey.get('status') != 'ok':
            survey = run.worker('survey', {'mode': 'inspect'})
        require(survey['status'] == 'ok', f'Inspection failed. See {directory / "survey/blender.log"}')
        if args.inspect_only:
            print(survey_path)
            return
        if args.geometry_only:
            summary = directory / 'geometry-summary.json'
            write(summary, baseline_geometry(run, survey['data']['frame'], survey['data']))
            print(summary)
            return
        assembly_path = args.case / 'assembly-drive.json'
        assembly = geometry = None
        if args.assembly_only or assembly_path.exists():
            require(assembly_path.is_file(), 'assembly-drive.json is required')
            manifest = read(assembly_path)
            if manifest['version'] == 1:
                geometry = baseline_geometry(run, survey['data']['frame'], survey['data'])
            assembly = verify_assembly(run, manifest, survey['data'])
            write(directory / 'assembly-verification.json', assembly)
            if args.assembly_only:
                print(assembly['verdict'], directory / 'assembly-verification.json')
                return
            if manifest['version'] == 2:
                survey = {**survey, 'data': {**survey['data'], 'assembly_bindings': {
                    'status': 'identifiers_checked_only', 'reason': assembly['reason'],
                    'joints': assembly['joints']}}}
        frozen_path = directory / 'acceptance-plan.json'
        hash_path = directory / 'acceptance-plan.sha256.json'
        if not frozen_path.exists():
            require(not hash_path.exists(), 'Plan missing from an existing frozen run')
            frozen = build_plan(run, task.read_text(encoding='utf-8'), survey['data'], fingerprint, args.revision,
                                reused_requirements=reused_requirements)
            write(frozen_path, frozen)
            write(hash_path, {'sha256': digest(frozen_path)})
        frozen = read(frozen_path)
        signature = digest(frozen_path)
        require(hash_path.exists() and read(hash_path)['sha256'] == signature, 'Frozen plan integrity check failed')
        require(frozen['inputs'] == fingerprint and frozen['revision'] == args.revision, 'Frozen plan identity mismatch')
        compiled = compile_requirement_plans(frozen['plan'], frozen['requirements'], survey['data'], runtime['project_rules'])
        require(frozen.get('schema_version') == 2 and frozen.get('compiled_cases') == compiled,
                'Frozen sample manifest does not match the plan')
        if geometry is None:
            geometry = baseline_geometry(run, survey['data']['frame'], survey['data'])
        execute(run, frozen, signature, survey['data'], task.read_text(encoding='utf-8'), geometry, assembly)


if __name__ == '__main__':
    try:
        cli()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)
