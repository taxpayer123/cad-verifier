import copy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

import verifier as v


TASK = 'Cube width must be at least 1 mm. The cube must be visible.'
SURVEY = {'objects': {'Cube': {'source': 'Cube', 'properties': []}}}
X = {'object': 'Cube', 'channel': 'location', 'axis': 0}
Y = {**X, 'axis': 1}
REQS = [
    {'id': 'width', 'quote': 'Cube width must be at least 1 mm.', 'required': True,
     'attributes': ['width'], 'question': 'Is the cube wide enough?'},
    {'id': 'view', 'quote': 'The cube must be visible.', 'required': True,
     'attributes': ['visibility'], 'question': 'Is the cube visible?'},
]


def make_plan():
    common = {'initialization': 'Fresh scene at frame 1', 'applicability': 'Default cube',
              'coverage': 'sampled', 'bindings': [{'object': 'Cube', 'feature': 'cube mesh',
                                                  'evidence': 'survey bounds', 'uncertainty': 'none'}],
              'cases': [{'id': 'initial', 'frame': 1}]}
    return {'deferred': [], 'experiments': [
        {**common, 'id': 'width', 'requirement': 'width', 'domain': 'geometry', 'purpose': 'Measure width',
         'steps': [{'id': 'dim', 'kind': 'dimension', 'objects': ['Cube'], 'axis': 0}],
         'criteria': [{'id': 'size', 'step': 'dim', 'type': 'numeric', 'description': 'Meet minimum width',
                       'unit': 'm', 'operator': '>=', 'threshold': .001,
                       'source': {'type': 'requirement', 'quote': '1 mm', 'derivation': 'mm to m'}}]},
        {**common, 'id': 'view', 'requirement': 'view', 'domain': 'visual', 'purpose': 'Inspect visibility',
         'steps': [{'id': 'image', 'kind': 'view', 'objects': ['Cube']}],
         'criteria': [{'id': 'visible', 'step': 'image', 'type': 'qualitative', 'description': 'Cube is visible'}]},
    ]}


def freeze_for_test(plan, reqs):
    return {'revision': 1, 'requirements': reqs, 'plan': plan,
            'compiled_cases': v.validate_plan(plan, reqs, SURVEY, {})}


class VerifierTests(unittest.TestCase):
    def test_triage_results_omit_geometry_payload_but_keep_decisions(self):
        source = [{'id': 'R1', 'verdict': 'INCONCLUSIVE', 'purpose': 'purpose',
                   'bindings': [{'mesh': [0] * 10000}], 'coverage': 'sampled',
                   'cases': [{'case': {'id': 's1'}, 'checkpoint': 's1/checkpoint.json',
                              'execution_status': 'ok', 'images': {'m1': 'large.png'},
                              'decisions': [{'criterion': {'id': 'c1'}, 'verdict': 'INCONCLUSIVE',
                                             'reason': 'Need more evidence'}]}],
                   'series_decisions': [], 'coverage_gap': None}]
        compact = v.triage_results(source)
        self.assertEqual(compact[0]['cases'][0]['decisions'][0]['reason'], 'Need more evidence')
        self.assertNotIn('bindings', compact[0])
        self.assertNotIn('images', compact[0]['cases'][0])
        self.assertLess(len(json.dumps(compact)), 1000)
        self.assertEqual(len(source[0]['bindings'][0]['mesh']), 10000)

    def test_templates_compile_without_losing_capability_layers(self):
        section = v.compile_experiment_form({
            'template': 'section_group', 'requirement': 'r', 'frame': 1,
            'parts': ['Cube'], 'plane': {'point': [0, 0, 0], 'normal': [0, 0, 1], 'tolerance': 1e-6},
            'bindings': [{'object': 'Cube', 'feature': 'solid', 'evidence': 'survey', 'uncertainty': 'none'}],
            'description': 'Inspect section', 'states': [{'frame': 1}],
        }, 'r')
        self.assertEqual(section['steps'][0]['kind'], 'section_contours')
        self.assertEqual(v.CAPABILITY_LAYERS[0], 'topology_validity')

    def test_joint_template_preserves_roles_through_form_compiler(self):
        form = {'template': 'joint_round_trip', 'requirement': 'r', 'frame': 1,
                'moving': 'Cube', 'reference': 'Reference', 'axis': 2,
                'drive': {'object': 'Drive', 'property': 'travel'},
                'start': 0, 'end': 45, 'max_gap': 1, 'pairs': [],
                'bindings': [{'object': x, 'feature': 'part', 'evidence': 'survey', 'uncertainty': 'none'}
                             for x in ('Cube', 'Reference', 'Drive')],
                'description': 'Round trip', 'contract_checks': ['o1']}
        exp = v.compile_experiment_form(form, 'r')
        self.assertEqual(exp['template'], 'joint_round_trip')
        self.assertEqual(exp['motion_roles']['input'], 'Drive')
        self.assertEqual(exp['motion_roles']['outputs'], ['Cube'])

    def test_driven_motion_is_lowered_to_executable_qualitative_criterion(self):
        exp = make_plan()['experiments'][0]
        exp['criteria'][0] = {'id': 'motion', 'step': 'dim', 'type': 'driven_motion',
                              'description': 'Track the driven output'}
        v.normalize_criterion_types(exp)
        self.assertEqual(exp['criteria'][0]['type'], 'qualitative')
        self.assertEqual(exp['criteria'][0]['source_type'], 'driven_motion')

    def test_scoped_merge_normalizes_type_and_preserves_existing_criterion_fields(self):
        previous = make_plan()
        previous['experiments'][0]['criteria'][0]['contract_checks'] = ['o1']
        revised = {'experiments': [{
            'id': 'replacement', 'requirement': 'width',
            'criteria': [{'id': 'size', 'type': 'driven_motion', 'description': 'revised'}],
            'steps': previous['experiments'][0]['steps'],
            'cases': previous['experiments'][0]['cases'],
            'domain': 'geometry', 'coverage': 'sampled', 'purpose': 'Measure width',
            'initialization': 'Fresh scene at frame 1', 'applicability': 'Default cube',
            'bindings': previous['experiments'][0]['bindings']}], 'deferred': []}
        merged = v.merge_scoped_plan(previous, revised, {'width'})
        criterion = merged['experiments'][0]['criteria'][0]
        self.assertEqual(criterion['type'], 'qualitative')
        self.assertEqual(criterion['contract_checks'], ['o1'])
        self.assertEqual(criterion['description'], 'revised')

    def test_wrapped_schedule_normalized_in_discovery_plan_and_followup(self):
        states = [{'frame': 1}, {'frame': 2}]
        measurement = {'action': 'pose', 'objects': ['Cube']}
        probe = {'schedule': {'states': states}, 'measurements': [measurement]}
        discovery = v.compile_experiment_reply('plan', {'probe_forms': [probe]}, {'planning_stage': 'discovery'})
        self.assertEqual([p['case']['frame'] for p in discovery['probes']], [1, 2])
        form = {**probe, 'domain': 'geometry', 'coverage': 'sampled', 'purpose': 'Inspect',
                'initialization': 'Fresh', 'applicability': 'Cube',
                'checks': [{'primary': 1, 'type': 'qualitative', 'description': 'Inspect pose'}]}
        plan = v.compile_experiment_reply('plan', {'experiment_forms': [{**form, 'requirement': 'width'}],
                                                  'deferred': []}, {'planning_stage': 'batch'})
        followup = v.compile_experiment_reply('followup', {'experiment_form': form},
                                             {'mode': 'deferred', 'requirement': {'id': 'width'}})
        self.assertEqual(plan['plan']['experiments'][0]['cases'], followup['experiment']['cases'])
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            v.compile_experiment_form({**form, 'states': [{'frame': 5}]}, 'width')

    def test_multiple_deferred_gaps_for_one_requirement_are_preserved(self):
        first, second = 'No registered solids for interference.', 'No second-cycle readback.'
        normalized = v.normalize_deferred([
            {'id': 'width', 'reason': first}, {'id': 'width', 'reason': second}])
        self.assertEqual(normalized[0]['reasons'], [first, second])
        plan = make_plan()
        plan['deferred'] = normalized
        compiled = v.compile_requirement_plans(plan, REQS, SURVEY, {})
        self.assertIn('width', compiled)
        self.assertEqual(v.requirement_plan(plan, 'width')['deferred'][0]['reasons'], [first, second])

    def test_form_compiler_normalizes_duplicate_deferred_requirement_ids(self):
        first, second = 'Volume interference evidence unavailable.', 'Cross-cycle evidence unavailable.'
        result = v.compile_experiment_reply('plan', {'experiment_forms': [], 'deferred': [
            {'id': 'width', 'reason': first}, {'id': 'width', 'reason': second}]},
            {'planning_stage': 'batch'})
        self.assertEqual(result['plan']['deferred'], [
            {'id': 'width', 'reason': first, 'reasons': [first, second]}])

    def test_contract_link_repair_only_changes_reference(self):
        plan = make_plan()
        draft = v.requirement_plan(plan, 'width')
        contract = {'obligations': [{'id': 'o1', 'check': 'measurable', 'objects': ['Cube']}]}
        before = copy.deepcopy(draft)
        requests = []

        def choose(payload):
            requests.append(payload)
            return {'replacement': 'width/size'}

        v.repair_contract_links(draft, contract, {}, choose, lambda: None)
        self.assertEqual(requests[0]['issue']['choose_contract_criterion'], ['width/size'])
        before['experiments'][0]['criteria'][0]['contract_checks'] = ['o1']
        self.assertEqual(draft, before)

    def test_semantic_contract_requires_explicit_criterion_link(self):
        draft = v.requirement_plan(make_plan(), 'width')
        contract = {'obligations': [{'id': 'o1', 'check': 'semantic', 'objects': ['Cube']}]}
        with self.assertRaisesRegex(ValueError, 'Unbound acceptance obligations'):
            v.check_plan_contract(draft, contract, {})

    def test_umbrella_array_contract_cannot_require_fixed_component_recipe(self):
        requirement = {'id': 'R08', 'quote': '并以重复模块形成整齐阵列构成'}
        obligation = {'id': 'o1', 'feature': '重复模块形成有序阵列',
                      'counterexample': '模块不重复或排列不整齐',
                      'method': '通过完整视图比较模块组成重复性与排列规律，按实际几何识别对应构件',
                      'condition': '完整阵列可见', 'check': 'semantic', 'objects': []}
        v.validate_contract_against_requirement({'obligations': [obligation]}, requirement)
        obligation['method'] = '比较每个模块的内外伞骨、撑杆及折叠连杆组成'
        with self.assertRaisesRegex(ValueError, 'must not make named component types mandatory'):
            v.validate_contract_against_requirement({'obligations': [obligation]}, requirement)
        obligation['method'] += '，这些仅为候选示例'
        v.validate_contract_against_requirement({'obligations': [obligation]}, requirement)

    def test_measurable_contract_combines_linked_targets_but_still_requires_coverage(self):
        draft = v.requirement_plan(make_plan(), 'width')
        exp = draft['experiments'][0]
        exp['criteria'][0]['contract_checks'] = ['o1']
        contract = {'obligations': [{'id': 'o1', 'check': 'measurable', 'objects': ['Cube', 'Another']}]}
        with self.assertRaisesRegex(ValueError, 'Another'):
            v.check_plan_contract(draft, contract, {})
        exp['steps'].append(dict(exp['steps'][0], id='another', objects=['Another']))
        exp['criteria'].append(dict(exp['criteria'][0], id='size2', step='another'))
        v.check_plan_contract(draft, contract, {})

    def test_coupling_contract_aggregates_measurements_within_linked_experiment(self):
        draft = v.requirement_plan(make_plan(), 'width')
        exp = draft['experiments'][0]
        exp['criteria'][0]['contract_checks'] = ['o1']
        exp['steps'].append({'id': 'another', 'kind': 'pose', 'objects': ['Another']})
        exp['bindings'].append({'object': 'Another', 'feature': 'frame joint',
                                'evidence': 'survey', 'uncertainty': 'none'})
        contract = {'obligations': [{'id': 'o1', 'check': 'coupling', 'objects': ['Cube', 'Another'],
            'feature': 'Both members move together', 'counterexample': 'One member remains still',
            'method': 'Observe both in the same experiment', 'condition': 'Shared input'}]}
        v.check_plan_contract(draft, contract, {})
        exp['steps'].pop()
        with self.assertRaisesRegex(ValueError, 'Another'):
            v.check_plan_contract(draft, contract, {})

    def test_coupling_contract_compiler_adds_missing_pose_slots(self):
        draft = v.requirement_plan(make_plan(), 'width')
        exp = draft['experiments'][0]
        exp['criteria'][0]['contract_checks'] = ['o1']
        exp['steps'][0]['objects'] = ['Cube']
        contract = {'obligations': [{'id': 'o1', 'check': 'coupling', 'objects': ['Cube', 'Another'],
            'feature': 'Both members respond to one input', 'counterexample': 'One is stationary',
            'method': 'Sample both under one shared drive', 'condition': 'Same input'}]}
        v.complete_coupling_observations(draft, contract)
        slot = exp['criteria'][0]['additional_steps'][0]
        self.assertEqual(next(s for s in exp['steps'] if s['id'] == slot),
                         {'id': slot, 'kind': 'pose', 'objects': ['Another']})
        self.assertIn('Another', [b['object'] for b in exp['bindings']])

    def test_top_level_checks_bind_and_repair_only_primary(self):
        check = {'type': 'qualitative', 'description': 'Compare the selected features'}
        form = {'domain': 'geometry', 'coverage': 'sampled', 'purpose': 'Compare',
                'initialization': 'Fresh scene', 'applicability': 'Cube', 'states': [{'frame': 1}],
                'measurements': [{'action': 'pose', 'objects': ['Cube']},
                                 {'action': 'view', 'objects': ['Cube']}], 'contract_checks': ['o1']}
        explicit = v.compile_experiment_form(dict(form, checks=[dict(check, primary=2)]), 'width')
        self.assertEqual(explicit['criteria'][0]['step'], 'm2')
        legacy = v.compile_experiment_form(dict(form, checks=[dict(check, **{'with': [2]})]), 'width')
        self.assertEqual(legacy['criteria'][0], {**check, 'id': 'c1', 'step': 'm1',
                                                'additional_steps': ['m2'], 'contract_checks': ['o1']})
        ambiguous = v.compile_experiment_form(dict(form, checks=[check]), 'width')
        before = copy.deepcopy(ambiguous)
        requests = []

        def choose(payload):
            requests.append(payload)
            return {'replacement': 2}

        v.bind_primary_measurements(ambiguous, ['experiments', 0], choose, lambda: None)
        self.assertEqual(requests[0]['issue']['choose_primary_slot'], [1, 2])
        before['criteria'][0]['step'] = 'm2'
        self.assertEqual(ambiguous, before)

    def test_acceptance_contract_rejects_relative_only_motion_and_stationary_output(self):
        plan = make_plan()
        exp = plan['experiments'][0]
        exp['steps'][0] = {'id': 'dim', 'kind': 'translation', 'objects': ['Cube', 'Reference'], 'axis': 0}
        exp['criteria'][0].update(scope='series', contract_checks=['o1'])
        exp['cases'] = [{'id': f's{i}', 'inputs': [{**X, 'value': i}]} for i in (0, 1)]
        contract = {'obligations': [{'id': 'o1', 'check': 'driven_motion', 'objects': ['Cube']}]}
        manifest = {'width': {'cases': exp['cases']}}
        fragment = v.requirement_plan(plan, 'width')
        with self.assertRaisesRegex(ValueError, 'relative equality'):
            v.check_plan_contract(fragment, contract, manifest)
        exp['steps'][0]['objects'] = ['Cube']
        v.check_plan_contract(fragment, contract, manifest)
        self.assertEqual(exp['criteria'][0]['motion_outputs'], ['Cube'])
        rows = [{'case': c, 'observed_inputs': [{'command': c['inputs'][0], 'evaluated_value': i}],
                 'measurements': {'dim': {'value': 0}}} for i, c in enumerate(exp['cases'])]
        self.assertEqual(v.check_motion_counterexample(rows, {'Cube': ['dim']})[0], 'FAIL')
        rows[1]['measurements']['dim']['value'] = 1
        self.assertIsNone(v.check_motion_counterexample(rows, {'Cube': ['dim']}))
        rows[1]['observed_inputs'][0]['evaluated_value'] = 0
        self.assertEqual(v.check_motion_counterexample(rows, {'Cube': ['dim']})[0], 'INCONCLUSIVE')

    def test_directed_ratio_uses_measured_operand_order(self):
        source = {'quote': '2:1', 'ratio_objects': ['input', 'output']}
        self.assertEqual(v.directed_ratio_source(source, 'input', 'output'), 2)
        self.assertEqual(v.directed_ratio_source(source, 'output', 'input'), .5)
        with self.assertRaisesRegex(ValueError, 'ratio_objects'):
            v.directed_ratio_source(source, 'input', 'unrelated')
        with self.assertRaisesRegex(ValueError, 'positive'):
            v.directed_ratio_source(dict(source, quote='2:0'), 'input', 'output')

    def test_discovery_retains_valid_samples_and_section_operands(self):
        reply = {'probe_forms': [{'states': [{}], 'sequence': []}, {
            'states': [{'frame': 1, 'measurements': [1, 2]}, {'frame': 2}],
            'measurements': [
                {'action': 'section_contours', 'objects': ['Cube', 'missing'], 'parameters': {
                    'plane': {'point': [0, 0, 0], 'normal': [0, 0, 1]}, 'tolerance': 1e-6}},
                {'action': 'pose', 'objects': ['Cube'], 'parameters': None},
            ]}]}
        answer = v.compile_experiment_reply('plan', reply, {'planning_stage': 'discovery'})
        pending, gaps = v.prepare_discovery_probes(answer, {'objects': {'Cube': {'type': 'MESH'}}}, 1)
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]['case']['measurements'], ['m1'])
        self.assertEqual(pending[0]['steps'][0]['objects'], ['Cube'])
        self.assertEqual(pending[0]['steps'][0]['plane']['tolerance'], 1e-6)
        self.assertEqual(len(gaps), 6)
        self.assertTrue(any('budget' in item['reason'] for item in gaps))

    def test_missing_optional_discovery_envelope_is_a_gap(self):
        answer = v.compile_experiment_reply('plan', {'experiment_forms': []}, {'planning_stage': 'discovery'})
        pending, gaps = v.prepare_discovery_probes(answer, SURVEY, 4)
        self.assertEqual(pending, [])
        self.assertEqual(gaps, [{'reason': 'Expected probe_forms array'}])

    def test_measurement_form_defaults_empty_parameters_without_guessing_required_fields(self):
        form = {'states': [{'frame': 1}], 'measurements': [
            {'action': 'pose', 'objects': ['Cube']},
            {'action': 'dimension', 'objects': ['Cube']},
        ]}
        probe = v.compile_experiment_form(form, probe=True)
        v.validate_step(probe['steps'][0], SURVEY)
        with self.assertRaisesRegex(KeyError, 'axis'):
            v.validate_step(probe['steps'][1], SURVEY)
        form['measurements'][0]['parameters'] = None
        with self.assertRaisesRegex(ValueError, 'slot 1'):
            v.compile_experiment_form(form, probe=True)

    def test_forms_compile_cross_references_and_defer_axis_cycle(self):
        form = {'domain': 'geometry', 'coverage': 'sampled', 'purpose': 'Measure a relation',
                'initialization': 'Fresh scene', 'applicability': 'Cube', 'states': [{'frame': 1}],
                'measurements': [{'action': 'pose', 'objects': ['Cube'], 'parameters': {},
                                  'checks': [{'type': 'qualitative', 'with': [2], 'samples': [1]}]},
                                 {'action': 'dimension', 'objects': ['Cube'], 'parameters': {'axis': 0}}],
                'supplements': {'states': [{'frame': 2, 'after': 1, 'measurements': [2]}]}}
        exp = v.compile_experiment_form(form, 'width')
        self.assertEqual(exp['criteria'][0], {'id': 'c1', 'step': 'm1', 'type': 'qualitative',
                                              'additional_steps': ['m2'], 'samples': ['s1']})
        self.assertEqual(exp['supplemental_cases'], [{'id': 'extra1', 'frame': 2, 'after': 's1',
                                                       'measurements': ['m2']}])
        cycle = {'object_prefix': 'Roller', 'axis': 2, 'fit_tolerance': 0.001, 'criterion': {}}
        cycle_form = {key: value for key, value in form.items() if key != 'supplements'}
        compiled = v.compile_experiment_form(dict(cycle_form, axis_cycle=cycle, measurements=[]), 'width')
        self.assertEqual(compiled['axis_cycle'], cycle)
        self.assertEqual(compiled['steps'], [])

    def test_series_form_assigns_samples_and_links_existing_criteria(self):
        answer = v.compile_experiment_reply('followup', {'sample_forms': [
            {'frame': 2, 'after': 's1', 'criteria': ['c1', 'c2']},
            {'frame': 3, 'after': 's1', 'criteria': ['c2']},
        ]}, {'mode': 'series', 'sample_prefix': 'trial'})
        self.assertEqual(answer['criterion_samples'], {'c1': ['extra-trial-1'],
                                                        'c2': ['extra-trial-1', 'extra-trial-2']})
        self.assertEqual(answer['supplemental_cases'][0], {'id': 'extra-trial-1', 'frame': 2, 'after': 's1'})

    def test_round_trip_compiler_binds_required_motion_measurements(self):
        exp = {'coverage': 'sampled_full_travel', 'steps': [{'id': 'pair', 'kind': 'interference'}],
               'criteria': [{'step': 'physical_angle', 'stroke_check': {}}],
               'flow': [{'id': 'initial', 'op': 'reset', 'frame': 0},
                        {'id': 'motion', 'op': 'sweep', 'measurements': ['pose'], 'axes': [
                            {'target': 'frame', 'range': {'start': 0, 'end': 4, 'max_gap': 2,
                                                          'round_trip': True}}]}]}
        cases = v.experiment_cases(exp, SURVEY)['cases']
        self.assertEqual([c['frame'] for c in cases], [0, 2, 4, 2, 0])
        self.assertEqual([c['id'] for c in cases], [f'motion-{i:03d}' for i in range(1, 6)])
        self.assertTrue(all(c['measurements'] == ['pose', 'pair', 'physical_angle'] for c in cases))

    def test_full_travel_keeps_explicit_criterion_subsets(self):
        exp = {'coverage': 'sampled_full_travel',
               'steps': [{'id': 'rotation', 'kind': 'rotation', 'objects': ['Cube']},
                         {'id': 'interference', 'kind': 'interference', 'objects': ['Cube', 'Cube2']}],
               'criteria': [
                   {'id': 'first_interval', 'step': 'rotation', 'scope': 'series',
                    'type': 'qualitative', 'description': 'Check the first interval', 'samples': ['s2-001', 's2-002']},
                   {'id': 'representative_poses', 'step': 'rotation', 'scope': 'series',
                    'type': 'qualitative', 'description': 'Inspect representative poses',
                    'samples': ['s2-001', 's2-019', 's2-037', 's2-055', 's2-073']},
                   {'id': 'full_stroke', 'step': 'rotation', 'scope': 'series',
                    'type': 'qualitative', 'description': 'Check the complete stroke',
                    'samples': ['s2-001', 's2-002'], 'stroke_check': {
                        'start': 0, 'end': 6.28, 'max_gap': 0.2, 'unit': 'rad'}},
                   {'id': 'pair_check', 'step': 'interference', 'type': 'numeric',
                    'description': 'Check interference at every pose', 'unit': 'ratio',
                    'operator': '<=', 'threshold': 0, 'samples': ['s2-001', 's2-073']}],
               'cases': [{'id': f's2-{i:03d}', 'frame': i, 'measurements': ['rotation', 'interference']}
                         for i in range(1, 74)]}
        v.compile_pair_criteria(exp)
        self.assertEqual(exp['criteria'][0]['samples'], ['s2-001', 's2-002'])
        self.assertEqual(exp['criteria'][1]['samples'], ['s2-001', 's2-019', 's2-037', 's2-055', 's2-073'])
        self.assertEqual(exp['criteria'][3]['samples'], ['s2-001', 's2-073'])

    def test_actual_stroke_rejects_large_measured_gap(self):
        axis = {'object': 'Drive', 'channel': 'property', 'property': 'travel'}
        spec = {'start': 0, 'end': 2, 'max_gap': 1, 'unit': 'rad'}
        rows = []
        for i in range(3):
            command = {**axis, 'value': i}
            rows.append({'case': {'id': str(i), 'inputs': [command]},
                         'observed_inputs': [{'command': command, 'evaluated_value': i}],
                         'measurements': {'angle': {'value': i, 'unit': 'rad'}}})
        self.assertEqual(v.check_stroke(rows, 'angle', axis, spec)[0], 'PASS')
        rows[1]['measurements']['angle']['value'] = .9
        self.assertEqual(v.check_stroke(rows, 'angle', axis, spec)[0], 'INCONCLUSIVE')

    def test_compact_mixed_history_retains_only_representative_contours(self):
        row = {'case': {}, 'section': {'contours': [{'points_2d_m': [[0, 0]] * 200}]}}
        compact = v.compact_model_evidence([row] * 10 + [{'status': 'done'}], representative=True)
        self.assertEqual(sum('contours' in item.get('section', {}) for item in compact), 3)
        self.assertEqual(len(row['section']['contours'][0]['points_2d_m']), 200)

    def test_compact_automatic_interference_to_deterministic_statistics(self):
        pairs = {
            'auto-1': {'status': 'ok', 'backend': 'cad_solid', 'value': 0.0, 'objects': ['A', 'B']},
            'auto-2': {'status': 'ok', 'backend': 'cad_solid', 'value': 0.02, 'objects': ['A', 'C']},
            'auto-3': {'status': 'error', 'backend': 'blender_mesh', 'objects': ['A', 'D'],
                       'reason': 'Invalid solid. Command [long subprocess command and path details]'},
            'auto-4': {'status': 'timeout', 'backend': 'cad_solid', 'objects': ['B', 'D'],
                       'reason': 'CAD sample timed out'},
        }
        pairs.update({f'auto-{i}': dict(pairs['auto-3'], reason='Invalid solid. Command [' + 'x' * 1200 + ']')
                      for i in range(5, 505)})
        raw = {'changed_pairs': len(pairs), 'unmatched_objects': ['A'], 'pairs': pairs}
        source = {'data': {'automatic_interference': raw}}
        compact = v.compact_model_evidence(source)
        summary = compact['data']['automatic_interference']
        self.assertEqual(summary['pair_count'], len(pairs))
        self.assertEqual(summary['measured_numeric_count'], 2)
        self.assertEqual(summary['positive_interference_count'], 1)
        self.assertEqual(summary['unavailable_count'], len(pairs) - 2)
        self.assertEqual(summary['status_counts'], {'ok': 2, 'error': 501, 'timeout': 1})
        self.assertTrue(all('Command [' not in reason for reason in summary['unavailable_reason_counts']))
        self.assertNotIn('pairs', summary)
        self.assertLess(len(json.dumps(compact)), 5000)
        self.assertGreater(len(json.dumps(source)), 600000)
        self.assertEqual(len(raw['pairs']), len(pairs))

    def test_range_tolerance_uses_full_span(self):
        for value, expected in ((-10.55, 'PASS'), (45.55, 'PASS'), (-10.551, 'FAIL'), (45.551, 'FAIL')):
            verdict, detail = v.numeric_comparison(value, 'between', [-10, 45], 'deg', {})
            self.assertEqual(verdict, expected)
            self.assertIn('[-10.55, 45.55]', detail)
        self.assertCountEqual(list(v.range_source_quantities('-10~45度')),
                              [(-10 * v.SOURCE_UNITS['度'][1], 'rad'), (45 * v.SOURCE_UNITS['度'][1], 'rad')])

    def test_relative_tolerance_for_every_numeric_operator(self):
        for op, target, value, expected in (
            ('==', 100, 101, 'PASS'), ('==', 100, 98.99, 'FAIL'),
            ('<', 100, 101, 'FAIL'), ('<=', 100, 101, 'PASS'),
            ('>', -100, -101, 'FAIL'), ('>=', -100, -101, 'PASS'),
            ('<=', 45, 60, 'FAIL'), ('<=', 0, 0.00001, 'FAIL'),
        ):
            with self.subTest(op=op, target=target, value=value):
                verdict, detail = v.numeric_comparison(value, op, target, 'unit', {})
                self.assertEqual(verdict, expected)
                self.assertIn('1.00%', detail)

    def test_scope_split_preserves_source_and_required_status(self):
        run = v.Run(Path('.'), None, {'verification_scope': {'human': 'Real operator'}})
        rows = [{'id': 'manual', 'quote': 'manual', 'question': 'Human effort?',
                 'required': True, 'attributes': ['effort']},
                {'id': 'linked', 'quote': 'manual linkage', 'question': 'Manual linkage?',
                 'required': True, 'attributes': ['effort', 'motion']}]
        with patch.object(run, 'model', return_value={'decisions': [
                {'id': 'manual', 'action': 'exclude', 'category': 'human', 'reason': 'Human effort'},
                {'id': 'linked', 'action': 'split', 'category': 'human', 'reason': 'Human effort',
                 'question': 'Does the linkage move?', 'attributes': ['motion']}]}):
            active, audit = v.filter_requirement_scope(run, 'manual linkage', rows)
        self.assertEqual(active, [{**rows[1], 'question': 'Does the linkage move?', 'attributes': ['motion']}])
        self.assertEqual([item['original'] for item in audit], rows)

    def test_all_excluded_skips_planning_and_does_not_report_excluded_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = v.Run(root, None, {'project_rules': {}, 'verification_scope': {'human': 'Human operation'}})
            with patch.object(run, 'model', side_effect=[{'requirements': REQS[:1]}, {'decisions': [
                    {'id': 'width', 'action': 'exclude', 'category': 'human', 'reason': 'Test fixture'}]}]) as model:
                frozen = v.build_plan(run, TASK, {**SURVEY, 'frame': 1}, {}, 1)
                v.execute(run, frozen, 'signature')
            self.assertEqual([c.args[0] for c in model.call_args_list], ['requirements', 'verification_scope'])
            self.assertEqual(v.read(root / 'report.json')['requirements'], [])
            self.assertEqual(v.read(root / 'report.json')['verdict'], 'NOT_APPLICABLE')
            self.assertEqual(v.read(root / 'verification-scope-audit.json')['excluded_semantics'][0]['id'], 'width')

    def test_primary_batch_executes_shared_tasks_once_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = make_plan()
            first = plan['experiments'][0]
            second = {**first, 'id': 'other', 'requirement': 'view',
                      'steps': [dict(first['steps'][0], id='also_dim')],
                      'criteria': [dict(first['criteria'][0], step='also_dim')],
                      'cases': [{'id': 'different_name', 'frame': 1}, {'id': 'later', 'frame': 2}]}
            frozen = {'revision': 1, 'requirements': REQS,
                      'plan': {'experiments': [first, second], 'deferred': []},
                      'compiled_cases': {exp['id']: {'cases': exp['cases'], 'supplemental_cases': []}
                                         for exp in (first, second)}}
            root = Path(tmp)
            run = v.Run(root, None, {'batch_primary_measurements': True})

            def worker(label, request):
                self.assertEqual(request['mode'], 'cases')
                self.assertEqual(len(request['cases']), 2)
                batch = root / label
                batch.mkdir(parents=True)
                for item in request['cases']:
                    self.assertEqual(len(item['steps']), 1)
                    step, = item['steps']
                    case = item['case']
                    v.write(batch / f"{case['id']}.json", {'status': 'ok', 'data': {
                        'frame': case['frame'], 'measurement_receipt_version': 1,
                        'measurements': {step['id']: {'status': 'ok', 'value': .002, 'unit': 'm',
                                                      'executed_step': step}}}})
                return {'status': 'ok'}

            with patch.object(run, 'worker', side_effect=worker) as launch, patch.object(run, 'model') as model:
                v.execute(run, frozen, 'signature')
                v.execute(run, frozen, 'signature')
            launch.assert_called_once()
            model.assert_not_called()
            report = v.read(root / 'report.json')
            self.assertEqual(report['verdict'], 'PASS')
            self.assertEqual(sorted(len(t['references']) for t in v.read(root / 'measurement-tasks.json')['tasks']), [1, 2])

    def test_scoped_timeout_splits_and_checkpoints_each_requirement(self):
        previous = make_plan()
        payload = {'previous_batch': previous, 'requirements': REQS, 'audit_feedback': [
            {'targets': ['width'], 'reason': 'Width evidence'}, {'targets': ['view'], 'reason': 'View evidence'}]}
        run = v.Run(Path('.'), None, {'project_rules': {}})
        seen = []

        def request(phase, body, images):
            ids = [row['id'] for row in body['requirements']]
            seen.append(ids)
            if len(ids) > 1:
                raise TimeoutError()
            self.assertEqual([issue['targets'] for issue in body['audit_feedback']], [ids])
            if ids == ['width'] and seen.count(ids) <= 5:
                raise TimeoutError()
            return {'plan': {'experiments': [e for e in previous['experiments'] if e['requirement'] in ids],
                             'deferred': []}}

        cache = {}
        with patch.object(v.time, 'sleep'), patch.object(run, '_model_once', side_effect=request), patch.object(v, 'batch_evidence',
                                                                                 return_value=(SURVEY, {}, [])):
            for _ in range(2):
                result = v.retry_scoped_plan(run, payload, REQS, SURVEY, [], [], None, cache, lambda _: None)
                self.assertEqual(result, previous)
        self.assertEqual(seen, [['width', 'view']] + [['width']] * 6 + [['view'], ['width', 'view']])

    def test_scoped_merge_renames_collision_with_retained_experiment(self):
        previous = make_plan()
        revised = {'experiments': [dict(previous['experiments'][0], id='view')], 'deferred': []}
        merged = v.merge_scoped_plan(previous, revised, {'width'})
        self.assertEqual(merged['experiments'][1], previous['experiments'][1])
        self.assertEqual(merged['experiments'][0], dict(revised['experiments'][0], id='revision-1'))
        self.assertEqual(revised['experiments'][0]['id'], 'view')
        self.assertEqual(len(v.indexed(merged['experiments'])), 2)

    def test_timeout_revision_scope_preserves_unaffected_plan(self):
        previous = make_plan()
        targets, affected = v.scoped_revision({'previous_batch': previous, 'requirements': REQS,
            'audit_feedback': [{'targets': ['view'], 'reason': 'Different camera needed'}]})
        self.assertEqual(targets, REQS[1:])
        revised = {'experiments': [dict(previous['experiments'][1], purpose='Revised')], 'deferred': []}
        merged = v.merge_scoped_plan(previous, revised, affected)
        self.assertEqual(merged['experiments'], [previous['experiments'][0], revised['experiments'][0]])
        with self.assertRaises(ValueError):
            v.merge_scoped_plan(previous, previous, affected)
        self.assertIsNone(v.scoped_revision({'previous_batch': previous, 'requirements': REQS,
                                             'audit_feedback': [{'targets': [], 'reason': 'Global'}]}))

    def test_plan_repairs_only_invalid_view_steps(self):
        plan = make_plan()
        exp = plan['experiments'][1]
        exp['steps'][0].update(objects=[], auto_view={'section': 'never'})
        exp['steps'].append({'id': 'good', 'kind': 'view', 'objects': ['Cube']})
        expected = copy.deepcopy(plan)
        del expected['experiments'][1]['steps'][0]['auto_view']
        requests = []

        def repair(payload):
            requests.append(payload)
            return {'replacement': {'id': 'image', 'kind': 'view', 'objects': []}}

        saved = []
        v.repair_plan_steps(plan, SURVEY, REQS, repair, saved.append)
        self.assertEqual(plan, expected)
        self.assertEqual(len(saved), 1)
        self.assertEqual(len(requests), 1)
        self.assertIn('view/image: auto_view has no target entities', requests[0]['issue']['reason'])
        v.validate_plan(plan, REQS, SURVEY, {})

    def test_qualitative_sections_keep_all_operands_and_sample_references(self):
        survey = {'objects': {name: {'type': 'MESH'} for name in ('A', 'B')}}
        exp = {'steps': [{'id': 'm1', 'kind': 'section_contours', 'objects': ['A', 'B'],
                          'plane': {'point': [0, 0, 0], 'normal': [0, 0, 1]}, 'tolerance': 0.001}],
               'cases': [{'id': 's1', 'measurements': ['m1']}],
               'criteria': [{'id': 'c1', 'step': 'm1', 'type': 'qualitative'}]}
        self.assertTrue(v.expand_qualitative_sections(exp, survey))
        self.assertFalse(v.expand_qualitative_sections(exp, survey))
        self.assertEqual([s['objects'] for s in exp['steps']], [['A'], ['B']])
        self.assertEqual(exp['criteria'][0]['additional_steps'], ['m1-section-2'])
        self.assertEqual(exp['cases'][0]['measurements'], ['m1', 'm1-section-2'])
        for step in exp['steps']:
            self.assertEqual(step['plane']['tolerance'], 0.001)
            v.validate_step(step, survey)

    def test_requirement_repair_changes_only_failed_requirement(self):
        plan = make_plan()
        before = copy.deepcopy(plan['experiments'][1])
        plan['experiments'][0]['criteria'][0]['samples'] = ['missing']
        calls = []

        def revise(req, draft, reason):
            calls.append((req['id'], reason))
            fixed = copy.deepcopy(draft)
            del fixed['experiments'][0]['criteria'][0]['samples']
            return fixed

        repaired = v.repair_requirement_plans(plan, REQS, SURVEY, {}, revise, lambda _: None)
        self.assertEqual(len(calls), 1)
        self.assertIn('available', calls[0][1])
        self.assertEqual(repaired['experiments'][1], before)

    def test_legacy_measurement_audit_key_is_reusable(self):
        legacy = 'measurement:R05:B001-004:vertical'
        canonical = v.audit_defect_key(legacy)
        self.assertRegex(canonical, r'^[a-z0-9_-]{1,96}$')
        self.assertEqual(v.audit_defect_key(canonical), canonical)
        self.assertEqual(v.audit_defect_key(legacy), canonical)
        self.assertNotEqual(v.audit_defect_key(legacy + '-other'), canonical)

    def test_partial_visual_bundle_can_be_resolved_by_structured_evidence(self):
        criterion = {'id': 'interface', 'type': 'qualitative', 'step': 'view',
                     'additional_steps': ['section', 'context']}
        exp = {'domain': 'geometry', 'steps': []}
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            image = folder / 'context.png'
            image.write_bytes(b'context')
            data = {'data': {'measurements': {
                'view': {'status': 'unsupported', 'reason': 'Interface occluded'},
                'section': {'status': 'ok', 'section_status': 'closed'},
                'context': {'status': 'ok', 'image': image.name, 'image_sha256': v.digest(image)},
            }}}
            run = v.Run(folder, None, {})
            samples = [({'id': 'initial'}, data, folder)]
            with patch.object(run, 'model', side_effect=[
                {'verdict': 'PASS', 'reason': 'Claim based on a missing image', 'citations': ['view']},
                {'verdict': 'PASS', 'reason': 'Section resolves the interface', 'citations': ['section']},
            ]) as model:
                self.assertEqual(v.decide(run, exp, criterion, samples, folder)[0], 'PASS')
                _, payload, images = model.call_args_list[0].args
                self.assertEqual(images, [image])
                self.assertEqual(payload['evidence_gaps'], [
                    {'case': 'initial', 'step': 'view', 'reason': 'Interface occluded'}])
                self.assertNotIn('view', payload['allowed_citations'])
                self.assertEqual(model.call_count, 2)

    def test_missing_numeric_measurement_never_goes_to_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            run = v.Run(folder, None, {})
            criterion = {'id': 'width', 'type': 'numeric', 'step': 'width'}
            samples = [({'id': 'initial'}, {'status': 'error', 'reason': 'Unavailable'}, folder)]
            with patch.object(run, 'model') as model:
                self.assertEqual(v.decide(run, {'domain': 'geometry'}, criterion, samples, folder),
                                 ('INCONCLUSIVE', 'initial/width: Unavailable'))
                model.assert_not_called()

    def test_execution_receipt_distinguishes_all_four_mismatch_dimensions(self):
        step = {'id': 'section', 'kind': 'section_contours', 'objects': ['Pin'],
                'plane': {'point': [0, 0, 0], 'normal': [0, 0, 1], 'tolerance': .001}}
        command = {'object': 'Pin', 'channel': 'location', 'axis': 0, 'value': .1}
        case = {'id': 'sample', 'frame': 2, 'inputs': [command]}
        data = {'frame': 2, 'observed_inputs': [{'command': command, 'evaluated_value': .100000001}]}
        self.assertEqual(v.measurement_receipt_gaps(step, case, {'executed_step': step}, data), [])
        wrong = {'executed_step': {'kind': 'mesh', 'objects': ['Sleeve']}}
        data.update(frame=3, observed_inputs=[])
        gaps = v.measurement_receipt_gaps(step, case, wrong, data)
        self.assertEqual([g.split(':', 1)[0] for g in gaps],
                         ['objects', 'feature_selectors', 'quantity', 'frame', "input ('Pin', 'location', 0)"])

    def test_audit_quote_repair_keeps_valid_findings_and_retries_wrong_ids(self):
        run = v.Run(Path('.'), None, {})
        valid = {'quote': REQS[0]['quote'], 'reason': 'Width omitted'}
        bad = {'quote': 'The cube should be visible.', 'reason': 'Visibility omitted'}
        fixed = {**bad, 'quote': REQS[1]['quote']}
        with patch.object(run, 'model', side_effect=[
                {'missing_requirements': [{'id': 'M001', **valid}]},
                {'missing_requirements': [{'id': 'M002', **fixed}]}]) as model:
            actual = v.repair_audit_missing(run, TASK, 'integration', [valid, bad])
        self.assertEqual(actual, [valid, fixed])
        self.assertEqual(model.call_args_list[0].args[1]['invalid_missing_requirements'][0]['row']['id'], 'M002')
        self.assertIn('only the requested', model.call_args.args[1]['validation_error'])

    def test_cad_brep_step_static_and_sampled_overlap(self):
        runtime = v.read(v.ROOT / 'config/runtime.json')
        python = Path(runtime['cad_python'])
        if not python.is_file():
            self.skipTest('Needs the configured FreeCAD Python')
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            lib = str(python.parent.parent / 'lib')
            subprocess.run([str(python), '-c',
                            'import FreeCAD, Part; '
                            's=Part.makeCompound([Part.makeBox(10,10,10), '
                            'Part.makeBox(10,10,10,FreeCAD.Vector(15,0,0))]); '
                            's.exportBrep("fixture.brep"); s.exportStep("fixture.step")'],
                           cwd=root, env={**os.environ, 'LD_LIBRARY_PATH': lib, 'PYTHONPATH': lib},
                           check=True, capture_output=True, timeout=30)
            run = v.Run(directory, None, runtime)
            run.cad_scale = 1000
            matrix = [[int(i == j) for j in range(4)] for i in range(4)]
            reference = {'matrix': matrix, 'mesh_sha256': 'fixture'}
            moved = copy.deepcopy(reference)
            moved['matrix'][0][3] = -.01
            run.cad_reference = {'A': reference, 'B': reference}
            step = {'id': 'overlap', 'objects': ['A', 'B']}
            for suffix in ('brep', 'step'):
                run.cad = {'file': str(directory / f'fixture.{suffix}'), 'mapping': {'A': 0, 'B': 1},
                           'expected': ['A', 'B'], 'rigid': ['A', 'B'], 'accepted': True}
                static = v.cad_measure(run, f'static-{suffix}', run.cad)
                self.assertEqual(static['status'], 'ok', (static, (directory / f'static-{suffix}/cad.log').read_text()))
                self.assertEqual(static['data']['disjoint_aabb_pairs'], 1)
                evidence = {'data': {'mm_per_unit': 1000, 'cad_poses': {'A': reference, 'B': moved}}}
                result = v.cad_sample(run, f'motion-{suffix}', [step], evidence)
                row = result['data']['measurements']['overlap']
                self.assertEqual(row['backend'], 'cad_solid')
                self.assertAlmostEqual(row['value'], 1 / 3)
                self.assertAlmostEqual(row['intersection_m3'], 5e-7)
                evidence['data']['cad_poses']['B'] = {**moved, 'mesh_sha256': 'deformed'}
                rejected = v.cad_sample(run, f'deformed-{suffix}', [step], evidence)
                self.assertIn('local mesh changed', rejected['data']['measurements']['overlap']['reason'])

    def test_requirement_repair_only_replaces_invalid_row(self):
        run = v.Run(Path('.'), None, {})
        bad = {**REQS[1], 'quote': 'The cube should be visible.'}
        with patch.object(run, 'model', side_effect=[{'requirements': REQS}, {'requirements': REQS[1:]}]) as model:
            result = v.repair_invalid_requirements(run, {'task': TASK}, [REQS[0], bad])
        self.assertEqual(result, REQS)
        self.assertIs(result[0], REQS[0])
        payload = model.call_args_list[0].args[1]
        self.assertEqual(payload['invalid_requirements'], [
            {'row': bad, 'errors': ['quote must be an exact contiguous substring of the task']}])
        self.assertIn('only the requested', model.call_args.args[1]['validation_error'])

    def test_measurement_mismatch_repairs_only_affected_criterion(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), None, {})
            exp = make_plan()['experiments'][0]
            exp['steps'].append({'id': 'proxy', 'kind': 'mesh', 'objects': ['Cube']})
            exp['criteria'].append({'id': 'wrong', 'step': 'proxy', 'type': 'qualitative',
                                    'quantity': 'dimension', 'description': 'Width established by direct evidence'})
            replacement = {**exp, 'steps': exp['steps'][:1], 'criteria': [exp['criteria'][0]]}
            frozen = freeze_for_test({'experiments': [exp], 'deferred': []}, REQS[:1])
            phases = []

            def model(phase, payload, images=()):
                phases.append(phase)
                if phase == 'followup':
                    self.assertEqual(payload['mode'], 'measurement_mismatch')
                    self.assertEqual(payload['affected_criterion']['id'], 'wrong')
                    return {'experiment': replacement}
                self.assertEqual(phase, 'followup_audit')
                return {'approved': True, 'issues': []}

            evidence = {'status': 'ok', 'data': {'measurements': {
                'dim': {'status': 'ok', 'value': .002, 'unit': 'm'}, 'proxy': {'status': 'ok'}}}}

            def measure(label, request):
                (run.directory / label).mkdir(parents=True)
                return copy.deepcopy(evidence)

            with patch.object(run, 'model', model), patch.object(run, 'worker', side_effect=measure) as worker:
                v.execute(run, frozen, 'abc', SURVEY, TASK)
            self.assertEqual(phases, ['followup', 'followup_audit'])
            self.assertEqual(worker.call_count, 2)
            report = v.read(run.directory / 'report.json')
            self.assertEqual(report['verdict'], 'PASS')
            original, repair = report['requirements'][0]['experiments']
            good, fixed = original['cases'][0]['decisions']
            self.assertNotIn('original_decision', good)
            self.assertEqual(fixed['original_decision']['verdict'], 'INCONCLUSIVE')
            self.assertEqual(repair['repairs']['criterion'], 'wrong')

    def test_bicycle_explicit_right_side_remains_in_scope(self):
        task = (v.ROOT / 'input/bicycle/task.md').read_text()
        self.assertIn('\u53f3\u4fa7 48 \u9f7f\u524d\u94fe\u8f6e', task)

    def test_series_view_repair_reuses_cases_and_repairs_citations(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), None, {})
            exp = make_plan()['experiments'][1]
            exp['cases'] = [{'id': 'start', 'frame': 1}, {'id': 'end', 'frame': 2}]
            exp['criteria'][0]['scope'] = 'series'
            frozen = freeze_for_test({'experiments': [exp], 'deferred': []}, REQS[1:])
            requests = []

            def worker(label, request):
                requests.append(request)
                folder = run.directory / label
                folder.mkdir(parents=True)
                (folder / 'view.png').write_bytes(b'fixture')
                return {'status': 'ok', 'data': {'frame': request['case']['frame'],
                    'measurement_receipt_version': 1, 'measurements': {'image': {
                        'status': 'ok', 'image': 'view.png', 'executed_step': request['steps'][0]}}}}

            def model(phase, payload, images=()):
                if phase == 'followup':
                    self.assertEqual(payload['mode'], 'view')
                    return {'case': 'end', 'criterion': 'visible', 'step': 'image',
                            'clip': {'point': [0, 0, 0], 'normal': [0, 0, 1]}}
                self.assertEqual([row['case']['id'] for row in payload['samples']], ['start', 'end'])
                if len(requests) == 2:
                    return {'verdict': 'INCONCLUSIVE', 'reason': 'Interior occluded'}
                self.assertEqual(len(images), 3)
                if 'citation_repair' not in payload:
                    return {'verdict': 'PASS', 'reason': 'Visible', 'citations': ['not a reference']}
                return {'verdict': 'PASS', 'reason': 'Visible after section', 'citations': list(payload['images'])}

            with patch.object(run, 'model', model), patch.object(run, 'worker', worker):
                v.execute(run, frozen, 'abc', SURVEY, TASK)
            self.assertEqual(v.read(run.directory / 'report.json')['verdict'], 'PASS')
            self.assertEqual([request['case']['frame'] for request in requests], [1, 2, 2])
            self.assertIn('clip', requests[-1]['steps'][0])

    def test_view_gap_routes_to_audited_numeric_measurement(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), None, {})
            numeric = make_plan()['experiments'][0]
            visual = {**numeric, 'steps': [{'id': 'image', 'kind': 'view', 'objects': ['Cube']}],
                      'criteria': [{'id': 'size', 'step': 'image', 'type': 'qualitative',
                                    'description': 'Meet minimum width of 1 mm'}]}
            frozen = freeze_for_test({'experiments': [visual], 'deferred': []}, REQS[:1])

            def worker(label, request):
                folder = run.directory / label
                folder.mkdir(parents=True)
                if request['steps'][0]['kind'] == 'dimension':
                    return {'status': 'ok', 'data': {'measurements': {
                        'dim': {'status': 'ok', 'value': .002, 'unit': 'm'}}}}
                (folder / 'view.png').write_bytes(b'fixture')
                return {'status': 'ok', 'data': {'measurements': {
                    'image': {'status': 'ok', 'image': 'view.png'}}}}

            def model(phase, payload, images=()):
                if phase == 'review':
                    return {'verdict': 'INCONCLUSIVE', 'reason': 'Projection has no scale'}
                if phase == 'followup_audit':
                    self.assertEqual(payload['repair_mode'], 'visual_to_measurement')
                    return {'approved': True, 'issues': []}
                if payload['mode'] == 'view':
                    return {'case': 'initial', 'criterion': 'size', 'measure': 'Measure actual width along X'}
                self.assertEqual(payload['mode'], 'visual_to_measurement')
                return {'experiment': numeric}

            with patch.object(run, 'model', model), patch.object(run, 'worker', worker):
                v.execute(run, frozen, 'abc', SURVEY, TASK)
            self.assertEqual(v.read(run.directory / 'report.json')['verdict'], 'PASS')

    def test_blender_view_selection_excludes_rendered_output_and_protects_objects(self):
        blender = v.read(v.ROOT / 'config/runtime.json')['blender']
        if not Path(blender).is_file():
            self.skipTest('Needs the configured Blender binary')
        script = f'''
import sys, bpy
sys.path.insert(0, {str(v.ROOT)!r})
from worker import objects, select_view, view_identity
bpy.ops.mesh.primitive_cube_add(location=(0, 4, 0))
bpy.context.object.name = 'Reference'
records = objects()
request = {{'id': 'proof', 'kind': 'view', 'objects': ['Cube'], 'direction': [1, 0, 0],
           'clip': {{'point': [0, 0, 0], 'normal': [1, 0, 0]}}, 'auto_view': {{}},
           'evidence_relation': {{'description': 'Keep both operands whole', 'required': ['Reference'],
                                 'preserve_whole': ['Cube', 'Reference']}}}}
first, _ = select_view(records, request)
assert set(first['objects']) == {{'Cube', 'Reference'}} and 'clip' not in first, first
request['_previous_outputs'] = [first]
second, _ = select_view(records, request)
assert view_identity(first['direction'], None, first['objects']) != view_identity(second['direction'], None, second['objects'])
assert set(second['objects']) == {{'Cube', 'Reference'}} and 'clip' not in second, second
'''
        result = subprocess.run([blender, '--background', '--factory-startup', '--python-exit-code', '1',
                                 '--python-expr', script], capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @staticmethod
    def checklist(data):
        images = data['available_image_ids']
        return {'checklist': [{'id': row['id'], 'objects': ['Cube'], 'measurements': list(data['preflight_catalog']),
                               'images': images, 'missing': []} for row in data['requirements']]}

    def test_model_timeout_retries_are_bounded_and_configurable(self):
        run = v.Run(Path('.'), None, {'model_timeout_retries': 3})
        with patch.object(run, '_model_once', side_effect=[TimeoutError(), TimeoutError(), {'ok': True}]) as attempt:
            self.assertEqual(run.model('plan', {}), {'ok': True})
            self.assertEqual(attempt.call_count, 3)
        with patch.object(run, '_model_once', side_effect=TimeoutError) as attempt:
            with self.assertRaises(TimeoutError):
                run.model('plan', {})
            self.assertEqual(attempt.call_count, 4)
        run.runtime['model_timeout_retries'] = 1
        with patch.object(run, '_model_once', side_effect=TimeoutError) as attempt:
            with self.assertRaises(TimeoutError):
                run.model('plan', {})
            self.assertEqual(attempt.call_count, 2)
        with patch.object(run, '_model_once', side_effect=OSError) as attempt:
            with self.assertRaises(OSError):
                run.model('plan', {})
            attempt.assert_called_once()

    def test_default_model_timeout_retries_continue_until_success(self):
        for runtime in ({}, {'model_timeout_retries': None}):
            run = v.Run(Path('.'), None, runtime)
            with patch.object(v.time, 'sleep') as sleep, patch.object(
                    run, '_model_once', side_effect=[TimeoutError()] * 5 + [{'ok': True}]) as attempt:
                self.assertEqual(run.model('plan', {}), {'ok': True})
                self.assertEqual(attempt.call_count, 6)
                self.assertEqual(sleep.call_count, 5)

    def test_temporary_model_errors_retry_without_using_timeout_budget(self):
        run = v.Run(Path('.'), None, {'model_timeout_retries': 0})
        unavailable = v.TemporaryModelError('HTTP 503')
        with patch.object(v.time, 'sleep') as sleep, patch.object(
                run, '_send_model_request', side_effect=[unavailable] * 6 + [{'ok': True}]):
            self.assertEqual(run.model('plan', {}), {'ok': True})
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [5, 10, 20, 40, 60, 60])

    def test_model_header_and_body_timeouts_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / 'model.json'
            v.write(config, {'base_url': 'http://localhost', 'api_key': 'example', 'model': 'fixture'})
            run = v.Run(root, None, {'wire_api': 'responses', 'model_timeout': 1200}, config)
            with patch.object(v.urllib.request, 'urlopen', side_effect=TimeoutError) as open_url:
                with self.assertRaisesRegex(TimeoutError, 'response headers'):
                    run._send_model_request('plan', {}, ())
                self.assertEqual(open_url.call_args.kwargs['timeout'], 300)
            response = MagicMock()
            response.__enter__.return_value = response
            response.read.side_effect = TimeoutError
            with patch.object(v.urllib.request, 'urlopen', return_value=response):
                with self.assertRaisesRegex(TimeoutError, 'response body'):
                    run._send_model_request('plan', {}, ())
            response.fp.raw._sock.settimeout.assert_called_once_with(1200)
            for index, stage in enumerate(('headers', 'body'), 1):
                timing = v.read(root / 'model' / f'{index:04d}-plan.timing.json')
                self.assertEqual(timing['timeout_stage'], stage)

    def test_worker_timeout_preserves_log_and_retries(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), Path('fixture.blend'), {'blender': 'blender', 'worker_timeout': 360})

            def blender(command, **kwargs):
                self.assertEqual(kwargs['timeout'], 360)
                if not (run.directory / 'survey/blender.timeout.log').exists():
                    kwargs['stdout'].write(b'first attempt')
                    raise subprocess.TimeoutExpired(command, 360)
                v.write(Path(command[-1]), {'frame': 1})

            with patch.object(v.subprocess, 'run', side_effect=blender) as attempt:
                self.assertEqual(run.worker('survey', {'mode': 'inspect'})['status'], 'ok')
                self.assertEqual(attempt.call_count, 2)
            self.assertEqual((run.directory / 'survey/blender.timeout.log').read_bytes(), b'first attempt')

    def test_experiment_worker_keeps_partial_samples_without_retrying(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), Path('fixture.blend'), {'blender': 'blender', 'worker_timeout': 600})

            def blender(command, **kwargs):
                self.assertEqual(kwargs['timeout'], 600)
                v.write(Path(command[-1]).with_name('s1.json'), {'status': 'ok'})
                raise subprocess.TimeoutExpired(command, 600)

            label = 'experiment-workers/width/fixture'
            with patch.object(v.subprocess, 'run', side_effect=blender) as attempt:
                self.assertEqual(run.worker(label, {'mode': 'cases', 'cases': []})['status'], 'timeout')
                attempt.assert_called_once()
            self.assertEqual(v.read(run.directory / label / 's1.json'), {'status': 'ok'})

    def test_large_plan_resumes_completed_batches_then_audits_full_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), None, {'project_rules': {}, 'planning_batch_size': 1})
            plan = make_plan()
            calls = []
            timeout = True

            def model(phase, data, images=()):
                nonlocal timeout
                if phase == 'requirements':
                    return {'requirements': REQS}
                if phase == 'evidence_checklist':
                    return self.checklist(data)
                if phase == 'audit':
                    self.assertEqual(data['audit_scope'], 'requirement')
                    self.assertEqual(len(data['requirements']), 1)
                    self.assertEqual(len(data['compiled_cases']), 1)
                    return {'approved': True, 'issues': []}
                if data['planning_stage'] == 'discovery':
                    calls.append('discovery')
                    return {'probes': []}
                key = data['requirements'][0]['id']
                calls.append(key)
                if key == 'view' and timeout:
                    timeout = False
                    raise TimeoutError('batch stopped')
                return {'plan': {'deferred': [], 'experiments': [
                    row for row in plan['experiments'] if row['requirement'] == key]}}

            with patch.object(run, 'model', model), patch.object(run, 'worker', return_value={'status': 'ok'}):
                with self.assertRaises(TimeoutError):
                    v.build_plan(run, TASK, {**SURVEY, 'frame': 1}, {}, 1)
                frozen = v.build_plan(run, TASK, {**SURVEY, 'frame': 1}, {}, 1)
            self.assertEqual(calls, ['discovery', 'width', 'view', 'view'])
            self.assertEqual(len(frozen['compiled_cases']), 2)

    def test_audit_repairs_only_targeted_batch_with_checklist(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), None, {'project_rules': {}, 'planning_batch_size': 1})
            plan = make_plan()
            calls = []
            overview_calls = 0
            audited = []

            def worker(label, request):
                folder = run.directory / label
                folder.mkdir(parents=True)
                values = {}
                for step in request['steps']:
                    name = f'{step["id"]}.png'
                    (folder / name).touch()
                    values[step['id']] = {'status': 'ok', 'image': name}
                return {'status': 'ok', 'data': {'measurements': values}}

            def model(phase, data, images=()):
                nonlocal overview_calls
                if phase == 'requirements':
                    return {'requirements': REQS}
                if phase == 'evidence_checklist':
                    self.assertFalse(images)
                    return self.checklist(data)
                if phase == 'audit':
                    if data['requirements'][0]['id'] == 'width':
                        return {'approved': True, 'issues': []}
                    audited.append(data['plan'])
                    return ({'approved': False, 'issues': [{'targets': ['B002-001'], 'reason': 'Fix view'}]}
                            if len(audited) == 1 else {'approved': True, 'issues': []})
                if data['planning_stage'] == 'discovery':
                    return {'probes': [{'case': {'id': 'views', 'frame': 1}, 'steps': [
                        {'id': f'view{i}', 'kind': 'view', 'objects': ['Cube']} for i in range(8)]}]}
                key = data['requirements'][0]['id']
                calls.append(key)
                if key == 'width':
                    overview_calls += 1
                    if overview_calls == 1:
                        return {'plan': {}}
                    self.assertEqual(len(images), 9)
                    self.assertEqual(v.read(run.directory / 'planning-checkpoint.json')['format_retries'], 1)
                exp = next(row for row in plan['experiments'] if row['requirement'] == key)
                if 'audit_feedback' in data:
                    self.assertEqual(data['previous_batch']['experiments'][0]['id'], 'B002-001')
                    exp = dict(exp, purpose='Revised view')
                return {'plan': {'experiments': [exp], 'deferred': []}}

            with patch.object(run, 'model', model), patch.object(run, 'worker', worker):
                v.build_plan(run, TASK, {**SURVEY, 'frame': 1}, {}, 1)
            self.assertEqual(calls, ['width', 'width', 'view', 'view'])
            self.assertEqual(len(audited), 2)
            self.assertEqual(audited[1]['experiments'][0]['purpose'], 'Revised view')

    def test_batch_audit_repair_budgets_are_independent(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), None, {'project_rules': {}, 'planning_batch_size': 1})
            plans = make_plan()['experiments']
            reviews = []

            def model(phase, data, images=()):
                if phase == 'requirements':
                    return {'requirements': REQS}
                if phase == 'evidence_checklist':
                    return self.checklist(data)
                if phase == 'audit':
                    slot = data['batch_number']
                    reviews.append(slot)
                    if slot is not None and reviews.count(slot) <= 3:
                        return {'approved': False, 'issues': [{'defect_key': 'readback', 'targets': [],
                                                              'reason': f'Local defect {reviews.count(slot)}'}]}
                    if slot is None and reviews.count(None) == 1:
                        return {'approved': False, 'issues': [{'defect_key': 'readback',
                                                              'targets': ['width', 'view'],
                                                              'reason': 'Cross-batch conflict'}]}
                    if slot == 1 and reviews.count(1) == 5:
                        return {'approved': False, 'issues': [{'defect_key': 'coverage', 'targets': ['width'],
                                                              'reason': 'New local defect'}]}
                    return {'approved': True, 'issues': []}
                if data['planning_stage'] == 'discovery':
                    return {'probes': []}
                key = data['requirements'][0]['id']
                return {'plan': {'deferred': [], 'experiments': [e for e in plans if e['requirement'] == key]}}

            with patch.object(run, 'model', model), patch.object(run, 'worker', return_value={'status': 'ok'}):
                frozen = v.build_plan(run, TASK, {**SURVEY, 'frame': 1}, {}, 1)
            self.assertEqual(reviews, [1, 1, 1, 1, 2, 2, 2, 2])
            checkpoint = v.read(run.directory / 'planning-checkpoint.json')
            self.assertEqual(checkpoint['audit_repair_rounds'], 6)
            self.assertEqual({scope: [row['count'] for row in defects.values()]
                              for scope, defects in checkpoint['audit_defects'].items()},
                             {'batch:1': [3], 'batch:2': [3]})
            self.assertEqual(set(frozen['batch_audits']), {'0', '1'})

    def test_batch_evidence_only_sends_selected_images_and_summaries(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            folder = directory / 'preflight/001'
            folder.mkdir(parents=True)
            steps = [{'id': f'view{i}', 'kind': 'view', 'objects': ['Cube']} for i in range(6)]
            values = {}
            for step in steps:
                image = f'{step["id"]}.png'
                if step['id'] != 'view0':
                    (folder / image).touch()
                values[step['id']] = {'status': 'ok', 'image': image, 'verbose_diagnostics': [1, 2]}
            preflight = [{'request': {'case': {'frame': 1}, 'steps': steps}, 'result': {
                'status': 'ok', 'data': {'measurements': values}}}]
            survey = {'objects': {**SURVEY['objects'], **{f'Other{i}': {} for i in range(20)}}}
            catalog = v.batch_evidence(directory, survey, preflight, REQS[:1])
            self.assertEqual(catalog['available_image_ids'], [f'001/view{i}' for i in range(1, 6)])
            self.assertNotIn('.png', json.dumps(catalog))
            choice = self.checklist({**catalog, 'requirements': REQS[:1]})['checklist']
            choice[0]['images'] = ['001/view5']
            compact, summary, sent = v.batch_evidence(directory, survey, preflight, REQS[:1], choice)
            self.assertEqual(list(compact['objects']), ['Cube'])
            self.assertEqual(sent, [folder / 'view5.png'])
            self.assertEqual(summary['001/view5']['result'], {'status': 'ok'})
            self.assertEqual({key: row['image_attachment'] for key, row in summary.items()
                              if 'image_attachment' in row}, {'001/view5': 'preflight/001/view5.png'})
            for invalid in ('001/view0', 'preflight/001/view5.png', '001/view5|preflight/001/view5.png'):
                choice[0]['images'] = [invalid]
                with self.assertRaisesRegex(ValueError, 'Unknown checklist images ID'):
                    v.batch_evidence(directory, survey, preflight, REQS[:1], choice)

    def test_embedded_motion_requires_hash_and_records_evaluated_pose(self):
        runtime = v.read(v.ROOT / 'config/runtime.json')
        if not Path(runtime['blender']).is_file() or not shutil.which('bwrap'):
            self.skipTest('Needs the configured Blender binary and bubblewrap')
        source = ('import bpy\n'
                  'def cad_motion_update():\n'
                  '    obj = bpy.data.objects["Cube"]\n'
                  '    obj.location.x = obj["stroke"]\n')
        signature = hashlib.sha256(source.encode()).hexdigest()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            blend = path / 'motion.blend'
            expr = ('import bpy; obj=bpy.data.objects["Cube"]; obj["stroke"]=0.0; '
                    'obj.id_properties_ui("stroke").update(min=0,max=3,description="Test stroke"); '
                    'text=bpy.data.texts.new("CAD Motion.py"); '
                    f'text.write({source!r}); text.use_module=True; '
                    f'bpy.ops.wm.save_as_mainfile(filepath={str(blend)!r})')
            subprocess.run([runtime['blender'], '-b', '--factory-startup', '--python-exit-code', '1',
                            '--python-expr', expr], check=True, capture_output=True, timeout=30)
            request = {'mode': 'case', 'case': {'frame': 1, 'inputs': [
                {'object': 'Cube', 'channel': 'property', 'property': 'stroke', 'value': 2}]},
                'steps': [{'id': 'p', 'kind': 'pose', 'objects': ['Cube']}]}
            run = v.Run(path, blend, runtime)
            survey = run.worker('survey', {'mode': 'inspect'})['data']
            self.assertEqual(survey['motion_source'], {'embedded_sha256': signature, 'enabled': False})
            self.assertEqual(survey['objects']['Cube']['property_metadata']['stroke']['max'], 3)
            self.assertEqual(run.worker('disabled', request)['data']['measurements']['p']['translation_m'][0], 0)
            wrong = v.Run(path, blend, runtime, motion_sha256='0' * 64)
            self.assertEqual(wrong.worker('wrong', request)['status'], 'error')
            self.assertIn('does not match', (path / 'wrong/blender.log').read_text())
            trusted = v.Run(path, blend, runtime, motion_sha256=signature)
            result = trusted.worker('trusted', request)
            self.assertEqual(result['status'], 'ok', (path / 'trusted/blender.log').read_text())
            self.assertEqual(result['data']['measurements']['p']['translation_m'][0], 2)

    def test_planning_resume_and_audited_requirement_repair(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), None, {'project_rules': {}})
            plan = make_plan()
            phases = []
            surveys = []
            fail_once = True

            def model(phase, data, images=()):
                nonlocal fail_once
                phases.append(phase)
                if phase == 'requirements':
                    return {'requirements': REQS[1:] if 'missing_requirements' in data else REQS[:1]}
                if phase == 'evidence_checklist':
                    return self.checklist(data)
                if phase == 'plan':
                    if data['planning_stage'] == 'discovery':
                        return {'probes': []}
                    if fail_once:
                        fail_once = False
                        raise TimeoutError('fixture timeout')
                    return {'plan': plan if len(data['requirements']) == 2 else
                            {**plan, 'experiments': plan['experiments'][:1]}}
                if 'invalid_missing_requirements' in data:
                    return {'missing_requirements': [{'id': 'M001', 'quote': REQS[1]['quote'],
                                                     'reason': 'Visibility was omitted'}]}
                if len(data['requirements']) == 1 and phases.count('requirements') == 1:
                    return {'approved': False, 'issues': [], 'missing_requirements': [
                        {'quote': 'The cube should be visible.', 'reason': 'Visibility was omitted'}]}
                return {'approved': True, 'issues': []}

            def worker(label, request):
                surveys.append(label)
                return {'status': 'ok', 'data': {'measurements': {}}}

            with patch.object(run, 'model', model), patch.object(run, 'worker', worker):
                with self.assertRaises(TimeoutError):
                    v.build_plan(run, TASK, {**SURVEY, 'frame': 1}, {}, 1)
                result = v.build_plan(run, TASK, {**SURVEY, 'frame': 1}, {}, 1)
            self.assertEqual(phases, ['requirements', 'plan', 'evidence_checklist', 'plan', 'plan', 'audit', 'audit',
                                      'requirements', 'evidence_checklist', 'plan', 'audit', 'audit'])
            self.assertEqual(surveys, ['preflight/001'])
            self.assertEqual(result['requirements'], REQS)

    def test_flow_compiles_isolated_control_and_grid_samples(self):
        flow = [
            {'id': 'init', 'op': 'reset', 'frame': 1},
            {'id': 'hold', 'op': 'set_inputs', 'inputs': [{**Y, 'value': 4}]},
            {'id': 'grid', 'op': 'sweep', 'axes': [{**X, 'values': [0, 1]},
                                                   {'target': 'frame', 'values': [2, 3]}]},
            {'id': 'baseline', 'op': 'sample'},
            {'id': 'release', 'op': 'release_inputs', 'inputs': [Y]},
            {'id': 'phase', 'op': 'set_frame', 'frame': 8},
            {'id': 'final', 'op': 'sample'},
        ]
        cases = v.compile_flow(flow, SURVEY)
        self.assertEqual([c['id'] for c in cases], ['grid-001', 'grid-002', 'grid-003', 'grid-004', 'baseline', 'final'])
        self.assertEqual([c['frame'] for c in cases], [2, 3, 2, 3, 1, 8])
        self.assertEqual(cases[2]['inputs'], [{**Y, 'value': 4}, {**X, 'value': 1}])
        self.assertEqual(cases[4]['inputs'], [{**Y, 'value': 4}])
        self.assertEqual(cases[5]['inputs'], [])
        flow[2]['mode'] = 'zip'
        self.assertEqual([c['sweep_values'] for c in v.compile_flow(flow, SURVEY)[:2]], [[0, 2], [1, 3]])
        flow[2]['mode'] = 'product'
        flow[2]['axes'][0]['values'] = list(range(100))
        with self.assertRaisesRegex(ValueError, 'budget'):
            v.compile_flow(flow, SURVEY)

    def test_flow_rejects_unsupported_action_and_missing_criterion_measurement(self):
        with self.assertRaisesRegex(ValueError, 'Invalid flow node'):
            v.compile_flow([{'id': 'init', 'op': 'reset', 'frame': 1},
                            {'id': 'load', 'op': 'apply_force'}], SURVEY)
        plan = make_plan()
        exp = plan['experiments'][0]
        exp.pop('cases')
        exp['steps'].append({'id': 'pose', 'kind': 'pose', 'objects': ['Cube']})
        exp['flow'] = [{'id': 'init', 'op': 'reset', 'frame': 1},
                       {'id': 'initial', 'op': 'sample', 'measurements': ['pose']}]
        with self.assertRaisesRegex(ValueError, 'needs missing measurements'):
            v.validate_plan(plan, REQS, SURVEY, {})

    def test_threshold_units(self):
        plan = make_plan()
        survey = {'objects': {'Cube': {}}}
        v.validate_plan(plan, REQS, survey, {})
        plan['experiments'][0]['criteria'][0]['threshold'] = 1
        with self.assertRaisesRegex(ValueError, 'Threshold is not directly supported'):
            v.validate_plan(plan, REQS, survey, {})
        self.assertEqual(list(v.source_quantities('宽度不小于12 mm', '2 mm')), [])
        self.assertEqual(list(v.source_quantities('宽度不小于12毫米', '12毫米')), [(.012, 'm')])

    def test_full_travel_sampling_requires_endpoints_and_bounded_gaps(self):
        exp = {'travel_sampling': {'axis': {'target': 'frame'}, 'start': 1, 'end': 5,
                                   'max_gap': 2, 'basis': 'Fixture animation range'}}
        cases = [{'frame': frame} for frame in (1, 3, 5)]
        self.assertEqual(v.travel_sampling(exp, cases)['observed_max_gap'], 2)
        with self.assertRaisesRegex(ValueError, 'maximum gap'):
            v.travel_sampling(exp, [{'frame': frame} for frame in (1, 2, 5)])
        with self.assertRaisesRegex(ValueError, 'endpoints'):
            v.travel_sampling(exp, [{'frame': frame} for frame in (1, 2, 3)])

    def test_continuous_and_dynamics_do_not_pass_without_proof(self):
        runtime = {'project_rules': {}}
        measure = {'status': 'ok', 'data': {'measurements': {'dim': {'status': 'ok', 'value': 2, 'unit': 'm'}}}}
        for domain, coverage in [('dynamics', 'sampled'), ('geometry', 'continuous')]:
            with self.subTest(domain=domain, coverage=coverage), tempfile.TemporaryDirectory() as root:
                run = v.Run(Path(root), None, runtime)
                exp = make_plan()['experiments'][0]
                exp.update(domain=domain, coverage=coverage)

                def worker(label, request):
                    (run.directory / label).mkdir(parents=True)
                    return measure

                frozen = freeze_for_test({'deferred': [], 'experiments': [exp]}, REQS[:1])
                with patch.object(run, 'worker', worker):
                    v.execute(run, frozen, 'abc')
                self.assertEqual(v.read(run.directory / 'report.json')['verdict'], 'INCONCLUSIVE')

    def test_series_supplement_preserves_primary_failure(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), None, {})
            exp = copy.deepcopy(make_plan()['experiments'][0])
            exp['cases'].append({'id': 'end', 'frame': 3})
            exp['supplemental_flow'] = [{'id': 'init', 'op': 'reset', 'frame': 2},
                                        {'id': 'mid', 'op': 'sample', 'after': 'initial'}]
            exp['criteria'] = [{'id': key, 'step': 'dim', 'type': 'qualitative', 'scope': 'series',
                                'description': key} for key in ('defect', 'ambiguous')]

            def worker(label, request):
                (run.directory / label).mkdir(parents=True)
                return {'status': 'ok', 'data': {'measurements': {'dim': {'status': 'ok', 'value': 2, 'unit': 'm'}}}}

            def review(phase, data, images):
                samples = [row['case']['id'] for row in data['samples']]
                if len(samples) == 3:
                    self.assertEqual(samples, ['initial', 'mid', 'end'])
                    verdict = 'PASS'
                else:
                    verdict = 'FAIL' if data['criterion']['id'] == 'defect' else 'INCONCLUSIVE'
                return {'verdict': verdict, 'reason': 'Fixture response', 'citations': ['dim']}

            frozen = freeze_for_test({'deferred': [], 'experiments': [exp]}, REQS[:1])
            with patch.object(run, 'worker', worker), patch.object(run, 'model', review):
                v.execute(run, frozen, 'abc')
            report = v.read(run.directory / 'report.json')
            decisions = report['requirements'][0]['experiments'][0]['series_decisions']
            self.assertEqual([item['verdict'] for item in decisions], ['FAIL', 'PASS'])
            self.assertEqual(report['verdict'], 'FAIL')

    def test_deferred_triage_removes_only_audited_extra_gate_and_reports_input(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), None, {})
            plan = make_plan()
            plan['experiments'] = plan['experiments'][:1]
            plan['deferred'] = [{'id': 'width', 'reason': 'Extra fatigue test'},
                                {'id': 'view', 'reason': 'Reference image unavailable'}]
            frozen = freeze_for_test(plan, REQS)

            def model(phase, data):
                if phase == 'scope_review':
                    return {'approved': True, 'issues': []}
                self.assertEqual(data['mode'], 'triage')
                route = ({'route': 'scope_review', 'basis': 'Only width is required'}
                         if data['requirement']['id'] == 'width' else
                         {'route': 'user_input', 'basis': 'Reference is external', 'input': 'One reference image'})
                return {'gaps': [dict(route, index=0)]}

            def worker(label, request):
                (run.directory / label).mkdir(parents=True)
                return {'status': 'ok', 'data': {'measurements': {
                    'dim': {'status': 'ok', 'value': .002, 'unit': 'm'}}}}

            with patch.object(run, 'model', model), patch.object(run, 'worker', worker):
                v.execute(run, frozen, 'abc', SURVEY, TASK)
            width, view = v.read(run.directory / 'report.json')['requirements']
            self.assertEqual(width['verdict'], 'PASS')
            self.assertEqual(width['excluded_deferrals'], ['Extra fatigue test'])
            self.assertEqual(view['verdict'], 'INCONCLUSIVE')
            self.assertEqual(view['gap_triage'][0]['input'], 'One reference image')

    def test_deferred_followup_is_audited_executed_and_reused(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), None, {})
            plan = {'experiments': [], 'deferred': [{'id': 'width', 'reason': 'Width not measured'}]}
            frozen = freeze_for_test(plan, REQS[:1])

            def model(phase, data):
                if phase == 'followup':
                    if data['mode'] == 'triage':
                        return {'gaps': [{'index': 0, 'route': 'collect', 'basis': 'Width is measurable'}]}
                    self.assertEqual(data['mode'], 'deferred')
                    exp = make_plan()['experiments'][0]
                    exp['steps'][0]['kind'] = 'unsupported_dimension'
                    return {'experiment': exp}
                if phase == 'followup_format':
                    self.assertEqual(data['issue']['path'], ['experiment', 'steps', 0])
                    return {'replacement': {**data['current'], 'kind': 'dimension'}}
                self.assertEqual(phase, 'followup_audit')
                self.assertEqual(data['experiment']['steps'], make_plan()['experiments'][0]['steps'])
                return {'approved': True, 'issues': []}

            def worker(label, request):
                (run.directory / label).mkdir(parents=True)
                return {'status': 'ok', 'data': {'measurements': {
                    'dim': {'status': 'ok', 'value': .002, 'unit': 'm'}}}}

            with patch.object(run, 'model', side_effect=model) as models, patch.object(run, 'worker', side_effect=worker) as workers:
                for _ in range(2):
                    v.execute(run, frozen, 'abc', SURVEY, TASK)
                self.assertEqual(models.call_count, 4)
                self.assertEqual(workers.call_count, 1)
            report = v.read(run.directory / 'report.json')
            self.assertEqual(report['verdict'], 'PASS')
            self.assertEqual(report['requirements'][0]['resolved_deferrals'], ['Width not measured'])

    def test_local_format_repair_preserves_other_steps_and_cases(self):
        exp = make_plan()['experiments'][0]
        exp['steps'].append({'id': 'invalid', 'kind': 'distance', 'objects': ['Cube']})
        exp['flow'] = []
        original_steps = copy.deepcopy(exp['steps'])
        original_cases = copy.deepcopy(exp['cases'])
        trace = []
        def revise(data):
            if data['issue'].get('remove_one_of'):
                return {'remove': 'flow'}
            return {'replacement': {**data['current'], 'kind': 'mesh'}}

        answer = v.repair_followup_format({'experiment': exp}, 'deferred', SURVEY, revise, trace, {})
        self.assertEqual(answer['experiment']['steps'][0], original_steps[0])
        self.assertEqual(answer['experiment']['steps'][1], {**original_steps[1], 'kind': 'mesh'})
        self.assertEqual(answer['experiment']['cases'], original_cases)
        self.assertEqual(len(trace), 2)
        with self.assertRaisesRegex(ValueError, 'format repair exhausted'):
            v.repair_followup_format({}, 'view', SURVEY, lambda _: {'experiment': {}}, [], {})

    def test_section_plane_validation(self):
        survey = {'objects': {'Cube': {'type': 'MESH'}}}
        step = {'id': 'section', 'kind': 'section_contours', 'objects': ['Cube'],
                'plane': {'point': [0, 0, 0], 'normal': [0, 1, 0], 'tolerance': 1e-6}}
        v.validate_step(step, survey)
        step['plane']['normal'] = [0, 0, 0]
        with self.assertRaisesRegex(ValueError, 'nonzero normal'):
            v.validate_step(step, survey)

    def test_split_gap_tries_alternative_after_unsupported_and_keeps_probe(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), None, {})
            plan = {'experiments': [], 'deferred': [{'id': 'width', 'reason': 'Width and reference'}]}
            frozen = freeze_for_test(plan, REQS[:1])
            exp = make_plan()['experiments'][0]
            attempted = []

            def model(phase, data):
                if phase in ('scope_review', 'followup_audit'):
                    return {'approved': True, 'issues': []}
                if data['mode'] == 'triage':
                    return {'gaps': [
                        {'index': 0, 'question': 'Width missing', 'route': 'collect', 'basis': 'Measure cube'},
                        {'index': 0, 'question': 'Reference missing', 'route': 'user_input',
                         'basis': 'External reference', 'input': 'Reference dimension'}]}
                self.assertEqual(data['deferred'], ['Width missing'])
                attempted.append(data['previous'][:])
                if not data['previous']:
                    return {'unsupported': 'First method cannot locate the surface'}
                if len(data['previous']) == 1:
                    return {'probe': {'case': exp['cases'][0], 'steps': exp['steps']}}
                self.assertEqual(data['previous'][-1]['evidence']['data']['measurements']['dim']['value'], .002)
                return {'experiment': exp}

            def worker(label, request):
                (run.directory / label).mkdir(parents=True)
                return {'status': 'ok', 'data': {'measurements': {
                    'dim': {'status': 'ok', 'value': .002, 'unit': 'm'}}}}

            with patch.object(run, 'model', model), patch.object(run, 'worker', side_effect=worker) as workers:
                v.execute(run, frozen, 'abc', SURVEY, TASK)
                self.assertEqual(workers.call_count, 2)
            row = v.read(run.directory / 'report.json')['requirements'][0]
            self.assertEqual(len(attempted), 3)
            self.assertEqual(row['resolved_deferrals'], ['Width missing'])
            self.assertEqual(row['deferred'], ['Reference missing'])
            self.assertTrue((run.directory / row['diagnostic_probes'][0]['checkpoint']).is_file())
            self.assertEqual(row['verdict'], 'INCONCLUSIVE')

    def test_series_followup_rejudges_using_new_worker_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), None, {})
            exp = make_plan()['experiments'][0]
            exp['cases'].append({'id': 'end', 'frame': 3})
            exp['criteria'] = [{'id': 'motion', 'step': 'dim', 'type': 'qualitative', 'scope': 'series',
                                'description': 'Check intermediate response'}]
            frozen = freeze_for_test({'experiments': [exp], 'deferred': []}, REQS[:1])

            def model(phase, data, images=()):
                if phase == 'followup':
                    return {'supplemental_cases': [{'id': 'mid', 'frame': 2, 'after': 'initial'}],
                            'criterion_samples': {'motion': ['mid']}}
                frames = [row['measurements']['dim']['value'] for row in data['samples']]
                return {'verdict': 'PASS' if frames == [1, 2, 3] else 'INCONCLUSIVE',
                        'reason': 'Intermediate response', 'citations': ['dim']}

            def worker(label, request):
                (run.directory / label).mkdir(parents=True)
                return {'status': 'ok', 'data': {'measurements': {'dim': {
                    'status': 'ok', 'value': request['case']['frame'], 'unit': 'm'}}}}

            with patch.object(run, 'model', model), patch.object(run, 'worker', worker):
                v.execute(run, frozen, 'abc', SURVEY, TASK)
            report = v.read(run.directory / 'report.json')
            self.assertEqual(report['verdict'], 'PASS')
            decision = report['requirements'][0]['experiments'][0]['series_decisions'][0]
            self.assertEqual(decision['adaptive_decisions'][0]['samples'], ['initial', 'mid', 'end'])

    def test_failed_measurement_recovers_through_reusable_probes(self):
        with tempfile.TemporaryDirectory() as root:
            run = v.Run(Path(root), None, {})
            exp = make_plan()['experiments'][0]
            frozen = freeze_for_test({'experiments': [exp], 'deferred': []}, REQS[:1])
            survey = {'objects': {'Cube': {**SURVEY['objects']['Cube'], 'type': 'MESH'}}}
            methods = []

            def model(phase, payload):
                if phase == 'followup_audit':
                    self.assertEqual(payload['criterion']['threshold'], .001)
                    self.assertEqual(len(payload['prior_evidence']), 4)
                    return {'approved': True, 'issues': []}
                self.assertEqual(payload['criterion']['id'], 'size')
                previous = [item for item in payload['previous'] if 'probe_definition' in item]
                if not previous:
                    method, step, case = 'locate_feature', {'kind': 'mesh'}, {'frame': 1}
                elif len(previous) == 1:
                    x = previous[-1]['evidence']['data']['measurements']['probe']['feature_x']
                    method, step, case = 'section', {'kind': 'section_contours',
                        'plane': {'point': [x, 0, 0], 'normal': [1, 0, 0], 'tolerance': 1e-6}}, {'frame': 1}
                elif len(previous) == 2:
                    self.assertEqual(previous[-1]['evidence']['data']['measurements']['probe']['section_status'], 'closed')
                    method, step, case = 'motion_sample', {'kind': 'pose'}, {'frame': 2, 'inputs': [{**X, 'value': 1}]}
                else:
                    readbacks = previous[-1]['evidence']['data']['observed_inputs']
                    self.assertEqual(readbacks[0]['evaluated_value'], 1)
                    return {'experiment': exp, 'method': 'measure', 'basis': 'Retest width at the original state'}
                methods.append(method)
                return {'method': method, 'basis': 'Resolve the next evidence gap', 'probe': {
                    'case': {'id': 'sample', **case}, 'steps': [{'id': 'probe', 'objects': ['Cube'], **step}]}}

            def worker(label, request):
                (run.directory / label).mkdir(parents=True, exist_ok=True)
                step = request['steps'][0]
                values = {'mesh': {'feature_x': .25}, 'section_contours': {'section_status': 'closed'},
                          'pose': {'translation_m': [1, 0, 0]}, 'dimension': {'value': .002, 'unit': 'm'}}
                value = ({'status': 'error', 'reason': 'Feature unresolved'} if label.startswith('experiments/width/')
                         else {'status': 'ok', **values[step['kind']]})
                return {'status': 'ok', 'data': {'measurements': {step['id']: value},
                    'observed_inputs': [{'command': cmd, 'evaluated_value': cmd['value']}
                                        for cmd in request['case'].get('inputs', [])]}}

            with patch.object(run, 'model', model), patch.object(run, 'worker', worker):
                v.execute(run, frozen, 'abc', survey, TASK)
            row = v.read(run.directory / 'report.json')['requirements'][0]
            self.assertEqual(methods, ['locate_feature', 'section', 'motion_sample'])
            self.assertEqual(row['verdict'], 'PASS')
            decision = row['experiments'][0]['cases'][0]['decisions'][0]
            self.assertEqual(decision['original_decision']['verdict'], 'INCONCLUSIVE')

    def test_cli_blender_and_responses(self):
        runtime = v.read(v.ROOT / 'config/runtime.json')
        if not Path(runtime['blender']).is_file() or runtime['wire_api'] != 'responses':
            self.skipTest('Needs the configured Blender binary and Responses protocol')
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                text = body['instructions']
                data = json.loads(body['input'][0]['content'][0]['text'].split('\n', 1)[1])
                if text.startswith('Independently audit the proposed minimum evidence'):
                    data['_phase'] = 'evidence_audit'
                calls.append(data)
                if text.startswith('You extract'):
                    answer = {'requirements': REQS}
                elif 'excluded_categories' in data:
                    answer = {'decisions': [{'id': row['id'], 'action': 'keep'} for row in data['requirements']]}
                elif 'preflight_catalog' in data:
                    answer = VerifierTests.checklist(data)
                elif text.startswith('Before designing experiments'):
                    answer = {'contracts': [{'id': req['id'], 'obligations': [{
                        'id': 'o1', 'check': 'semantic', 'objects': ['Cube'], 'feature': req['question'],
                        'counterexample': 'Requirement not met', 'method': 'Inspect the measured result',
                        'condition': 'Use the evaluated fixture'}]} for req in data['requirements']]}
                elif text.startswith('Independently audit the proposed minimum evidence'):
                    contract = data['acceptance_contract']
                    answer = {'requirement': data['requirement']['id'], 'approved': True, 'issues': [],
                              'obligations': [{'id': row['id'], 'adequate': True,
                                  'positive_observation': 'Required feature is present',
                                  'counterexample_observation': 'Required feature is absent',
                                  'reason': 'Directly distinguishes the stated counterexample'}
                                  for row in contract['obligations']]}
                elif 'remaining_probes' in data:
                    if data['remaining_probes'] == 4:
                        answer = {'probe_forms': [{'sequence': [
                            {'op': 'reset', 'frame': 1},
                            {'op': 'sweep', 'axes': [{**X, 'values': [0, 1]}]}],
                            'measurements': [{'action': 'pose', 'objects': ['Cube'], 'parameters': {}},
                                             {'action': 'pose', 'objects': ['Unknown probe part']}]}]}
                    else:
                        plan = make_plan()
                        exp = plan['experiments'][0]
                        exp.pop('cases')
                        exp['steps'].append({'id': 'pose', 'kind': 'pose', 'objects': ['Cube']})
                        exp['sequence'] = [{'op': 'reset', 'frame': 1},
                                           {'op': 'sample', 'measurements': [1]},
                                           {'op': 'sweep', 'axes': [{**X, 'values': [0, 1]}],
                                            'measurements': [2]}]
                        exp['criteria'][0]['samples'] = [2]
                        exp['criteria'].append({'id': 'shape', 'type': 'qualitative', 'step': 'dim',
                                                'samples': [2], 'description': 'Confirm the measured width'})
                        for form in plan['experiments']:
                            form.pop('id')
                            if 'cases' in form:
                                form['states'] = [{'frame': case['frame']} for case in form.pop('cases')]
                            checks = form.pop('criteria')
                            checks[0]['contract_checks'] = ['o1']
                            form['measurements'] = [
                                {'action': step['kind'], 'objects': step['objects'],
                                 'parameters': {k: val for k, val in step.items() if k not in ('id', 'kind', 'objects')},
                                 'checks': [{k: val for k, val in check.items() if k not in ('id', 'step')}
                                            for check in checks if check['step'] == step['id']]}
                                for step in form.pop('steps')]
                        answer = {'experiment_forms': plan['experiments'], 'deferred': []}
                elif text.startswith('Audit'):
                    answer = {'approved': True, 'issues': []}
                elif data.get('mode') == 'deferred':
                    answer = {'method': 'section', 'basis': 'Measure the same cube at the same state', 'probe_form': {
                        'states': [{'frame': 1}],
                        'measurements': [{'action': 'section_contours', 'objects': ['Cube'], 'parameters': {
                            'plane': {'point': [0, 0, 0], 'normal': [0, 0, 1], 'tolerance': 1e-6}}}]}}
                elif data.get('criterion', {}).get('id') == 'c2':
                    supplemental = data.get('supplemental_evidence', [])
                    if supplemental:
                        ref, measurement = next(iter(supplemental[0]['measurements'].items()))
                        answer = {'verdict': 'PASS' if measurement.get('section_status') == 'closed' else 'FAIL',
                                  'reason': 'Section corroborates the width', 'citations': [ref]}
                    else:
                        answer = {'verdict': 'INCONCLUSIVE', 'reason': 'Need a physical section', 'citations': []}
                else:
                    answer = {'verdict': 'PASS', 'reason': 'Cube visible', 'citations': list(data['images'])}
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'status': 'completed', 'output': [
                    {'type': 'message', 'content': [{'type': 'output_text', 'text': json.dumps(answer)}]}]}).encode())

            def log_message(self, *args):
                pass

        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            root = Path(tmp)
            blend = root / 'cube.blend'
            (root / 'task.md').write_text(TASK, encoding='utf-8')
            subprocess.run([runtime['blender'], '-b', '--factory-startup', '--python-exit-code', '1',
                            '--python-expr', f'import bpy; bpy.ops.wm.save_as_mainfile(filepath={str(blend)!r})'],
                           check=True, capture_output=True, timeout=30)
            config = root / 'model.json'
            v.write(config, {'base_url': f'http://127.0.0.1:{server.server_port}', 'api_key': 'fixture', 'model': 'fixture'})
            out = root / 'run'
            cmd = [sys.executable, str(v.ROOT / 'verifier.py'), str(root), '--out', str(out),
                   '--model-config', str(config)]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def cli():
                    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

                cli()
                evidence_reviews = [call for call in calls if call.get('_phase') == 'evidence_audit']
                self.assertEqual(len(evidence_reviews), 2)
                calls[:] = [call for call in calls if call.get('_phase') != 'evidence_audit']
                timing = v.read(next((out / 'model').glob('*.timing.json')))
                self.assertEqual(timing['outcome'], 'received')
                self.assertLessEqual(timing['response_headers_seconds'], timing['response_body_complete_seconds'])
                self.assertEqual(v.read(out / 'report.json')['verdict'], 'PASS')
                geometry = v.read(out / 'report.json')['geometry_validity']
                self.assertEqual(geometry['mesh_count'], 1)
                self.assertEqual(geometry['status'], 'MEASURED')
                self.assertTrue((out / geometry['evidence']).is_file())
                self.assertEqual(len(calls), 12)
                self.assertIn('excluded_categories', calls[1])
                calls.pop(1)
                self.assertEqual(calls[3]['requirements'], REQS)
                calls.pop(3)
                report = v.read(out / 'report.json')
                decision = report['requirements'][0]['experiments'][0]['cases'][0]['decisions'][1]
                self.assertEqual(decision['original_decision']['verdict'], 'INCONCLUSIVE')
                self.assertEqual(decision['verdict'], 'PASS')
                self.assertTrue((out / decision['supplemental_checkpoints'][0]).is_file())
                self.assertEqual(sum('supplemental_evidence' in call for call in calls), 1)
                self.assertEqual(calls[3]['remaining_probes'], 0)
                self.assertEqual(calls[3]['discovery_gaps']['count'], 1)
                self.assertEqual(v.read(out / 'discovery-audit.json')['scheduled_samples'], 2)
                self.assertEqual([x['case']['id'] for x in calls[3]['preflight'].values()],
                                 ['overview', 's2-001', 's2-002'])
                manifests = v.read(out / 'acceptance-plan.json')['compiled_cases']
                self.assertEqual({**calls[4]['compiled_cases'], **calls[5]['compiled_cases']}, manifests)
                self.assertEqual([c['id'] for c in manifests['exp-1']['cases']], ['s2', 's3-001', 's3-002'])
                scan = v.read(out / 'experiments/exp-1/s3-002/checkpoint.json')['evidence']['data']
                self.assertEqual(list(scan['measurements']), ['m2'])
                self.assertEqual(scan['observed_inputs'][0]['evaluated_value'], 1)
                checkpoint = out / 'experiments/exp-1/s2/checkpoint.json'
                stamp = checkpoint.stat().st_mtime_ns
                cli()
                self.assertEqual(checkpoint.stat().st_mtime_ns, stamp)
                self.assertEqual(len(calls), 11)
                image = next((out / 'experiments/exp-2/s1').glob('*.png'))
                image.unlink()
                cli()
                self.assertTrue(image.is_file())
                self.assertEqual(v.read(out / 'report.json')['verdict'], 'PASS')
                run = v.Run(out, blend, runtime, config)
                geometry = run.worker('geometry-test', {'mode': 'case', 'case': {'id': 'case', 'frame': 1,
                    'inputs': [{'object': 'Cube', 'channel': 'location', 'axis': 0, 'value': 1},
                               {'object': 'Cube', 'channel': 'location', 'axis': 1, 'value': 2}]}, 'steps': [
                    {'id': 'axes', 'kind': 'axis_offset', 'objects': ['Cube', 'Camera'],
                     'axes': [[0, 0, 1], [0, 0, 1]], 'origins': [[0, 0, 0], [0, 0, 0]]},
                    {'id': 'rotation', 'kind': 'angle', 'objects': ['Cube']}]})
                self.assertEqual(geometry['status'], 'ok')
                data = geometry['data']
                self.assertEqual([x['evaluated_value'] for x in data['observed_inputs']], [1, 2])
                self.assertEqual(data['measurements']['axes']['status'], 'ok')
                self.assertAlmostEqual(data['measurements']['rotation']['value'], 0)
                frozen = out / 'acceptance-plan.json'
                frozen.write_bytes(frozen.read_bytes() + b'\n')
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('Frozen plan integrity check failed', result.stderr)
            finally:
                server.shutdown()
                thread.join()


if __name__ == '__main__':
    unittest.main()
