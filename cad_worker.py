"""Run bounded solid measurements in a separate FreeCAD Python process."""
from itertools import combinations
from pathlib import Path
import sys


def registered_pose(shape, reference, sample, scale, app):
    import math

    if reference['mesh_sha256'] != sample['mesh_sha256']:
        raise ValueError('Evaluated local mesh changed; rigid CAD registration is not applicable')
    matrices = [app.Matrix(*[x for row in pose['matrix'] for x in row]) for pose in (reference, sample)]
    delta = matrices[1].multiply(matrices[0].inverse())
    rows = [delta.A[i:i + 3] for i in (0, 4, 8)]
    if not all(math.isclose(sum(a * b for a, b in zip(u, v)), int(i == j), abs_tol=1e-5)
               for i, u in enumerate(rows) for j, v in enumerate(rows)) or delta.determinant() <= 0:
        raise ValueError('Evaluated pose delta is not a proper rigid transform')
    delta.A14 *= scale
    delta.A24 *= scale
    delta.A34 *= scale
    return shape.transformed(delta)


def load_parts(request, part):
    shape = part.read(request['file'])
    children = shape.childShapes() if shape.ShapeType == 'Compound' else [shape]
    stats, solids = {}, {}
    if len(children) != len(request['mapping']):
        raise ValueError('CAD root child count does not match the part mapping')
    selected = ({name for step in request['steps'] for name in step['objects']}
                if 'steps' in request else request['mapping'].keys())
    for name, index in request['mapping'].items():
        if name not in selected:
            continue
        child = children[index]
        try:
            components = child.Solids
            closed = bool(components) and all(s.isClosed() and all(sh.isClosed() for sh in s.Shells)
                                              for s in components)
            valid = closed and child.isValid() and all(s.isValid() and s.Volume > 0 for s in components)
            row = {'closed': closed, 'valid': valid, 'components': len(components), 'volume_m3': None}
            if valid:
                solid = components[0] if len(components) == 1 else components[0].multiFuse(components[1:])
                if not solid.isValid() or solid.Volume <= 0:
                    raise ValueError('Invalid union of part solids')
                row['volume_m3'] = solid.Volume * 1e-9
                row['components'] = len(solid.Solids)
                solids[name] = solid
            stats[name] = row
        except (RuntimeError, ValueError) as exc:
            stats[name] = {'valid': False, 'reason': str(exc)}
    return stats, solids


def disjoint(a, b):
    return any(getattr(a, axis + 'Max') < getattr(b, axis + 'Min') or
               getattr(b, axis + 'Max') < getattr(a, axis + 'Min') for axis in 'XYZ')


def overlap(a, b, separated):
    common = None if separated else a.common(b)
    if common is not None and not common.isNull() and not common.isValid():
        raise ValueError('Invalid CAD intersection')
    intersection = 0.0 if common is None or common.isNull() else common.Volume
    union = a.Volume + b.Volume - intersection
    if not (0 <= intersection <= min(a.Volume, b.Volume) + 1e-7 and union > 0):
        raise ValueError('Inconsistent CAD Boolean volumes')
    return {'status': 'ok', 'unit': 'ratio', 'value': intersection / union,
            'intersection_m3': intersection * 1e-9, 'union_m3': union * 1e-9}


def pair_server():
    import FreeCAD  # Initialize the FreeCAD runtime before importing Part.
    import Part
    import json
    import time

    def send(row):
        print(json.dumps(row, allow_nan=False), flush=True)

    request = json.loads(sys.stdin.readline())
    started = time.monotonic()
    stats, solids = load_parts(request, Part)
    boxes = {key: solid.BoundBox for key, solid in solids.items()}
    candidates = [p for p in combinations(sorted(solids), 2)
                  if not disjoint(boxes[p[0]], boxes[p[1]])]
    send({'solids': stats, 'names': sorted(solids), 'candidates': candidates,
          'preparation_seconds': time.monotonic() - started})
    for line in sys.stdin:
        a, b = json.loads(line)
        try:
            send(overlap(solids[a], solids[b], False))
        except (ValueError, RuntimeError, KeyError) as exc:
            send({'status': 'error', 'reason': str(exc)})


class PairWorker:
    def __init__(self):
        import subprocess

        self.process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--pair-server'],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.pending = bytearray()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()

    def call(self, payload, timeout=None):
        import json
        import os
        import selectors
        import time

        deadline = None if timeout is None else time.monotonic() + timeout
        self.process.stdin.write(json.dumps(payload).encode() + b'\n')
        self.process.stdin.flush()
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while b'\n' not in self.pending:
                remaining = None if deadline is None else max(0, deadline - time.monotonic())
                if not selector.select(remaining):
                    raise TimeoutError
                chunk = os.read(self.process.stdout.fileno(), 65536)
                if not chunk:
                    raise EOFError('CAD pair worker exited without a result')
                self.pending.extend(chunk)
        line, _, self.pending = self.pending.partition(b'\n')
        return json.loads(line)


def static_measure(request, progress, worker_factory=PairWorker):
    import math
    import time

    limit = request.get('pair_timeout_seconds', 120)
    if not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit <= 0:
        raise ValueError('Invalid CAD pair timeout')
    pairs = []
    worker = worker_factory()
    try:
        initial = worker.call(request)
        stats, names, candidates = initial['solids'], initial['names'], initial['candidates']
        separated = math.comb(len(names), 2) - len(candidates)
        if progress:
            progress({'phase': 'broad_phase_complete', 'valid_entities': len(names),
                      'candidates': len(candidates), 'disjoint_pairs': separated,
                      'preparation_seconds': initial['preparation_seconds']})
        def restart_worker():
            nonlocal worker
            worker = worker_factory()
            ready = worker.call(request)
            if ready['names'] != names or ready['candidates'] != candidates:
                raise ValueError('CAD pair worker changed the candidate list after restart')
            if progress:
                progress({'phase': 'pair_worker_restarted',
                          'preparation_seconds': ready['preparation_seconds']})

        for pair in candidates:
            for attempt in (1, 2):
                if worker is None:
                    restart_worker()
                started = time.monotonic()
                restart = False
                try:
                    row = worker.call(pair, limit)
                except TimeoutError:
                    row = {'status': 'timeout', 'reason': f'CAD pair exceeded {limit:g} seconds'}
                    restart = True
                except (EOFError, BrokenPipeError, ValueError) as exc:
                    row = {'status': 'error', 'reason': str(exc)}
                    restart = True
                row = {'objects': pair, **row, 'attempts': attempt,
                       'elapsed_seconds': time.monotonic() - started}
                retry = row['status'] == 'timeout' and attempt == 1
                if progress:
                    if retry:
                        event = {key: value for key, value in row.items() if key != 'status'}
                        progress({'phase': 'pair_timeout_retry', **event})
                    else:
                        progress(row)
                if restart:
                    worker.close()
                    worker = None
                if not retry:
                    pairs.append(row)
                    break
        return {'solids': stats, 'pairs': pairs, 'disjoint_aabb_pairs': separated,
                'unsupported_pairs': math.comb(len(request['expected']), 2) - math.comb(len(names), 2),
                'unmapped_objects': sorted(set(request['expected']) - stats.keys())}
    finally:
        if worker is not None:
            worker.close()


def measure(request, progress=None):
    if 'steps' not in request and request.get('mode') != 'assembly_features':
        return static_measure(request, progress)
    import FreeCAD as app
    import Part
    import math
    stats, solids = load_parts(request, Part)
    if request.get('mode') == 'assembly_features':
        features = {}
        for name, solid in solids.items():
            cylinders = []
            for i, face in enumerate(solid.Faces, 1):
                s, b = face.Surface, face.BoundBox
                if isinstance(s, Part.Cylinder):
                    cylinders.append({'face': i, 'radius': s.Radius, 'center': list(s.Center),
                        'axis': list(s.Axis), 'orientation': face.Orientation,
                        'bounds': [[b.XMin,b.YMin,b.ZMin],[b.XMax,b.YMax,b.ZMax]]})
            features[name] = cylinders
        return {'features': features, 'bounds': {name: [[b.XMin, b.YMin, b.ZMin], [b.XMax, b.YMax, b.ZMax]]
                 for name, solid in solids.items() for b in [solid.BoundBox]}}
    if 'steps' in request:
        results = {}
        posed = {}
        for step in request['steps']:
            try:
                a, b = step['objects']
                for name in (a, b):
                    if name not in posed:
                        posed[name] = registered_pose(solids[name], request['reference'][name],
                                                      request['sample'][name], request['mm_per_unit'], app)
                first, second = posed[a], posed[b]
                quantity = 'clearance' if step.get('kind') == 'clearance' else 'interference'
                if quantity == 'clearance':
                    distance, points, _ = first.distToShape(second)
                    if not math.isfinite(distance) or distance < 0 or not points:
                        raise ValueError('CAD closest points unavailable')
                    row = {'status': 'ok', 'unit': 'm', 'value': distance / 1000,
                           'surface_distance_m': distance / 1000,
                           'closest_points_m': [[list(p / 1000) for p in pair] for pair in points[:4]]}
                else:
                    row = overlap(first, second, disjoint(first.BoundBox, second.BoundBox))
                results[step['id']] = {**row, 'executed_step': {'id': step['id'], 'kind': quantity,
                                                               'objects': [a, b]}}
            except (KeyError, ValueError, RuntimeError) as exc:
                results[step['id']] = {'status': 'error', 'reason': f'CAD sample unavailable: {exc}'}
        return {'measurements': results}


def main(source, output):
    import json

    try:
        request = json.loads(source.read_text())
        if 'steps' not in request and 'mode' not in request:
            with output.with_name('pair-progress.jsonl').open('w', encoding='utf-8', buffering=1) as log:
                data = measure(request, lambda row: print(json.dumps(row, allow_nan=False), file=log))
        else:
            data = measure(request)
        result = {'status': 'ok', 'data': data}
    except (EOFError, ImportError, RuntimeError, ValueError, OSError) as exc:
        result = {'status': 'error', 'reason': str(exc)}
    output.write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    if sys.argv[1:] == ['--pair-server']:
        pair_server()
    else:
        main(*map(Path, sys.argv[1:]))
