"""Create faceted diagnostic CAD inputs from the default evaluated Blender pose."""

import argparse
import json
from collections import Counter
from pathlib import Path


def extract(path):
    import bpy
    import bmesh
    from worker import mesh_copy, objects

    scene = bpy.context.scene
    scale = scene.unit_settings.scale_length * 1000
    rows = []
    for name, record in objects().items():
        if record[0].type != 'MESH':
            continue
        mesh = mesh_copy(record)
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            if name == 'StudioFloor' and len(bm.faces) == 1:
                rows.append({'object': name, 'excluded': 'presentation plane'})
                continue
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-7)
            bmesh.ops.triangulate(bm, faces=list(bm.faces))
            remaining = set(bm.faces)
            components = []
            rejected = Counter()
            while remaining:
                group = [remaining.pop()]
                for face in group:
                    for edge in face.edges:
                        for neighbor in edge.link_faces:
                            if neighbor in remaining:
                                remaining.remove(neighbor)
                                group.append(neighbor)
                if any(face.calc_area() <= 0 or any(not edge.is_manifold for edge in face.edges) for face in group):
                    rejected['open, non-manifold or degenerate'] += 1
                    continue
                # Closed shells with conflicting winding are not silently made into solids.
                if any(not edge.is_contiguous for face in group for edge in face.edges):
                    rejected['inconsistent orientation'] += 1
                    continue
                components.append([[list(vertex.co * scale) for vertex in face.verts] for face in group])
            rows.append({'object': name, 'components': components, 'rejected': rejected})
        finally:
            bm.free()
            bpy.data.meshes.remove(mesh)
    path.write_text(json.dumps({'frame': scene.frame_current, 'unit': 'mm', 'objects': rows}, allow_nan=False))


def export(path, directory):
    import FreeCAD as app
    import Mesh
    import Part
    import json
    from collections import Counter

    source = json.loads(path.read_text())
    doc = app.newDocument('FacetedReconstruction')
    shapes, features = [], []
    for row in source['objects']:
        if 'excluded' in row:
            continue
        rejected = Counter(row['rejected'])
        solids = []
        for triangles in row.pop('components'):
            try:
                mesh = Mesh.Mesh([[app.Vector(*point) for point in triangle] for triangle in triangles])
                shape = Part.Shape()
                shape.makeShapeFromMesh(mesh.Topology, 1e-6)
                shells = shape.Shells
                if len(shells) != 1 or not shells[0].isClosed():
                    rejected['CAD sewing did not yield one closed shell'] += 1
                    continue
                solid = Part.makeSolid(shells[0])
                if solid.Volume < 0:
                    solid.reverse()
                if solid.Volume <= 0 or not solid.isValid():
                    rejected['CAD solid invalid or nonpositive'] += 1
                    continue
                solids.append(solid)
            except (RuntimeError, ValueError, Part.OCCError):
                rejected['CAD reconstruction error'] += 1
        row.update(solids=len(solids), summed_solid_volume_mm3=sum(solid.Volume for solid in solids),
                   rejected=dict(rejected))
        if solids:
            feature = doc.addObject('Part::Feature', 'MeshPart')
            feature.Label = row['object']
            feature.Shape = Part.makeCompound(solids)
            row['cad_object'] = feature.Name
            row['brep_child_index'] = len(shapes)
            shapes.append(feature.Shape)
            features.append(feature)
    if not shapes:
        raise ValueError('No valid faceted solids to export')
    doc.recompute()
    brep, step = (directory / f'reconstructed.{ext}' for ext in ('brep', 'step'))
    Part.makeCompound(shapes).exportBrep(str(brep))
    Part.export(features, str(step))
    expected = sum(row.get('solids', 0) for row in source['objects'])
    for file in (brep, step):
        result = Part.read(str(file))
        if len(result.Solids) != expected:
            raise ValueError(f'{file.name}: expected {expected} solids, read {len(result.Solids)}')
    source.update(provenance='faceted_from_blend_not_native_cad', weld_tolerance_scene_units=1e-7,
                  files=[brep.name, step.name], solid_count=expected)
    (directory / 'cad-provenance.json').write_text(json.dumps(source, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('intermediate', type=Path)
    parser.add_argument('output', type=Path, nargs='?')
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else None)
    if args.output is None:
        extract(args.intermediate)
    else:
        import fcntl
        import hashlib
        with (args.intermediate.parent / (args.intermediate.name + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with args.intermediate.open('rb') as stream:
                fingerprint = hashlib.file_digest(stream, 'sha256').hexdigest()
            manifest = args.output / 'cad-provenance.json'
            previous = json.loads(manifest.read_text()) if manifest.is_file() else {}
            if (previous.get('source_mesh_sha256') != fingerprint
                    or not all((args.output / name).is_file() for name in previous['files'])):
                export(args.intermediate, args.output)
                import json
                result = json.loads(manifest.read_text())
                result['source_mesh_sha256'] = fingerprint
                manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
