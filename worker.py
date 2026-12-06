from array import array
import ast
import hashlib
from collections import Counter
from itertools import combinations, product
import json
import math
from pathlib import Path
import sys

import bpy
import bmesh
from mathutils import Vector


def objects():
    graph = bpy.context.evaluated_depsgraph_get()
    result = {}
    for item in graph.object_instances:
        obj = item.object
        source = obj.original.name_full
        key = source
        if item.is_instance:
            key = json.dumps([source, item.parent.original.name_full if item.parent else None,
                              list(item.persistent_id)], ensure_ascii=False)
        if key in result:
            raise ValueError(f"Ambiguous evaluated object ID: {key}")
        result[key] = (obj, item.matrix_world.copy())
    return result


def mesh_copy(record):
    obj, matrix = record
    mesh = bpy.data.meshes.new_from_object(obj)
    mesh.transform(matrix)
    if matrix.to_3x3().determinant() < 0:
        mesh.flip_normals()
    return mesh


def cad_poses(records, names):
    result = {}
    for name in sorted(set(names) & records.keys()):
        obj, matrix = records[name]
        if obj.type != 'MESH':
            continue
        mesh = obj.to_mesh()
        if mesh is None:
            continue
        try:
            digest = hashlib.sha256()
            for rows, field, kind, width in ((mesh.vertices, 'co', 'f', 3),
                                             (mesh.loops, 'vertex_index', 'i', 1),
                                             (mesh.polygons, 'loop_total', 'i', 1)):
                values = array(kind, [0]) * (len(rows) * width)
                rows.foreach_get(field, values)
                digest.update(values)
            result[name] = {'matrix': [list(row) for row in matrix], 'mesh_sha256': digest.hexdigest()}
        finally:
            obj.to_mesh_clear()
    return result


def mesh_stats(mesh):
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        seen = set()
        components = 0
        for vertex in bm.verts:
            if vertex in seen:
                continue
            components += 1
            todo = [vertex]
            seen.add(vertex)
            while todo:
                for edge in todo.pop().link_edges:
                    for neighbor in edge.verts:
                        if neighbor not in seen:
                            todo.append(neighbor)
                            seen.add(neighbor)
        invalid = sum(not edge.is_manifold or not edge.is_contiguous for edge in bm.edges)
        degenerate = sum(face.calc_area() <= 0 for face in bm.faces)
        closed = bool(bm.faces) and not invalid and not degenerate and all(v.link_faces for v in bm.verts)
        volume = bm.calc_volume(signed=True) if closed else None
        return {"vertices": len(bm.verts), "faces": len(bm.faces), "components": components,
                "invalid_edges": invalid, "degenerate_faces": degenerate, "closed": closed,
                "volume": volume}
    finally:
        bm.free()


def bounds(mesh):
    if not mesh.vertices:
        raise ValueError("Empty evaluated mesh")
    return [[fn(v.co[i] for v in mesh.vertices) for i in range(3)] for fn in (min, max)]


def numeric_properties(obj):
    result = {}
    for key in obj.keys():
        value = obj[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            continue
        ui = obj.id_properties_ui(key).as_dict()
        description = ui.get('description', '')
        result[key] = {'value': value}
        if description or ui.get('subtype', 'NONE') != 'NONE':
            result[key].update({field: ui[field] for field in ('description', 'min', 'max', 'subtype')
                                if field in ui and (not isinstance(ui[field], float) or math.isfinite(ui[field]))})
    return result


def snapshot(records):
    result = {}
    for key, record in records.items():
        obj, matrix = record
        source = obj.original
        body = source.rigid_body
        joint = source.rigid_body_constraint
        animation = source.animation_data
        props = numeric_properties(source)
        entry = {
            "type": obj.type, "source": source.name_full,
            "matrix_world": [list(row) for row in matrix],
            "parent": source.parent.name_full if source.parent else None,
            "constraints": [{"type": c.type, "name": c.name, "enabled": not c.mute,
                             "target": c.target.name_full if getattr(c, "target", None) else None}
                            for c in source.constraints],
            "drivers": [{"path": d.data_path, "index": d.array_index, "type": d.driver.type,
                         "expression": d.driver.expression if d.driver.type == 'SCRIPTED' else None,
                         "targets": [{"id": t.id.name_full if t.id else None, "path": t.data_path,
                                      "transform_type": t.transform_type}
                                     for v in d.driver.variables for t in v.targets]}
                        for d in animation.drivers] if animation else [],
            "properties": list(props),
            "property_metadata": props,
            "action": {"name": animation.action.name, "frame_range": list(animation.action.frame_range)}
            if animation and animation.action else None,
            "rigid_body": {k: getattr(body, k) for k in
                           ("type", "mass", "friction", "restitution", "collision_shape", "kinematic")}
            if body else None,
            "joint": {"type": joint.type, "enabled": joint.enabled,
                      "objects": [o.name_full if o else None for o in (joint.object1, joint.object2)],
                      "limits": {f"{mode}_{axis}": {"enabled": getattr(joint, f"use_limit_{mode}_{axis}"),
                                                    "lower": getattr(joint, f"limit_{mode}_{axis}_lower"),
                                                    "upper": getattr(joint, f"limit_{mode}_{axis}_upper")}
                                 for mode in ("lin", "ang") for axis in "xyz"}}
            if joint else None,
        }
        if obj.type in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
            try:
                mesh = mesh_copy(record)
                try:
                    entry.update(mesh_stats(mesh), bounds=bounds(mesh))
                finally:
                    bpy.data.meshes.remove(mesh)
            except (RuntimeError, ValueError) as exc:
                entry["mesh_error"] = str(exc)
        result[key] = entry
    scene = bpy.context.scene
    return {"objects": result, "frame_range": [scene.frame_start, scene.frame_end],
            "frame": scene.frame_current, "unit_system": scene.unit_settings.system,
            "scale_length": scene.unit_settings.scale_length, "blender": bpy.app.version_string,
            "gravity_m_s2": list(scene.gravity) if scene.use_gravity else None}


def interference(first, second, scale):
    meshes = []
    proxies = []
    try:
        for record in (first, second):
            meshes.append(mesh_copy(record))
        stats = [mesh_stats(mesh) for mesh in meshes]
        if any(not row["closed"] or row["volume"] <= 0 for row in stats):
            raise ValueError("A solid operand is open, inconsistently oriented, or has nonpositive volume")
        boxes = [bounds(mesh) for mesh in meshes]
        gaps = [max(0, boxes[0][0][axis] - boxes[1][1][axis], boxes[1][0][axis] - boxes[0][1][axis])
                for axis in range(3)]
        lower_bound = math.hypot(*gaps)
        disjoint = lower_bound > 0
        total = sum(row["volume"] for row in stats)
        intersection = 0.0
        if not disjoint:
            for mesh in meshes:
                proxy = bpy.data.objects.new("Verification operand", mesh)
                proxies.append(proxy)
                bpy.context.scene.collection.objects.link(proxy)
            volumes = []
            for operation in ("INTERSECT", "UNION"):
                modifier = proxies[0].modifiers.new("Verification boolean", "BOOLEAN")
                modifier.operation = operation
                modifier.solver = "EXACT"
                modifier.object = proxies[1]
                graph = bpy.context.evaluated_depsgraph_get()
                evaluated = proxies[0].evaluated_get(graph)
                mesh = evaluated.to_mesh()
                try:
                    row = mesh_stats(mesh)
                    if row["faces"] and not row["closed"]:
                        raise ValueError("Boolean produced an open or invalid solid")
                    volumes.append(row["volume"] if row["faces"] else 0.0)
                finally:
                    evaluated.to_mesh_clear()
                    proxies[0].modifiers.remove(modifier)
            intersection, union = volumes
            if (intersection < 0 or union <= 0 or intersection > min(s["volume"] for s in stats) * 1.0001
                    or not math.isclose(intersection + union, total, rel_tol=1e-4)):
                raise ValueError("Boolean intersection and union failed volume consistency checks")
        else:
            union = total
        return {"value": intersection / union, "unit": "ratio", "intersection_m3": intersection * scale**3,
                "union_m3": union * scale**3, "clearance_m": None, "depth_m": None,
                "clearance_lower_bound_m": lower_bound * scale if disjoint else None,
                "method": "disjoint_aabb" if disjoint else "evaluated_mesh_exact_boolean"}
    finally:
        for proxy in proxies:
            bpy.data.objects.remove(proxy, do_unlink=True)
        for mesh in meshes:
            bpy.data.meshes.remove(mesh)


def geometry_check(records, scale):
    meshes, boxes = {}, {}
    for key, record in records.items():
        if record[0].type != 'MESH':
            continue
        mesh = None
        try:
            mesh = mesh_copy(record)
            stats = mesh_stats(mesh)
            meshes[key] = {'status': 'ok', **stats}
            if stats['closed'] and stats['volume'] > 0:
                boxes[key] = bounds(mesh)
        except (RuntimeError, ValueError) as exc:
            meshes[key] = {'status': 'error', 'reason': str(exc)}
        finally:
            if mesh is not None:
                bpy.data.meshes.remove(mesh)
    pairs, disjoint = [], 0
    for a, b in combinations(sorted(boxes), 2):
        first, second = boxes[a], boxes[b]
        if any(first[1][i] < second[0][i] or second[1][i] < first[0][i] for i in range(3)):
            disjoint += 1
        else:
            try:
                pairs.append({'objects': [a, b], 'status': 'ok', **interference(records[a], records[b], scale)})
            except (RuntimeError, ValueError) as exc:
                pairs.append({'objects': [a, b], 'status': 'error', 'reason': str(exc)})
    return {'meshes': meshes, 'pairs': pairs, 'disjoint_aabb_pairs': disjoint,
            'unsupported_pairs': math.comb(len(meshes), 2) - math.comb(len(boxes), 2)}


def motion_interference(records, reference, scale, steps):
    current = {name: matrix for name, (obj, matrix) in records.items() if obj.type == 'MESH'}
    explicit = {frozenset(step['objects']) for step in steps if step['kind'] == 'interference'}
    changed, pairs = 0, {}
    names = sorted(current.keys() & reference.keys())
    inverses = {name: (reference[name].inverted_safe(), current[name].inverted_safe()) for name in names}
    for first, second in combinations(names, 2):
        before, after = inverses[first]
        a, b = before @ reference[second], after @ current[second]
        if all(math.isclose(x, y, abs_tol=1e-6) for ra, rb in zip(a, b) for x, y in zip(ra, rb)):
            continue
        changed += 1
        if frozenset((first, second)) in explicit:
            continue
        step = {'id': f'auto-{changed}', 'kind': 'interference', 'objects': [first, second]}
        try:
            row = {'status': 'ok', **interference(records[first], records[second], scale)}
        except (RuntimeError, ValueError) as exc:
            row = {'status': 'error', 'reason': str(exc)}
        pairs[step['id']] = {**row, 'objects': step['objects'], 'executed_step': step}
    return {'changed_pairs': changed, 'unmatched_objects': sorted(current.keys() ^ reference.keys()), 'pairs': pairs}


def view_direction(step):
    default = Vector(step.get('direction', [1, -2, 1])).normalized()
    relation = {key: Vector(value).normalized() for key, value in step.get('relation', {}).items()}
    if not relation:
        return default
    along, separation = relation.get('along'), relation.get('separation')
    candidates = [default, *(Vector(v) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))]
    if along is not None:
        candidates.append(along)
    if separation is not None:
        candidates.append(separation.orthogonal().normalized())
        if along is not None and along.cross(separation).length > 1e-6:
            projected = along - separation * along.dot(separation)
            candidates.append(projected.normalized())

    def score(direction):
        alignment = abs(direction.dot(along)) if along is not None else 1
        projected = direction.cross(separation).length if separation is not None else 1
        return alignment * projected

    return max(candidates, key=score)


def view_identity(direction, clip, keys):
    def quantize(values):
        return tuple(round(x, 6) for x in values)

    plane = None
    if clip:
        normal = Vector(clip['normal']).normalized()
        plane = (quantize(normal), round(normal.dot(Vector(clip['point'])), 6))
    return quantize(Vector(direction).normalized()), plane, tuple(sorted(keys))


def select_view(records, step):
    from mathutils.bvhtree import BVHTree

    spec = step['auto_view']
    evidence = step.get('evidence_relation', {})
    required = list(dict.fromkeys(step['objects'] + evidence.get('required', [])))
    context = spec.get('context', [])
    whole = set(evidence.get('preserve_whole', []))
    anchors = evidence.get('points', [])
    excluded = {view_identity(v['direction'], v.get('clip'), v['objects'])
                for v in step.get('_previous_outputs', [])}
    preferred = view_direction(step)
    directions = [preferred, *(Vector(v) for v in ((1,0,0), (-1,0,0), (0,1,0),
                                                    (0,-1,0), (0,0,1), (0,0,-1)))]
    directions.append(-preferred)
    interface_axis = spec.get('interface_axis')
    section_mode = spec.get('section', 'auto')
    clips = [step.get('clip')]
    if clips[0] is not None and (evidence or excluded):
        clips.append(None)
    if interface_axis is not None:
        axis = Vector(interface_axis).normalized()
        u = axis.orthogonal().normalized()
        v = axis.cross(u)
        lateral = [u, -u, v, -v, (u + v).normalized(), (u - v).normalized()]
        directions += [axis, -axis, *lateral, *((axis + d).normalized() for d in lateral)]
        if 'focus' in spec:
            clips += [{'point': spec['focus'], 'normal': list(d)} for d in lateral]
    elif 'focus' in spec:
        for direction in directions[1:7]:
            clips.append({'point': spec['focus'], 'normal': list(direction)})
    if section_mode == 'required':
        clips = [clip for clip in clips if clip is not None]
    elif section_mode == 'never':
        clips = [None]
    best = None
    for clip in clips:
        trees, samples, limits, target_points = {}, {}, {}, []
        normal = Vector(clip['normal']).normalized() if clip else None
        origin = Vector(clip['point']) if clip else None
        for key in required + context:
            mesh = mesh_copy(records[key])
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh)
                if clip and key in whole and any((v.co - origin).dot(normal) > 1e-7 for v in bm.verts):
                    continue
                requested = [a for a in anchors if a['object'] == key]
                if requested and bm.faces:
                    original = BVHTree.FromBMesh(bm)
                    for anchor in requested:
                        point = original.find_nearest(Vector(anchor['point']))[0]
                        if point is not None and (not clip or (point - origin).dot(normal) <= 1e-7):
                            target_points.append((key, point))
                if clip:
                    bmesh.ops.bisect_plane(bm, geom=list(bm.verts)+list(bm.edges)+list(bm.faces), dist=0,
                                           plane_co=clip['point'], plane_no=clip['normal'], clear_outer=True)
                if not bm.faces:
                    continue
                trees[key] = BVHTree.FromBMesh(bm)
                limits[key] = bounds(mesh)
                if key in required:
                    points = [f.calc_center_median() for f in bm.faces]
                    if 'focus' in spec:
                        focus = Vector(spec['focus'])
                        points.sort(key=lambda p: (p-focus).length_squared)
                        points = points[:max(24, len(points)//8)]
                    samples[key] = points[::max(1, math.ceil(len(points)/32))]
            finally:
                bm.free()
                bpy.data.meshes.remove(mesh)
        if len(samples) != len(required) or len(target_points) != len(anchors):
            continue
        def extent(keys):
            return math.sqrt(sum((max(limits[k][1][i] for k in keys) -
                                  min(limits[k][0][i] for k in keys))**2 for i in range(3)))

        span = extent(limits)
        reach = max(span * 4, .001)
        epsilon = reach * 1e-6
        for direction in directions:
            for keys in (required + [k for k in context if k in trees], required):
                if view_identity(direction, clip, keys) in excluded:
                    continue

                def visible(point):
                    ray_origin = point + direction * reach
                    return not any(trees[k].ray_cast(ray_origin, -direction, reach-epsilon)[0] is not None
                                   for k in keys if k in trees)

                if not all(visible(point) for _, point in target_points):
                    continue
                fractions = {}
                for key, group in samples.items():
                    if 'radius' in spec:
                        group = [p for p in group if (p - Vector(spec['focus'])).length <= spec['radius']]
                    fractions[key] = sum(visible(point) for point in group) / len(group) if group else 0
                relation = step.get('relation', {})
                sep = relation.get('separation')
                along = relation.get('along')
                projection = direction.cross(Vector(sep).normalized()).length if sep else 1
                alignment = abs(direction.dot(Vector(along).normalized())) if along else 1
                framing = extent(required) / max(extent([k for k in keys if k in limits]), .001)
                score = (min(fractions.values()) * projection * alignment * framing,
                         sum(fractions.values()) * projection * alignment * framing, clip is None, len(keys))
                if best is None or score > best[0]:
                    best = score, keys, clip, direction, fractions
    if best is None or best[0][0] <= 0:
        raise ValueError('No candidate exposes all required entities and preserves the requested relation')
    _, keys, clip, direction, fractions = best
    selected = {k: v for k, v in step.items() if k not in ('auto_view', 'relation', 'clip', '_previous_outputs')}
    selected.update(objects=keys, direction=list(direction))
    if clip:
        selected['clip'] = clip
    return selected, {'visible_surface_sample_fraction': fractions,
                      'hidden_context': [k for k in context if k not in keys], 'request': spec}


def image(records, step, path, *, framing=None):
    selection = {}
    previous = step.get('_previous_outputs', [])
    if 'auto_view' in step:
        spec = step['auto_view']
        step, selection = select_view(records, step)
        if 'radius' in spec:
            framing = (Vector(spec['focus']), 2.4 * spec['radius'])
    step = {k: v for k, v in step.items() if k != '_previous_outputs'}
    meshes = []
    proxies = []
    materials = []
    lights = []
    scene = bpy.context.scene
    visibility = [(obj, obj.hide_render) for obj in scene.objects]
    previous_camera = scene.camera
    previous_world = scene.world
    world = None
    camera = None
    keys = step["objects"] or list(records)
    omitted = []
    retained = []
    try:
        for color in ((.24, .43, .64, 1), (.95, .21, .045, 1)):
            material = bpy.data.materials.new('Evidence finish')
            material.use_nodes = True
            shader = material.node_tree.nodes.get('Principled BSDF')
            shader.inputs['Base Color'].default_value = color
            shader.inputs['Roughness'].default_value = .62
            materials.append(material)
        for index, key in enumerate(keys):
            if records[key][0].type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
                continue
            mesh = mesh_copy(records[key])
            meshes.append(mesh)
            if not step['objects'] and records[key][0].original.name.lower() == 'studiofloor' and len(mesh.polygons) == 1:
                omitted.append(key)
                continue
            if "clip" in step:
                clip = step["clip"]
                bm = bmesh.new()
                try:
                    bm.from_mesh(mesh)
                    bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
                                           dist=0, plane_co=clip["point"], plane_no=clip["normal"],
                                           clear_outer=True)
                    bm.to_mesh(mesh)
                finally:
                    bm.free()
            if not mesh.polygons:
                continue
            obj = bpy.data.objects.new(f"Evidence {index}", mesh)
            scene.collection.objects.link(obj)
            mesh.materials.clear()
            mesh.materials.append(materials[key in step.get('highlight', [])])
            for face in mesh.polygons:
                face.material_index = 0
            proxies.append(obj)
            retained.append(key)
        boxes = [bounds(obj.data) for obj in proxies]
        if not boxes:
            raise ValueError("No visible mesh for evidence view")
        low = Vector([min(box[0][i] for box in boxes) for i in range(3)])
        high = Vector([max(box[1][i] for box in boxes) for i in range(3)])
        center = (low + high) * .5
        size = max((high - low).length, .001)
        if framing is not None:
            center, size = framing
        for obj, _ in visibility:
            obj.hide_render = True
        camera = bpy.data.objects.new("Evidence Camera", bpy.data.cameras.new("Evidence Camera"))
        scene.collection.objects.link(camera)
        direction = view_direction(step)
        signature = view_identity(direction, step.get('clip'), retained)
        if any(signature == view_identity(v['direction'], v.get('clip'), v['objects']) for v in previous):
            raise ValueError('View repeats a previous camera, section and retained objects')
        camera.location = center + direction * size * 2
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        camera.data.type = "ORTHO"
        camera.data.ortho_scale = size * 1.12
        camera.data.clip_start = size / 1000
        camera.data.clip_end = size * 10
        scene.camera = camera
        scene.render.engine = 'CYCLES'
        scene.cycles.device = 'CPU'
        scene.cycles.samples = 12
        scene.cycles.use_denoising = False
        scene.render.threads_mode = 'FIXED'
        scene.render.threads = 4
        scene.render.film_transparent = True
        scene.render.use_multiview = False
        scene.render.use_border = False
        world = bpy.data.worlds.new('Evidence world')
        world.use_nodes = True
        world.node_tree.nodes.get('Background').inputs[0].default_value = (.65, .72, .86, 1)
        world.node_tree.nodes.get('Background').inputs[1].default_value = .35
        scene.world = world
        rotation = camera.rotation_euler.to_matrix()
        for offset, power in (((-.6, .9, 1.4), 55), ((.8, .3, .6), 20)):
            data = bpy.data.lights.new('Evidence light', 'AREA')
            light = bpy.data.objects.new('Evidence light', data)
            lights.append(light)
            scene.collection.objects.link(light)
            light.location = center + (rotation @ Vector(offset)) * size
            light.rotation_euler = (center - light.location).to_track_quat('-Z', 'Y').to_euler()
            data.energy = power * size**2
            data.shape = 'DISK'
            data.size = size
        scene.render.use_compositing = False
        scene.render.use_sequencer = False
        scene.render.resolution_x = scene.render.resolution_y = 640
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = 'RGBA'
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        if not path.is_file():
            raise ValueError("Renderer produced no image")
        rendered = bpy.data.images.load(str(path), check_existing=False)
        try:
            pixels = rendered.pixels[:]
            occupied = sum(alpha > .2 for alpha in pixels[3::4])
            if occupied < 16:
                raise ValueError('Evidence render contains no visible geometry')
        finally:
            bpy.data.images.remove(rendered)
        return {"image": path.name, "objects": retained,
                'omitted_presentation_objects': omitted, "view": {**step, 'direction': list(direction)},
                'visible_pixels': occupied,
                'renderer': 'cycles_cpu', **({'view_selection': selection} if selection else {})}
    finally:
        scene.camera = previous_camera
        scene.world = previous_world
        if world:
            bpy.data.worlds.remove(world)
        for light in lights:
            data = light.data
            bpy.data.objects.remove(light, do_unlink=True)
            bpy.data.lights.remove(data)
        if camera:
            camera_data = camera.data
            bpy.data.objects.remove(camera, do_unlink=True)
            bpy.data.cameras.remove(camera_data)
        for obj, hidden in visibility:
            obj.hide_render = hidden
        for obj in proxies:
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in meshes:
            bpy.data.meshes.remove(mesh)
        for material in materials:
            bpy.data.materials.remove(material)


def scene_at(case):
    frame = case["frame"]
    bpy.context.scene.frame_set(math.floor(frame), subframe=frame % 1)
    for command in case.get("inputs", []):
        obj = bpy.context.scene.objects[command["object"]]
        channel = command["channel"]
        if channel == "property":
            key = command["property"]
            if not isinstance(obj.get(key), (int, float)):
                raise ValueError(f"No numeric property {key}")
            obj[key] = command["value"]
        else:
            getattr(obj, channel)[command["axis"]] = command["value"]
        obj.update_tag()
    bpy.context.view_layer.update()


def mesh_axis(record, selector, scale):
    import numpy as np

    mesh = mesh_copy(record)
    try:
        vertices = np.asarray([list(vertex.co) for vertex in mesh.vertices], dtype=float)
        edges = [tuple(edge.vertices) for edge in mesh.edges]
    finally:
        bpy.data.meshes.remove(mesh)
    if not len(vertices):
        raise ValueError('Empty evaluated mesh for feature fit')
    axis = selector['axis']
    transverse = [i for i in range(3) if i != axis]
    low, high = selector['bounds']
    in_bounds = ((vertices >= low) & (vertices <= high)).all(axis=1)
    centers, diagnostics = [], []
    tolerance = selector['tolerance']
    for station in selector['sections']:
        indices = np.flatnonzero(in_bounds & (abs(vertices[:, axis] - station) <= tolerance))
        if selector.get('outer_ring') and len(indices):
            points = vertices[indices][:, transverse]
            center = (points.min(axis=0) + points.max(axis=0)) / 2
            radii = np.linalg.norm(points - center, axis=1)
            indices = indices[radii.max() - radii <= 2 * tolerance]
        neighbors = {i: [] for i in indices}
        for a, b in edges:
            if a in neighbors and b in neighbors:
                neighbors[a].append(b)
                neighbors[b].append(a)
        remaining = set(neighbors)
        fits = []
        while remaining:
            group = [remaining.pop()]
            for i in group:
                for j in neighbors[i]:
                    if j in remaining:
                        remaining.remove(j)
                        group.append(j)
            ring = vertices[group]
            points = np.unique(ring[:, transverse], axis=0)
            if len(points) < 8:
                continue
            mean = points.mean(axis=0)
            q = points - mean
            fit, _, rank, _ = np.linalg.lstsq(np.column_stack((2 * q, np.ones(len(q)))),
                                              (q * q).sum(axis=1), rcond=None)
            radius = np.linalg.norm(q - fit[:2], axis=1)
            residual = abs(radius - radius.mean()).max()
            angles = np.sort(np.arctan2(*(q - fit[:2]).T))
            if rank == 3 and residual <= tolerance and radius.mean() > 2 * tolerance and max(
                    np.diff(np.r_[angles, angles[0] + 2 * math.pi])) < math.pi:
                if 'radius_range' not in selector or selector['radius_range'][0] <= radius.mean() <= selector['radius_range'][1]:
                    fits.append((ring, fit[:2] + mean, float(radius.mean()), float(residual), len(points)))
        if not fits or any(np.linalg.norm(item[1] - fits[0][1]) > tolerance
                           or abs(item[2] - fits[0][2]) > tolerance for item in fits[1:]):
            raise ValueError(f'Expected one circular ring at {station:g}; found {len(fits)} matching rings')
        ring, transverse_center, radius, residual, points = min(fits, key=lambda item: (item[3], -item[4]))
        center = [0.0] * 3
        center[axis] = float(ring[:, axis].mean())
        for index, component in zip(transverse, transverse_center):
            center[index] = float(component)
        centers.append(Vector(center))
        diagnostics.append({'center_m': list(centers[-1] * scale), 'radius_m': radius * scale,
                            'max_radial_residual_m': residual * scale, 'points': points})
    return centers[0], (centers[1] - centers[0]).normalized(), diagnostics


def section_contours(mesh, spec, scale):
    origin = Vector(spec['point'])
    normal = Vector(spec['normal']).normalized()
    tolerance = spec['tolerance']
    u = normal.orthogonal().normalized()
    v = normal.cross(u)
    vertices = [vertex.co - origin for vertex in mesh.vertices]
    distances = [point.dot(normal) for point in vertices]
    bins, points, adjacency = {}, [], {}
    neighbors = tuple(product((-1, 0, 1), repeat=2))

    def node(point):
        xy = (point.dot(u), point.dot(v))
        i, j = cell = tuple(math.floor(x / tolerance) for x in xy)
        for di, dj in neighbors:
            for index in bins.get((i + di, j + dj), ()):
                if math.dist(points[index], xy) <= tolerance:
                    return index
        index = len(points)
        points.append(xy)
        bins.setdefault(cell, []).append(index)
        return index

    mesh.calc_loop_triangles()
    edges, coplanar = set(), Counter()
    for triangle in mesh.loop_triangles:
        ids = tuple(triangle.vertices)
        ds = [0 if abs(distances[i]) <= tolerance else distances[i] for i in ids]
        if min(ds) > 0 or max(ds) < 0:
            continue
        hits = {node(vertices[i]) for i, d in zip(ids, ds) if d == 0}
        if not any(ds):
            coplanar.update(tuple(sorted(pair)) for pair in combinations(hits, 2))
            continue
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if ds[a] * ds[b] < 0:
                hits.add(node(vertices[ids[a]].lerp(vertices[ids[b]], ds[a] / (ds[a] - ds[b]))))
        if len(hits) == 2:
            edges.add(tuple(sorted(hits)))
    edges |= {edge for edge, count in coplanar.items() if count == 1}
    edges -= {edge for edge, count in coplanar.items() if count == 2}
    for a, b in edges:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)

    contours, ambiguous = [], []
    remaining = set(adjacency)
    while remaining:
        first = min(remaining)
        component, pending = {first}, [first]
        while pending:
            new = adjacency[pending.pop()] - component
            component.update(new)
            pending.extend(new)
        remaining.difference_update(component)
        if any(len(adjacency[i]) > 2 for i in component):
            ambiguous.append(len(component))
            continue
        ends = [i for i in component if len(adjacency[i]) == 1]
        closed = not ends
        path = [min(ends) if ends else first]
        previous = None
        while candidates := adjacency[path[-1]] - {previous}:
            nxt = min(candidates)
            if nxt == path[0]:
                break
            previous = path[-1]
            path.append(nxt)
        polygon = [(points[i][0] * scale, points[i][1] * scale) for i in path]
        pairs = list(zip(polygon, polygon[1:] + (polygon[:1] if closed else [])))
        contour = {'closed': closed, 'points_2d_m': polygon,
                   'length_m': sum(math.dist(a, b) for a, b in pairs)}
        if closed:
            cross = [a[0] * b[1] - b[0] * a[1] for a, b in pairs]
            twice_area = math.fsum(cross)
            contour['area_m2'] = abs(twice_area) / 2
            if abs(twice_area) > (tolerance * scale) ** 2:
                contour['centroid_2d_m'] = [math.fsum((a[k] + b[k]) * c
                    for (a, b), c in zip(pairs, cross)) / (3 * twice_area) for k in range(2)]
        contours.append(contour)

    def contains(polygon, point):
        x, y = point
        return sum((ay > y) != (by > y) and x < ax + (bx - ax) * (y - ay) / (by - ay)
                   for (ax, ay), (bx, by) in zip(polygon, polygon[1:] + polygon[:1])) % 2

    loops = [row for row in contours if row['closed']]
    for row in loops:
        row['nesting_depth'] = sum(contains(other['points_2d_m'], row['points_2d_m'][0])
                                   for other in loops if other['area_m2'] > row['area_m2'])
        row['role'] = 'inner' if row['nesting_depth'] % 2 else 'outer'
    status = ('ambiguous' if ambiguous or any(n > 2 for n in coplanar.values()) else
              'open' if len(loops) != len(contours) else 'closed' if contours else 'empty')
    return {'section_status': status, 'world_origin_m': list(origin * scale), 'world_normal': list(normal),
            'world_u': list(u), 'world_v': list(v), 'tolerance_m': tolerance * scale,
            'contours': contours, 'ambiguous_component_vertex_counts': ambiguous}


def driver_bound(step, operands):
    moving, reference, control = [obj.original for obj, _ in operands]
    axis, prop = step['axis'], step['property']
    animation = moving.animation_data
    if (any(obj.parent or obj.constraints or obj.rotation_mode != 'XYZ' for obj in (moving, reference))
            or reference.animation_data or not animation or animation.action or animation.nla_tracks
            or len(animation.drivers) != 1
            or any(moving.rotation_euler[i] != 0 for i in range(3) if i != axis)
            or any(reference.rotation_euler) or any(moving.delta_rotation_euler)
            or any(reference.delta_rotation_euler)
            or any(obj.scale[i] <= 0 or obj.delta_scale[i] <= 0
                   for obj in (moving, reference) for i in range(3))):
        raise ValueError('Expected an isolated single-axis Euler output and a fixed aligned reference')
    curve = animation.drivers[0]
    driver = curve.driver
    identity_modifiers = all(mod.type == 'GENERATOR' and mod.mode == 'POLYNOMIAL'
                             and not mod.use_additive and tuple(mod.coefficients) == (0, 1)
                             for mod in curve.modifiers)
    if (curve.data_path != 'rotation_euler' or curve.array_index != axis or curve.mute
            or not curve.is_valid or not identity_modifiers or driver.type != 'SCRIPTED'
            or not driver.is_simple_expression or driver.use_self
            or len(driver.variables) != 1):
        raise ValueError('Selected channel has no supported active scalar driver')
    variable = driver.variables[0]
    target = variable.targets[0]
    if (variable.type != 'SINGLE_PROP' or target.id != control
            or target.data_path != '[' + json.dumps(prop, ensure_ascii=False) + ']'):
        raise ValueError('Driver target does not match the selected command')

    def literal(node):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -literal(node.operand)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and math.isfinite(node.value):
            return node.value
        raise ValueError('Driver bound must be a finite numeric literal')

    def call(node, name):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == name and len(node.args) == 2 and not node.keywords)

    expression = ast.parse(driver.expression, mode='eval').body
    factor = 1
    if isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.Mult):
        factor = literal(expression.right)
        expression = expression.left
    if not (factor > 0 and call(expression, 'min') and call(expression.args[1], 'max')):
        raise ValueError('Driver is outside the supported min(upper, max(lower, input)) clamp form')
    inner = expression.args[1]
    if not isinstance(inner.args[1], ast.Name) or inner.args[1].id != variable.name:
        raise ValueError('Clamp does not directly bound the selected driver variable')
    lower = literal(inner.args[0]) * factor
    upper = literal(expression.args[0]) * factor
    if not -math.pi < lower <= upper < math.pi:
        raise ValueError('Driver range is inverted or leaves the principal angular interval')
    reading = operands[2][0].get(prop)
    measured = (operands[1][1].to_quaternion().inverted() @ operands[0][1].to_quaternion()).to_euler()[axis]
    if (type(reading) not in (int, float) or not math.isfinite(reading)
            or not math.isclose(measured, min(upper, max(lower, reading * factor)), abs_tol=1e-6)):
        raise ValueError('Evaluated output does not match the clamp at the observed input')
    return {'value': upper, 'unit': 'rad', 'lower_bound_rad': lower,
            'driver_expression': driver.expression, 'driver_target': target.data_path}


def measure(step, records, scale, output):
    kind = step["kind"]
    keys = step["objects"]
    if kind == "view":
        return image(records, step, output)
    operands = [records[key] for key in keys]
    if kind == 'driver_bound':
        try:
            return driver_bound(step, operands)
        except (SyntaxError, OverflowError) as exc:
            raise ValueError('Invalid scalar driver expression') from exc
    if kind == "interference":
        return interference(*operands, scale)
    if kind == 'clearance':
        raise ValueError('Clearance requires pose-registered CAD solids')
    if kind in {"axis_angle", "axis_offset"}:
        if 'features' in step:
            (point, first, fit1), (origin, reference, fit2) = [
                mesh_axis(operand, selector, scale) for operand, selector in zip(operands, step['features'])]
            fits = {'feature_fits': [fit1, fit2]}
        else:
            matrices = [operand[1] for operand in operands]
            axes = [matrix.to_3x3() @ Vector(axis) for matrix, axis in zip(matrices, step['axes'])]
            if any(not axis.length for axis in axes):
                raise ValueError("Degenerate evaluated axis")
            first, reference = [axis.normalized() for axis in axes]
            point, origin = [matrix @ Vector(p) for matrix, p in zip(matrices, step["origins"])]
            fits = {}
        angle = math.atan2(first.cross(reference).length, abs(first.dot(reference)))
        offset = (point - origin).cross(reference).length * scale
        return {"value": angle if kind == "axis_angle" else offset,
                "unit": "rad" if kind == "axis_angle" else "m",
                "world_origins_m": [list(point * scale), list(origin * scale)],
                "world_axes": [list(first), list(reference)], **fits}
    if kind in {"pose", "distance", "angle", "translation", "rotation"}:
        matrices = [operand[1] for operand in operands]
        world = matrices[0]
        if len(matrices) == 2:
            origin, orientation, _ = matrices[1].decompose()
            basis = orientation.to_matrix().to_4x4()
            basis.translation = origin
            relative = basis.inverted() @ world
        else:
            relative = world
        axis = step.get("axis", 0)
        if kind == "pose":
            return {"matrix": [list(row) for row in relative], "translation_m": list(relative.translation * scale),
                    "quaternion_wxyz": list(relative.to_quaternion())}
        orientation = relative.to_quaternion()
        values = {"distance": (relative.translation.length * scale, "m"),
                  "translation": (relative.translation[axis] * scale, "m"),
                  "angle": (2 * math.atan2(math.hypot(orientation.x, orientation.y, orientation.z),
                                           abs(orientation.w)), "rad"),
                  "rotation": (relative.to_euler()[axis], "rad")}
        value, unit = values[kind]
        return {"value": value, "unit": unit}
    mesh = mesh_copy(operands[0])
    try:
        if kind == 'section_contours':
            return section_contours(mesh, step['plane'], scale)
        if kind == "dimension":
            axis = step["axis"]
            low, high = bounds(mesh)
            return {"value": (high[axis] - low[axis]) * scale, "unit": "m"}
        stats = mesh_stats(mesh)
        if 'section_catalog' in step:
            catalog = step['section_catalog']
            axis, resolution = catalog['axis'], catalog['resolution']
            counts = Counter(round(vertex.co[axis] / resolution) for vertex in mesh.vertices)
            stats['section_stations'] = [{'station': station * resolution, 'vertices': count}
                                         for station, count in sorted(counts.most_common(64))]
        return stats
    finally:
        bpy.data.meshes.remove(mesh)


def motion_source(approved):
    text = bpy.data.texts.get('CAD Motion.py')
    source = text.as_string() if text else None
    signature = hashlib.sha256(source.encode()).hexdigest() if source is not None else None
    if approved and signature != approved:
        raise ValueError('Embedded CAD Motion.py does not match the approved SHA-256')
    metadata = {'embedded_sha256': signature, 'enabled': bool(approved)}
    if not approved:
        return metadata, None
    namespace = {'__name__': 'approved_cad_motion'}
    exec(compile(source, 'CAD Motion.py', 'exec'), namespace)
    updater = namespace.get('cad_motion_update')
    if not callable(updater):
        raise ValueError('Approved motion source has no cad_motion_update entry point')
    return metadata, updater


def main(request, output):
    if request['mode'] == 'cases':
        completed = []
        for item in request['cases']:
            key = item['case']['id']
            destination = output.with_name(f'{key}.json')
            if not destination.exists():
                originals = []
                try:
                    for command in item['case'].get('inputs', []):
                        obj = bpy.context.scene.objects[command['object']]
                        if command['channel'] == 'property':
                            owner, selector = obj, command['property']
                        else:
                            owner, selector = getattr(obj, command['channel']), command['axis']
                        originals.append((obj, owner, selector, owner[selector]))
                    data = main({**item, 'mode': 'case',
                                 'trusted_motion_sha256': request.get('trusted_motion_sha256')}, destination)
                    result = {'status': 'ok', 'data': data}
                except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
                    result = {'status': 'error', 'reason': str(exc)}
                finally:
                    for obj, owner, selector, value in reversed(originals):
                        owner[selector] = value
                        obj.update_tag()
                temporary = destination.with_suffix('.tmp')
                temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')
                temporary.replace(destination)
            completed.append(key)
        return {'completed': completed}
    motion, updater = motion_source(request.get('trusted_motion_sha256'))
    if request["mode"] == "inspect":
        return {**snapshot(objects()), 'motion_source': motion}
    case = request["case"]
    reference = None
    if 'interference_reference_frame' in request:
        scene_at({'frame': request['interference_reference_frame']})
        if updater:
            updater()
            bpy.context.view_layer.update()
        reference = {name: matrix for name, (obj, matrix) in objects().items() if obj.type == 'MESH'}
    scene_at(case)
    if updater:
        updater()
        bpy.context.view_layer.update()
    records = objects()
    scale = bpy.context.scene.unit_settings.scale_length
    if request['mode'] == 'geometry':
        return {'frame': case['frame'], 'mm_per_unit': scale * 1000,
                'cad_poses': cad_poses(records, request.get('cad_pose_objects', [])),
                **geometry_check(records, scale)}
    scene = bpy.context.scene
    result = {"frame": scene.frame_current + scene.frame_subframe, "commands": case.get("inputs", []), "measurements": {},
              'measurement_receipt_version': 1,
              'motion_source': motion}
    pose_objects = set(request.get('cad_pose_objects', []))
    if reference is not None:
        result['automatic_interference'] = auto = motion_interference(records, reference, scale, request['steps'])
        pose_objects.update(name for pair in auto['pairs'].values() for name in pair['objects']
                            if name in request.get('interference_cad_objects', []))
    if pose_objects:
        result.update(cad_poses=cad_poses(records, pose_objects), mm_per_unit=scale * 1000)
    result["observed_inputs"] = []
    for command in result["commands"]:
        obj, matrix = records[command["object"]]
        channel = command["channel"]
        actual = obj.get(command["property"]) if channel == "property" else getattr(obj, channel)[command["axis"]]
        result["observed_inputs"].append({"command": command, "evaluated_value": actual,
                                          "matrix_world": [list(r) for r in matrix]})
    # Rendering changes visibility and the scene camera, so do it after numeric measurements.
    for step in sorted(request["steps"], key=lambda row: row["kind"] == "view"):
        try:
            path = output.with_name(f"{output.stem}-{step['id']}.png")
            if step['kind'] == 'view':
                path.unlink(missing_ok=True)
            result["measurements"][step["id"]] = {"status": "ok", **measure(step, objects(), scale, path),
                                                   'executed_step': step}
        except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
            result["measurements"][step["id"]] = {"status": "error", "reason": str(exc)}
    return result


if __name__ == "__main__":
    request_file, output_file = map(Path, sys.argv[sys.argv.index("--") + 1:])
    result = main(json.loads(request_file.read_text()), output_file)
    output_file.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
