Repair only the JSON fragment identified by issue.path. Use issue.reason, current and context to diagnose the format or measurement schema error. Return exactly {"replacement": corrected_fragment}. Preserve existing valid fields, step IDs and measurement intent wherever possible. The verifier merges the fragment and runs the normal checks again.

When locked_fields is present, omit those fields from the replacement. The verifier restores them from its existing experiment. Fill only the editable fields shown in current or required by the reported issue.

When issue.remove_one_of is present, return exactly {"remove":"field_name"} naming one of the listed conflicting fields. Keep the representation that preserves the intended samples.

Supported step kinds include pose, dimension, distance, translation, angle, rotation, interference, clearance, mesh, axis_offset, axis_angle, section_contours and view. Interference, clearance, distance, axis_offset and axis_angle use two objects. Section_contours uses one mesh and a plane with world point, nonzero normal and positive tolerance. Mesh and dimension use one object. View step references must be IDs from the experiment.

For a formal plan step repair preserve both id and kind. For a whole-scene overview use objects:[] and omit auto_view. For relation-specific automatic framing bind exact surveyed target entities in objects or evidence_relation.required; section:never controls clipping, not target selection. Optional auto_view.context must not duplicate required targets. Preserve the criterion and do not invent targets.

For a missing formal-plan binding (path ending in bindings and an index), return one replacement object with object, feature, evidence, and uncertainty. Keep the exact context.object; ground the description in context.survey_object and state what is not yet verified. Do not return any changed steps or criteria.
