Repair only the JSON fragment identified by issue.path. Use issue.reason, current and context to diagnose the format or measurement schema error. Return exactly {"replacement": corrected_fragment}. Preserve existing valid fields, step IDs, criterion type, samples, scope, additional_steps, contract_checks and measurement intent. Return only fields that need correction; the verifier merges the fragment and runs the normal checks again.

When issue.choose_primary_slot is present, return only {"replacement": 2}, replacing 2 with the selected allowed one-based measurement slot. Do not rewrite the criterion, its other operands, or any measurement.

When issue.choose_contract_criterion is present, return only {"replacement":["experiment-id/criterion-id"]} using the allowed IDs whose existing criteria genuinely cover the supplied obligation, or {"replacement":null} if none does. Do not rewrite a criterion or an experiment, and do not add evidence by assertion.

When locked_fields is present, omit those fields from the replacement. The verifier restores them from its existing experiment. Fill only the editable fields shown in current or required by the reported issue.

When issue.remove_one_of is present, return exactly {"remove":"field_name"} naming one of the listed conflicting fields. Keep the representation that preserves the intended samples.

Supported step kinds include pose, dimension, distance, translation, angle, rotation, interference, clearance, mesh, axis_offset, axis_angle, section_contours and view. Interference, clearance, distance, axis_offset and axis_angle use two objects. For section_contours, use one mesh in objects and exactly {"plane":{"point":[0,0,0],"normal":[0,0,1],"tolerance":0.000001}} for the plane fields; these numbers illustrate the schema only. Tolerance belongs inside plane. Mesh and dimension use one object. View step references must be IDs from the experiment.

For a formal plan step repair preserve both id and kind. For a whole-scene overview use objects:[] and omit auto_view. For relation-specific automatic framing bind exact surveyed target entities in objects or evidence_relation.required; section:never controls clipping, not target selection. Optional auto_view.context must not duplicate required targets. Preserve the criterion and do not invent targets.

For a missing formal-plan binding (path ending in bindings and an index), return one replacement object with object, feature, evidence, and uncertainty. Keep the exact context.object; ground the description in context.survey_object and state what is not yet verified. Do not return any changed steps or criteria.
