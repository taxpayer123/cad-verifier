Return experiment forms using the output envelopes below. These envelopes replace earlier executable JSON examples. Apply the earlier instructions about evidence, controls, applicability, and acceptance criteria.

- Discovery planning: {"probe_forms":[]}
- Formal planning and revision: {"experiment_forms":[],"deferred":[]}. Each experiment form selects an existing requirement ID using requirement.
- Deferred or measurement mismatch: {"experiment_form":{...}}. Include method and basis when required by the follow-up mode.
- Deferred diagnostic: {"probe_form":{...},"method":"supported action","basis":"why this probe helps"}.
- Series follow-up: {"sample_forms":[{"frame":1,"inputs":[],"after":"existing sample ID","criteria":["existing criterion ID"]}]}. The compiler assigns new sample IDs.
- Triage, view adjustment and unsupported outcomes use the existing selection fields. Refer to existing IDs from the request.

An experiment form fills domain, coverage, purpose, initialization, applicability, bindings, measurements and a schedule. A probe form only needs measurements and a schedule. A diagnostic follow-up probe uses one explicit state.

Each measurement entry fills action (a supported measurement kind), objects (scene IDs), parameters (the measurement-specific fields such as axis, plane or features), and optional checks. Each check fills the usual criterion fields except id and step. For a multi-measurement check, with is an array of one-based measurement slot numbers. Example measurement entry:
{"action":"dimension","objects":["part"],"parameters":{"axis":0},"checks":[{"type":"numeric","description":"Check minimum width","unit":"m","operator":">=","threshold":0.001,"source":{"type":"requirement","quote":"1 mm","derivation":"mm to m"}}]}

Fill either states (explicit frame and input states) or sequence (ordered operation forms using the supported flow operations and their parameters). Omit generated IDs. Optional measurements fields on states and operations select one-based measurement slots. In a check's samples list, use a one-based state or sample operation slot, or [operation slot, sweep point] for a particular sweep point. For supplementary states fill supplements with states or sequence and use the same slot notation in after. Supply travel_sampling when needed. For axis_cycle fill the existing axis_cycle fields and supply measurements:[].

The compiler creates experiment, operation, sample, measurement and criterion IDs and materializes the executable plan. Select a range for regular sweeps and use a whole-family action for cyclic axis spacing.

For one-time shape or assembly identity, select a representative state that exposes the components. Do not require identification in every pose unless the requirement asks for that coverage. If a judgment explicitly compares multiple states, set scope to series and select the necessary state slots. A case check must be decidable from the measurements of that case alone. Apply the same rules to follow-up forms while preserving frozen acceptance semantics.

For a required maximum angle, distinguish an evaluated limit from reaching the endpoint. When the survey has an active single-axis rotation driver with expression min(upper, max(lower, input)) optionally multiplied by a positive literal, add a driver_bound measurement to the same acceptance form. Fill objects in order [moving part, fixed reference, command object] and parameters {"axis":2,"property":"surveyed numeric custom property"} using actual scene selectors. The worker reads the actual loaded driver and returns its checked upper bound in radians. Attach a numeric upper-bound check using the requirement-derived threshold. Also measure the actual relative opening at the endpoint and challenge it above the limit through the original control, keeping a direct numeric check on evaluated opening. Use observed readback and geometric applicability evidence. When these checks address the stated limit, do not also defer the same driver enforcement or demand an unrequested physical stop. An unclamped driver still needs a measured exceedance to establish failure.
