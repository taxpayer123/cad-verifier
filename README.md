# CAD 需求验证 Agent V2

在项目目录运行。Python 使用已创建的 `.venv`，无需额外安装 Python 包。Blender 路径和超时位于 `config/runtime.json`。

可选 `assembly-drive.json` 是建模端的装配声明，随 `.blend`、原生 STEP/B-Rep 和 `cad-provenance.json` 交付。v1 支持圆柱滑动副：声明导向件、滑杆、原生孔/轴面号、从零开始的行程、单独的 Blender 平移控制件和允许接触对。核验比较 CAD/Blender 基准包围盒、读取实际圆柱面，并只驱动控制件，在五个姿态读回输出和检查实体穿透。允许接触不豁免穿透。普通运行将装配核验纳入报告，`--assembly-only` 可单独核验（不调用大模型）。本功能不认证连续行程、载荷或任意关节类型。

v2 用于记录既有样本中待核验的装配和驱动关系。程序核对 Blender 对象和数值驱动属性是否存在，但不执行驱动，也不验证配合面、轴线和行程（这些字段必须为 `null`）。不设置接触豁免，不改变整机验收结论。雨伞、自行车和四缸发动机输入包均附有此类清单。

默认验收范围是 CAD 几何与运动学。需求逐字校验后，按 `config/runtime.json` 的 `verification_scope` 排除真人操作、实际载荷响应、未给参照的外部产品对比及数学连续证明。混合条目保留原引文与必测属性，只收窄验收问句和属性清单。排除内容只写入 `verification-scope-audit.json`，不进入实验或验收报告。范围内缺证仍报 `INCONCLUSIVE`；没有范围内条目则报 `NOT_APPLICABLE`，不报 `PASS`。

正式验收先独立检查勘察帧的几何：有登记的原生 CAD 时以实体结果为主，Blender 网格另报。包围盒排除不相交对，其余有效实体对尝试布尔求交，不设对数上限。原始记录分别在 `geometry-cad/evidence.json` 和 `geometry/evidence.json`；可用 `--geometry-only` 独立运行，不调用模型。默认检查不推定所有重叠都是缺陷，也不替代运动干涉验证。

模型请求默认等待响应头 300 秒，收到响应头后响应体读取超时为 1200 秒。模型超时自动重试，默认不设次数上限，同一范围内的重试间隔为 5 秒；计划修订超时先缩小范围，小批再次超时后拆成逐条修订。临时 HTTP 错误单独退避重试。正式测量默认每个实验启动一个 Blender 工作进程，不同需求可以并行执行。每个实验的 Blender 进程最多运行 600 秒，超时后保留已完成工况和日志。

1. 在 `config/model.local.json` 填写 `base_url`、`api_key` 和 `model`。默认使用 Responses 协议。若服务提供 Chat Completions，设置 `config/runtime.json` 中的 `wire_api` 为 `chat`。模型需要支持 JSON 对象输出和图像输入。任务文本、勘察信息和截图会随请求发送到配置的服务。
2. 每个输入目录提供 `task.md` 和一个 `.blend` 文件。运行以下命令启动整机验收。

```bash
.venv/bin/python verifier.py input/umbrella
```

仅勘察时使用 `--inspect-only`，无需配置模型。结果默认写入 `runs/<输入目录名>/v1/`。同一命令可续跑，`--revision 2` 可生成独立计划版本。`--out` 可指定输出目录，`--model-config` 可指定其他模型配置文件。代码、提示词或运行配置变动后，使用新版本或新输出目录，避免混用旧证据。

`acceptance-plan.json` 保存冻结计划、输入指纹和模型调用索引。每个工况保存 `checkpoint.json` 和 Blender 日志，最终产出 `report.md` 和 `report.json`。报告中的 `INCONCLUSIVE` 表示必测证据不足，`FAIL` 表示至少一项必测要求存在确证违例。

仅在确认更新只影响执行调度时，可以用 `--resume-execution-update` 续跑冻结计划并复用有效工况证据。程序核对任务、Blend、受信运动脚本、CAD 伴随文件和 worker 指纹，并验证原冻结计划的完整性。

规划中断后，用原命令续跑：`planning-checkpoint.json` 保存需求、预检证据、批次审查和待审计划；可追加 `--model-timeout 420` 延长读取超时。需求较多时先统一预检，再逐批生成和审查；全部批次通过后才做跨批次审查。批内缺陷和跨批冲突分别记账，同一缺陷最多修订三次，总退回默认最多 60 轮。发现原需求漏项时，Agent 按审查引用补充需求。

Blender 默认不自动执行内嵌脚本。若模型由内嵌 `CAD Motion.py` 驱动，静态勘察会报告其 SHA-256；审阅并信任脚本后可显式传入 `--trusted-motion-sha256 <SHA-256>`。该模式要求 Linux `bwrap`，使用无网络隔离进程、只读输入和独立工况输出。内嵌脚本只负责提供运动激励，仍以后台读取的实际位姿和网格判定。

正式规划前，模型先针对每条需求从本地预检目录列出证据清单。执行器按清单一次装配零件详情、测量摘要、输入读回及截图。预检视图不可用时，规划器可从定位、剖切、测量、运动采样和取景动作中选择正式替代测法。

正式执行发现缺口时，补测针对未决判据选择动作。同一工况的新有效探查证据会与原证据合并，按原冻结定性判据重判；已通过的分项不重做。报告记录补测检查点，数值条件仍由程序计算。没有证据证明违例时，补测未解决的事项保留为 `INCONCLUSIVE`，不会改报 `FAIL`。

脚本授权必须来自操作者，模型提议不能启用它。勘察会提取自定义控制属性的值和 Blender 属性说明，用于选择正确单位和有效激励区间；这些声明不是验收标准。视觉证据使用 CPU 渲染并检查可见像素，默认总览排除的展示平面会在证据中单独列出。

**可组合实验流**

模型根据任务和实际零件生成 `flow`，无需为每种产品编写测试代码。流程可组合 `reset`、`set_frame`、`set_inputs`、`release_inputs`、`sample` 和 `sweep`。例如先固定一个控制量并测基线，再扫描另一个控制量：

```json
[
  {"id":"init","op":"reset","frame":1},
  {"id":"hold","op":"set_inputs","inputs":[{"object":"Guide","channel":"location","axis":2,"value":0}]},
  {"id":"baseline","op":"sample","measurements":["pose"]},
  {"id":"travel","op":"sweep","axes":[{"object":"Slider","channel":"location","axis":2,"values":[0,0.1,0.2]}],"measurements":["pose","collision"]}
]
```

示例中的对象和测量 ID 由模型按实际装配绑定。多轴可用 `product` 生成笛卡尔积，或用 `zip` 配对扫描。判据可用 `samples` 指定比较哪些工况；`supplemental_flow` 用于预先规定缺证时的补测。审查模型会看到展开后的 `compiled_cases`，它和原流程一起冻结，每个采样独立取证、可续跑。旧的 `cases` 写法仍可用于生成新计划。完整协议见 `prompt/plan.md`。

流程节点之间只继承帧和输入覆盖，不继承 Blender 求解状态。保持或移除输入覆盖不是物理锁止或释放；扫描也不是连续检测。

正式执行先生成 `measurement-tasks.json`，跨需求按帧、输入和测量定义合并主工况，忽略实验和步骤的局部编号。默认每批最多 32 个工况，共用一个 Blender 进程；批内按工况保存结果，再分发到各实验检查点。已完成的证据续跑时不重算，补测按缺口单独执行。动态 CAD 实体测量目前仍按采样姿态计算。

项目规则可在 `project_rules` 中按规则 ID 配置，每条包含 `value`、`unit`、`operator`。默认规则为空，提取数值阈值时须引用任务中带明确单位的原文，例如 `2 mm` 或 `3%`，也可引用已批准规则。支持网格质量、世界坐标尺寸、相对位姿、轴线夹角和偏移、干涉体积、跨工况比较、固定视图及剖切图。截图随检查点记录哈希；丢失或改变后会重做该测量。

全行程干涉默认采用 `sampled_full_travel` 近似验收。原文未写“干涉”时，也应为可确定正常行程的必测机构运动规划扫查；越界诊断不计入正常行程。规划模型按设计确定单一驱动坐标、完整行程、最大采样间隔及其依据，审查核对覆盖范围和相关碰撞对。执行器检查端点、间隔及逐点判据。无明确穿透限值时，零体积穿透使用 `no_volume_interference` 项目规则。每个相关对在所有采样点均满足验收条件时可给出 `PASS`，报告标明采样近似和实际间隔。随功能工况触发的自动检测本身不保证完整覆盖。

精确局部间隙、穿透深度、受载或摩擦响应、连续区间干涉证明暂不支持。显式要求严格证明的项目保留缺证状态。

运行 `.venv/bin/python -m unittest -v` 验证流程编译、扫描、采样筛选、阈值单位、补测、缺证保护、断点续跑与冻结计划完整性。端到端测试使用真实 Blender 和本地模拟模型接口，不消耗模型额度。

### CAD 附件

三个标准样例目录包含 `task.md`、原始 `.blend`、`reconstructed.brep`、
`reconstructed.step` 和 `cad-provenance.json`。两个 CAD 文件是同一套默认姿态下的
平面片重建，不是原生 CAD，也不是两份独立证据。清单记录成功重建的实体、未通过的
网格壳和排除的展示对象。本项目测试配置启用 `accept_reconstructed_cad`，允许按提供的 B-Rep 实体做静态主检查，并对未拒绝任何壳且通过运动配准的零件做动态测量。关闭该配置时，这些附件只用于辅助诊断。来源仍保存在机器可读证据中。缺失几何不代表无干涉。配置 `cad_python` 为可导入 FreeCAD 和 Part 的 Python 环境，`cad_timeout` 为每次 CAD 进程上限。

可信原生附件应由导出或配准流程填写 `cad-provenance.json`：`provenance: "native_cad"`、`file`（STEP 或 B-Rep 文件名）、`cad_sha256`、`blend_sha256`、`unit: "mm"`、`frame` 和 `world_aligned: true`。CAD 必须已置于该 Blender 默认帧的世界坐标，轴向一致，以毫米表示。`objects` 的每项包含精确 Blender `object` ID 和 CAD 导入根下的零基 `child_index`（根为单实体时用 0）；配准流程必须验证导入后顺序。仅确认刚性对应的零件可设 `rigid: true`。文件哈希绑定映射与本次输入，并不证明人工提供的配准声明正确。

动态干涉用 Blender 实际输入后的采样矩阵，相对参考帧变换到 CAD 实体。局部网格发生变化、姿态不是刚体变换、未映射或 CAD 布尔失败时，记为 CAD 不可用并单列已有的 Blender 测量，不用静态值代替。报告明确区分有效采样和不可用采样；这不是连续区间证明。
