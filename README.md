# SCMeTA2 0.4.0

A local web workbench for CyESI single-cell mass spectrometry, from scan-level signals to annotated cell-by-feature matrices and statistical analysis. The Python package is named `scMM`.

## Background

Cellular electrospray ionization mass spectrometry (CyESI-MS) measures metabolic signals from individual cells and provides a route to studying cellular metabolic heterogeneity. The method was introduced by Yao and colleagues in *Analytical Chemistry*. [CyESI method paper](https://doi.org/10.1021/acs.analchem.9b01419)

SCMeTA2 connects mass-spectral processing with cell-level analysis. It constructs an m/z feature axis from summed MS1 spectra, locates cell events using reference-ion extracted ion chromatograms, and extracts feature intensities for the detected cell frames. The original software workflow was reported in a study of continuous single-cell monitoring of microalgal oxidative-stress responses. Version 0.3.0 extends that workflow with an interactive browser interface, reversible filtering, compound annotation, and configurable visualization. [Original workflow paper](https://doi.org/10.1021/acs.analchem.6c04519)

![SCMeTA2 processing workflow](docs/images/workflow.png)

## Download and start

Download and extract the complete `SCMeTA2-GUI-0.4.0.zip` folder. The distribution contains Python source, configuration files, documentation, and Windows setup and launch scripts. [Download SCMeTA2 0.4.0](https://scmm.org.cn/downloads/SCMeTA2-GUI-0.4.0.zip) · [SCMeTA2 website](https://scmm.org.cn/) · [Documentation](https://scmm.org.cn/en/docs/) · [中文文档](https://scmm.org.cn/docs/) · [Previous releases](https://github.com/creeper349/SCMeTA2/releases)

This update adds composable m/z operations, parallel peak processing, workflow-aligned TIC/EIC previews, and Thermo PRM export with instrument-specific AGC settings. See the [release notes](RELEASE_NOTES_0.4.0.md), [upgrade guide](UPGRADE_TO_0.4.0.md), and [language pack guide](docs/languages.md).

Existing installations can use a matching patch directly in the original software folder.

- [Patch from 0.3.0-fix](https://scmm.org.cn/downloads/SCMeTA2-GUI-0.4.0-patch-from-0.3.0-fix.zip)
- [Patch from 0.3.0](https://scmm.org.cn/downloads/SCMeTA2-GUI-0.4.0-patch-from-0.3.0.zip)
- [Patch from 0.2.0](https://scmm.org.cn/downloads/SCMeTA2-GUI-0.4.0-patch-from-0.2.0.zip)

### Windows quick start

1. Extract the complete release. If Conda is missing, setup downloads official Miniconda and asks you to accept its license before installation.
2. Open the extracted `SCMeTA2-GUI-0.4.0` folder and run `setup_scmm.cmd`.
3. Choose whether to install the optional Thermo RAW reader when prompted. The installer presents the official reader license.
4. Run `start_scmm.cmd`. Open **http://127.0.0.1:8501** in the browser and keep the launch terminal running during analysis.

From PowerShell in the software folder, the same steps are available as commands.

```powershell
.\setup_scmm.cmd
.\start_scmm.cmd
```

The setup script creates or reuses `.scmm-env` and installs missing or incompatible dependencies. To use an existing Python 3.11 instead, run `setup_scmm.cmd --python "C:\Python311\python.exe"`. Error messages remain visible in the terminal. The read-only environment check is available with `setup_scmm.cmd --check`.

Thermo RAW access uses `pythonnet` and the official Thermo Fisher Scientific RawFileReader assemblies. On Windows, the supplied Net471 assemblies require .NET Framework 4.7.1 or later. mzML and mzXML inputs are read through pyOpenMS.

See the [Windows installation guide](INSTALL_SCMM_GUI.md) and the [bilingual setup and usage guide](WINDOWS_SETUP_AND_USAGE_BILINGUAL.md) for installation, upgrades, optional components, and troubleshooting.

### 中文快速开始

首次使用时，完整解压发行包，依次运行 `setup_scmm.cmd` 和 `start_scmm.cmd`。配置脚本复用已有环境并补齐缺失依赖，缺少 Conda 时自动下载官方 Miniconda，经用户确认许可条款后安装。Thermo RAW 读取组件在用户选择安装后配置。浏览器访问 `http://127.0.0.1:8501`。

所有页面统一使用紧凑布局。相关功能按标签页分组，各节内容直接展示。页面底部的「运行记录」可滚动查看最近的输出。任务失败时，页面顶部显示失败步骤、进度和原因。前往「运行记录」可复制完整堆栈，或下载该任务的错误报告。

已经安装过 SCMeTA2 的电脑，可先备份分析结果和自定义参数，将新版本源码更新到原软件目录，保留 `.scmm-env`，再运行一次 `setup_scmm.cmd` 和 `start_scmm.cmd`。自定义默认参数位于 `scMM/config/defaults.json`，更新后可按需合并到新配置中。详细步骤见[安装与更新说明](INSTALL_SCMM_GUI.md)。

## Analysis workflow

The workflow guides below describe the current [main branch](https://github.com/creeper349/SCMeTA2/tree/main). When updating an existing source installation, run `setup_scmm.cmd` again to refresh the native kernels before launching SCMeTA2.

### 参数优化与结果查看

以下说明对应 `main` 分支源码。软件启动时默认打开「数据导入与峰提取」。批量处理前，可先进入左侧第一栏「参数优化」。

[参数优化实操指南](docs/parameter_optimization.md) · [对照离子清单与来源](docs/optimization_ions.md) · [细胞提取、特征筛选与谱图回看](docs/processing_controls.md)

1. 在「流程试算」中点击「从文件处理复制」，或单独选择代表性文件和时间段。可运行至选定节点查看信号，也可以点击「完整试算」后比较参数。
2. 在「对照离子」中选择[背景和细胞离子清单](docs/optimization_ions.md)，按采集极性和实际体系勾选目标。可以手动添加、批量粘贴或导入 CSV、TSV、XLSX，保存为个人默认清单。优化页保存的流程会一并记录对照库和匹配容差。
3. 「试算质控」展示细胞数、每细胞检出特征数、全零细胞及 S 分布。选中明细行即可定位 EIC 与质谱图。点击 EIC 后可标记可信脉冲、弱脉冲或背景区间。
4. 「参数比较」提供四种操作。点击图中的点、色块或表格行选择一组参数，点击「设为基准」可用这组结果衡量其它组合的变化。换文件、裁剪范围或流程后，先重新试算。
5. 「变化明细」可复核增减的对照、候选特征和细胞。选定参数后可用「独立验证」逐文件验证。点击「应用此方案到文件处理」会先完整试算，成功后同步流程参数，保留正式任务的文件、裁剪范围和输出位置，支持撤销。回到「数据导入与峰提取」启动正式处理。

| 想解决的问题 | 选择 | 操作 |
|---|---|---|
| 单独调整一个阈值会怎样？ | 单参数趋势 | 输入取值范围，例如 `0:1:0.025`。固定窗口时会提示对照命中数首次下降的临界值，可恢复默认扫描范围。 |
| 两个阈值如何搭配？ | 双参数热图 | 选两项参数，点击色块查看该组合。 |
| 哪些组合满足检出要求？ | 筛选三参数组合 | 分别给出特征信噪比、最大零值比例、S 下限的多个取值。计算全部组合后，设置背景命中数、细胞特征检出率或全零细胞比例要求，按行查看。 |
| 换参考离子、节点顺序或提峰方式有什么影响？ | 比较两次完整试算 | 保存当前结果为 A，点击「调整参数并试算 B」，在相同文件和裁剪范围上完成第二次试算，查看参数、指标和细胞窗口变化。 |

**背景误检率**为已确认细胞中检出的背景对照数除以可评估的背景对照数。分母只计筛选前匹配到候选峰且有 EIC 信号的对照，按实测峰去重，排除参考离子及与细胞对照重合的峰。无可评估对照时显示「—」。该比例仅反映所选对照的表现，建议结合空白样本或非脉冲时段核实背景身份。

**对照集 FDP** 为检出的背景对照数除以检出的两类对照总数。「独立验证」在未参与调参的文件上估计对照集 FDR。ROC 和 PR 评价筛选前 S 对两类对照的区分能力。全部特征中未标记的部分另列数量。

完成正式处理或加载 H5AD 后，在「数据导入与峰提取 → 结果查看」查看 TIC、EIC、MS1 质谱、细胞提取、叠加谱与候选特征和 Lockmass 质控。已保存的预览可直接回看，读取其他帧时可重新定位原始文件。

### 细胞筛选与聚类评估

在“按质谱文件赋予实验标签”中，可勾选参与后续分析的源文件。选择保存在 H5AD 中，重新应用全部文件即可恢复。
在“降维、聚类与轨迹 → 聚类评估”中，先用“当前聚类诊断”查看各簇的细胞数、轮廓系数分布和重抽样恢复度。选择已知细胞类型等参考标签后，还可查看每个簇的类别组成，判断哪些类别容易混合或被拆开。

“参数比较与建议”可在相同细胞上逐个试验聚类数、图分辨率或邻居数，以及 DBSCAN 的 `eps` 或 `min_samples`。例如，可固定邻居数，比较多个 Leiden 分辨率，再按最低细胞覆盖率与优先指标选值。页面显示与当前参数的差值和各指标的变化曲线。可将比较表下载为 CSV，也可把任一候选的细胞标签写入新的 `obs` 列。

### 数据导入与峰提取

数据导入默认使用「先找细胞，再提特征」。在「提取参考信号」中选单个 m/z、总离子流（TIC）或宽窗口 EIC，再由「识别细胞脉冲」确定细胞窗口。后续仍在细胞帧叠加谱上查找候选 m/z，逐特征提取 EIC 并定量。单个 m/z 和特征 EIC 默认使用「每个目标取最近质心」，并启用「复用原始 Profile 帧附带的质心峰表」。

| 参考信号 | 每帧如何取值 | 适用情形 |
|---|---|---|
| 单个 m/z | 提取一个离子的 EIC，可选质心匹配、质量窗口或线性插值 | 有稳定的细胞标志离子 |
| 总离子流（TIC） | 取所选帧整张谱的总离子强度 | 先观察整体信号中是否存在明显脉冲 |
| 宽窗口 EIC | 在有效质量范围内输入下限和上限，包含两端，可选求和或最大值 | 用某段 m/z 内的一组离子识别脉冲 |

切换参考信号后，在「参数优化」查看脉冲及基线，再调整强度比、参考信号 SNR 和最低峰高。仪器局部噪声倍数用于单个 m/z。TIC 和宽窗口可以按非零信号分位数或手动峰高筛选。结果中的参考信号说明保存在 `uns["reference_signals"]`，各细胞的峰高、峰宽、峰顶帧、强度比和 SNR 写入 `obs`。

需要多个条件时，从「有效质谱帧」分别连接「提取参考信号 → 识别细胞脉冲」，再用「细胞窗口逻辑运算」取交集或并集，可继续串联。将合并窗口连接到叠加质谱和特征降噪的细胞窗口输入。使用先叠谱的模板时，可将独立的参考信号直接接到「识别细胞脉冲」，保留特征 EIC 到降噪的连接。旧流程文件沿用原有节点和参数。

侧栏「导入插件」支持添加流程节点或更换特定节点的提取算法。见[开发说明和示例](docs/algorithm_plugins.md)及[真实文件逐值验证](docs/workflow_refactor_verification.md)。

**有效质谱帧 → 更多设置** 集中配置 Centroid 重建。软件逐帧读取谱图类型，缺少类型标记时依据采样点分布推断。原始 Profile 帧保留采样值。Centroid 帧先应用已启用的 lockmass 校正，再按峰形和分辨率重建为 Profile，供谱图叠加和三种 EIC 算法共用。重建帧的质心匹配从重建曲线重新提峰。可在「结果查看」检查原始 TIC 和单帧原谱。

默认按峰顶高度重建高斯峰，每个半高全宽采样 5 点，每侧计算 2.5 个半高全宽。也可选择积分面积、洛伦兹峰或伪 Voigt 峰。重建峰宽为 `FWHM = m / R(m) × 峰宽倍数`。分辨率模型可选 Orbitrap、恒定分辨率或自定义幂律。请根据仪器的分辨率标定选择模型。处理流程的参数和帧类型计数分别保存到 H5AD 的 `uns["processing"]["centroid_profile"]` 与 `uns["processing"]["frame_types"]`。

「逐文件寻峰，取候选 m/z 并集」先独立寻峰，再按 ppm 合并质量轴并用这条轴对各文件定量。需要让每个文件沿用各自的候选质量轴时，使用「逐文件寻峰与定量，再合并结果」。

在画布上添加「导入叠加谱」并连接「提取候选 m/z」，或添加「导入 m/z 清单」并直接连接「提取 EIC」的目标 m/z 输入。选中导入节点可上传 CSV、TSV 或 TXT；叠加谱应有 m/z 和强度两列，清单每行一个 m/z。完成提峰后，可以下载各叠加谱、候选或最终特征清单，以及流程生成的候选 m/z 并集。

**定量并输出 H5AD → 特征筛选**　新流程默认要求最大零值比例 ≤ 0.995，细胞增强分数 S ≥ 0.10。前者按 Feature SNR 判定后的有效细胞统计，后者使用 SNR 截断前的 EIC。设每帧残差为 $R=I-B$，细胞定量窗口覆盖的帧为 $C$，其余帧为 $N$，则

$$
S = \frac{\operatorname{mean}_C(R)-\operatorname{mean}_N(R)}
{\operatorname{mean}_C(|R|)+\operatorname{mean}_N(|R|)}.
$$

S 衡量每个 m/z 的信号在细胞脉冲期间相对背景增强的程度。分子是窗口内外扣除基线后的平均强度差，分母用两侧的平均绝对残差之和归一化，因此 S 无量纲，范围为 −1 到 1。S 为正表示窗口内平均信号更强，为负表示窗口外更强，接近 0 表示相对差异小。两侧残差全为 0 时记为 0。

例如，若残差均非负，窗口内的平均残差为窗口外的 3 倍，则 S = (3 − 1) / (3 + 1) = 0.5。整条 EIC 与基线同时放大相同倍数，S 保持不变。单次脉冲也可能得到高分，可结合检出细胞数复核。把 S 下限设为 −1 可仅记录分数。载入已保存零值比例、尚无 S 参数的旧方法时，默认沿用原筛选方式。

多文件逐文件筛选再取并集。单文件的 `var["feature_enrichment"]` 保存 S，合并后这一列显示各文件中通过筛选的最高分。`uns["feature_filter"]` 按文件序号保存源文件名、全部候选 m/z、分数、检出细胞数、零值比例与保留标记，便于排查组间缺失。

在「数据导入与峰提取」的流程图中，参考离子 EIC、特征 EIC、跨文件与逐文件叠谱、候选 m/z 提取和特征降噪分别提供「线程并行」开关，默认开启并自动分配线程。各节点可单独关闭或指定上限。处理多个文件时还可开启「按文件并行」。图形界面固定使用新版 C/Cython 内核。通过 Python 包调用时，传入 `backend="python"` 可使用原算法。点击顶部「CPU 与内存占用」展开监控，点击「停止计算」可结束正在运行的提峰任务。[设置与运行说明](docs/spectrum_acceleration.md)

点击流程图上的节点，在右侧修改参数。参考离子 EIC 和特征 EIC 可以分别选择窗口提取、质心匹配或 Profile 线性插值。点击「保存流程」将流程名称、节点、连线、布局及所有节点参数保存到同一个 `.SCMeTA-workflow.json` 文件。在「模板与方法文件」中选择该文件，点击「加载流程」即可一并恢复。旧版独立参数文件可通过同一入口更新当前流程中对应的节点。

更换输入文件时，自动识别的 m/z 范围和分辨率随新文件更新，缺少相应元数据时沿用流程文件中的值。手动设置的值保持不变。每批次需选择质谱文件，并为导入节点选择相应的外部谱图或清单。H5AD 的 `uns["processing_workflow"]` 保留本次流程和生效参数。

可在左侧“导入插件”加载可信 ZIP 插件包。Palantir 作为独立插件提供，导入后出现在“降维、聚类与轨迹”中。插件扩展入口和示例见 [SCMeTA2 插件指南](docs/plugins.md)。

### 代谢物富集分析

在「统计与监督学习 → 代谢物富集分析」选择或上传 `.obo` 或 `.obo.gz` 文件。脂质分析可手动选择 [`lib/LION.obo`](lib/LION.obo)。指定注释来源，点击「预览本体映射」核对覆盖率。

在「按 obs 分组比较」中选择 `obs` 分组列和参与比较的组别。选两组时按选择顺序比较 A 与 B，可分别分析上调和下调物质。选三组及以上时，程序用单因素 ANOVA 或 Kruskal–Wallis 检验整体差异，以显著物质或无方向的统计量进行富集分析。超几何检验、Signed KS 和 GSEA 均支持 S2IsoMEr 候选抽样。点击气泡或柱条可查看命中物质。详见[富集分析使用说明](docs/metabolite_enrichment.md)。

### 趋势、批次校正与预测

**趋势分析。** 在“统计与监督学习 → 趋势分析”中选择伪时序、采集时间或浓度列。散点、六边形密度图和等高线图都叠加分箱趋势。每个趋势簇左侧显示成员曲线和中位趋势，右侧显示手选特征的热图。簇号可写入 `var`，两类交互图均可通过“图片导出”使用 Matplotlib 重绘。层次聚类、Leiden 和 Louvain 支持相关、余弦、欧氏和曼哈顿距离，K-means 使用欧氏距离。

**批次校正。** “预处理与质量控制”支持按批次对齐位置及尺度、线性模型去批次和 ComBat。后两种方法可指定需保留的协变量。校正作用于当前有效细胞和特征，输出写入新 layer，其他位置沿用输入层。已有同名层时自动追加编号。插件可注册新的校正方法。

**分类与预测。** 可按细胞分层抽样，或按文件、供体等 obs 字段整组划分。整组模式在交叉验证中也保持组间隔离。启用网格搜索后，验证折内再调参，并在全部训练数据上选择最终参数。可选留出独立测试集，或使用折外预测评估分类表现。提供每折评分、划分清单、模型系数或重要性，以及带 Matplotlib 重绘入口的 SHAP 交互图。SHAP 依赖图可用另一特征的值着色。

在“模型解释与保存”中下载拟合后的 `.skops` 文件。在“加载模型与预测”中可将它应用于当前数据或外部 H5AD，使用与训练等价的预处理和输入层。支持按特征 ID 对齐，或用明确的 ppm 容差对齐 m/z。预测表包含类别及各类概率。已有校正、插补或特征选择若依赖样本总体，在独立预测实验中应基于训练样本确定这些步骤。

**Pertpy。** 从左侧导入插件可使用扰动空间、距离与相似性、细胞扰动潜空间和亚群组成变化分析。细胞潜空间可以写入 `obsm`。亚群占比可按样本或供体检验，并可使用 scCODA。首次运行会在本机配置独立的 Python 环境。[SCMM-Pertpy.zip](plugins/SCMM-Pertpy.zip) · [插件使用说明](plugins/scmm_pertpy/README.md)

### Import MS data and detect cells

- Read **mzML**, **mzXML**, or **Thermo RAW**, or reopen a processed **H5AD** dataset.
- Process a single file or a batch using the workflow canvas. Sum spectra across files before peak picking, merge candidate lists into one axis before quantification, or quantify each file on its own axis and merge the results. The cell-first template derives candidate peaks from confirmed cell frames and uses the full eligible frame range to estimate background noise.
- Use **Save workflow** to store the workflow name, layout, connections and all node settings in one `.SCMeTA-workflow.json` file. **Load workflow** restores them together. Legacy parameter files update matching nodes in the current workflow. Automatic m/z bounds and resolution follow the new input file when available and fall back to the saved values. Manual values stay fixed. Select the current batch and any external spectrum or m/z list after loading.
- Set the m/z range, instrument resolution, resampling density, reference ions, baseline windows, and signal thresholds.
- **Multithreading** is on by default for reference and feature EIC extraction, spectrum summation, candidate m/z detection and denoising. Each node lets you choose automatic allocation, set a thread limit or turn threading off. **File-level multiprocessing** remains optional. The GUI uses the current C/Cython kernels. For the original implementation, pass `backend="python"` to the Python API. Expand **CPU and memory** to monitor the job or click **Stop** to end extraction and its workers.
- **Eligible MS frames → More settings** controls automatic centroid reconstruction. Each acquired centroid scan is converted to a sampled profile after optional lock mass correction. Summation, reference EICs and feature EICs share this reconstruction. Original profile scans keep their acquired samples and can reuse an accompanying peak table. Choose Gaussian, Lorentzian or pseudo-Voigt peaks and match the resolving power model to your instrument. The run log reports scan counts by type. If a task fails, you can copy the full traceback or download the task log.
- Combine several reference ions by union or intersection. Reference-ion matching uses the specified ppm tolerance. A confirming reference peak must pass both the baseline ratio and the reference SNR threshold. The reference threshold follows the feature SNR threshold unless set separately. The reference noise floor is used for zero baselines and unavailable reference noise estimates. Review low-confidence candidates in the EIC and manage their inclusion using the `cell_keep_reference_snr` label.
- For per-frame internal calibration, enable **lock mass correction** on the **Eligible MS frames** node and enter the theoretical m/z of stable background ions. The default search half-width is 20 ppm. Common locks apply to every scan polarity, and positive/negative lists apply to their corresponding MS1 scans. The median of agreeing lock shifts corrects both spectrum summing and frame alignment. Frames with insufficient or conflicting locks retain their acquired mass axis. **View Results** shows per-file coverage, hit rates and drift, saved in `uns["lockmass"]`.
- Preserve `source_file` and the original zero-based `frame_id` for each cell. MS1 supplies the cell-by-feature matrix by default. Clear **Exclude MS2 scans** to include MS2 in spectrum summing and cell extraction. The resulting `obs["ms_level"]` records the original scan level.

### Parameter optimization

SCMeTA2 opens on **Data import and peak extraction**. Select **Parameter Optimization** in the sidebar to try settings on representative files. Trials run on a separate workflow draft. Start the production run from the import page to write the H5AD file.

1. In **Trial run**, choose **Copy from data import** or select files and a time interval. Run through a selected node to inspect **TIC / EIC and spectra**, or choose **Run full trial** to enable comparisons.
2. In **Control ions**, load a preset for the sample type and polarity. Review the separate cell and background tables. Check background signals in blanks and between pulses, especially when they rise during cell events. The [control library guide](docs/optimization_ions.md) covers presets, imports and sources.
3. In **Trial QC**, review cell counts, features per cell, all-zero cells and the distribution of S. Use the linked traces and spectra to mark trusted pulses, weak pulses and background intervals.
4. In **Parameter comparison**, pick the comparison that fits your question. Select a point, heatmap tile or table row, inspect **Changes** and check **Summary by file**.

| Comparison | Use it to |
|---|---|
| One parameter | Locate the first loss of a control as a threshold tightens. Changes to reference detection or peak picking trigger recalculation from the affected node. |
| Two-parameter heatmap | Vary two of Feature SNR, maximum zero fraction and minimum S while keeping the third at its trial value. |
| Filter three-parameter combinations | Screen all combinations against limits on background hits, cell control detection and all-zero cells. |
| Compare two full trials | Save trial A, change the workflow or its settings, then run B on the same files and intervals. Compare the resulting cell windows, features and controls. |

Fixed-window sweeps reuse candidate peaks and cell windows. New workflows default to a maximum zero fraction of 0.995 and a minimum S of 0.10. S measures enrichment of baseline-subtracted EIC intensity inside cell windows relative to the surrounding signal. Values range from −1 to 1. Set the minimum to −1 to record S without filtering on it.

The **background false-positive rate** is the fraction of evaluable background controls detected in confirmed cells. Evaluable controls match a candidate peak with EIC signal before filtering. Each peak counts once, excluding reference ions and peaks shared between control classes. A dash indicates no evaluable controls. The **control FDP** is the fraction of detected controls assigned to background. ROC and PR curves evaluate S alone using matched controls before filtering.

Use **Independent validation** to estimate mean control FDP on held-out files. Results describe the selected controls. **Save selected workflow** includes the control list and tolerance. **Apply to data import** runs a full trial first, then transfers the workflow settings while preserving the production files, crop ranges and output path. See the [step-by-step guide in Chinese](docs/parameter_optimization.md).

### Inspect signals and perform quality control

Open **Data import and peak extraction → View Results** after processing or loading an H5AD file to inspect TIC, EIC, MS1 spectra, cell-extraction previews, summed spectra and retained features. EIC views can overlay the detected cell frames for the selected source file.

The **TIC / EIC** and **Cell extraction preview** tabs automatically show up to 20 minutes of the first processed file. The TIC sums the original MS1 intensities. The cell extraction preview shows the aligned EIC, with shading for detected cell windows and crosses for cell frames. Select a feature or use an annotation field in `var` to label the traces. New results store the excerpt in `uns["eic_preview"]` for offline use when the H5AD is reopened.

Open **View Results → Lock Mass QC** after extraction with lock mass enabled. The tab shows calibration coverage for each file, the selected file's drift and applied shift, and the distribution of errors before and after correction for matched lock ions in the same calibrated frames. See **Calibration details** for lock-ion hit counts and rates. All plots use the saved H5AD records and can be exported as SVG or PNG.

Quality control includes detected-feature counts, original total intensities, per-file distributions, and pseudobulk comparisons. Cell and feature filters use reversible keep flags, with `1` for retained and `0` for ignored. Two-dimensional gating supports embedding coordinates, numeric cell metadata, feature intensities, and density colouring.

Newly processed datasets report `cell_peak_fwhm_s`, the median of the measurable per-reference baseline-corrected EIC widths at half maximum. The `reference_peak_fwhm_s_<label>` columns hold the individual widths. `cell_window_frames` counts scans inside the detection window and `cell_window_duration_s` uses the acquisition times at its scan bin edges. A peak width without two observed half-height crossings is recorded as missing.

Set the X and Y gate axes independently to linear or logarithmic scale. Apply an inclusive value range to a numeric `obs` field or an intensity feature to create an enabled, reversible cell filter. Under **Feature engineering**, choose inputs, enter a formula such as `v1/v2 * sqrt(v3)`, and save the result to `obs`. Undefined values are stored as missing. For supervised learning, select a subset of spectral features and optionally add numeric or categorical `obs` fields. Prediction data must contain the selected `obs` fields.

![Quality-control distributions](docs/images/quality-control.png)

*Quality-control interface example from the SCMeTA2 usage guide.*

### Preprocess, embed, cluster, and order cells

Normalization, standardization, and imputation are available from the GUI. Matrix layers preserve alternative processing results, and the sidebar selects the layer used for subsequent calculations.

| Analysis | Available methods and outputs |
| --- | --- |
| Normalization and transformation | Total intensity, maximum, quantile, PQN, z-score, log, and min–max |
| Imputation | Configurable methods including KNN and constant filling |
| Dimensionality reduction | PCA, UMAP, t-SNE, Isomap, and LLE |
| Clustering | KMeans, hierarchical, DBSCAN, Leiden, and Louvain, with labels written to `obs` |
| Trajectory analysis | Diffusion pseudotime, kNN graph geodesic, PCA pseudotime, and PAGA-like cluster-graph pseudotime |
| Embedding visualization | Colour by `obs` metadata or feature intensity, with configurable cmap and continuous colour scales |

Pseudotime values are stored in `obs`; diffusion components are stored in `obsm["X_diffmap"]`. Other embeddings are stored under their corresponding `obsm` keys.

![Embedding visualization](docs/images/embedding.png)

*Embedding interface example from the SCMeTA2 usage guide. The GUI exposes the embedding, colour source, metadata key, and colour palette.*

### Identify and annotate compounds

- Run the built-in deisotope procedure with configurable isotope spacing, abundance, ppm tolerance, and regression criteria.
- In **Isotope identification**, deconvolve unresolved carbon-isotope overlap in double-bond series and merge the measured isotopic signal into its source feature. The correction uses the original intensity data and the selected resolving power. It writes a separate layer and reports the candidate pairs and cells limited by the observed intensity.
- Match multiple MS1 databases and MS/MS libraries, with acquisition polarity and adduct selection.
- Collect precursor-matched MS2 scans from multiple DDA or PRM acquisitions in RAW, mzML, or mzXML format.
- Review candidate names, formulas, theoretical and observed m/z, ppm errors, isotope similarity, MS/MS similarity, and matched fragments in a dynamically loaded table.
- Compare measured and library MS/MS in a mirror-spectrum dialog.
- Select source MS files and sample cell frames to construct an annotation-supporting summed spectrum. Click a feature ID to locate its peak and associated isotope peaks.
- Accept individual candidates, all candidates, or the first candidate per feature. Use a field-mapping table to write selected annotation metrics to named `var` columns.
- Import CSV/Excel annotations by feature order, feature ID, var metadata, or ppm-based m/z matching. Select records and map several fields in one operation.

Regular lipids can be reported at sum-composition level. Candidate and representative-spectrum information remains available for review. See the [compound annotation guide](ANNOTATION_GUIDE.md) and [lipid nomenclature guide](LIPID_NOMENCLATURE.md) for formats, naming rules, scoring, and acceptance behaviour.

### Compare groups and build models

Untargeted differential analysis provides statistical tests, BH-FDR correction, FC, and up/down summaries. Targeted comparisons provide violin/box plots, optional individual points, configurable zero-value handling, and group-comparison tests.

The volcano plot uses continuous log2-FC colour and **−log10(FDR)** for both vertical position and point size. Choose a `var` field for labels, set label font size and count, or click points to toggle labels. Matplotlib export uses the current annotations and connects each label to its feature point.

Additional analyses include hierarchical heatmaps, WGCNA, regression with confidence intervals and permutation p-values, and supervised classification with LDA, PLS-DA, logistic regression, and random forests. Model evaluation includes cross-validation, R²/Q², ROC and precision–recall curves, calibration, and SHAP visualization. Optional SMOTE is fitted inside the training/CV pipeline.

Open **Statistics and supervised learning → Metabolite enrichment**. Enter a local path or upload an `.obo` or `.obo.gz` file. For lipids, you can select [`lib/LION.obo`](lib/LION.obo). Choose an annotation source and preview the mappings. Select an `obs` column and the groups to compare. For two groups, the first is A and the second is B. You can test increases and decreases in A relative to B separately. For three or more groups, one-way ANOVA or Kruskal–Wallis tests provide a single set of significant features or a ranking by F, H or −log10(P).

Hypergeometric ORA, signed KS and GSEA all support optional [S2IsoMEr](https://doi.org/10.1093/bioadv/vbaf100) candidate sampling. Combined q uses Fisher’s method across dependent draws. Review the fraction of significant draws alongside it. Click a bubble or bar to inspect matching compounds. Choose **Save to current data** and save the H5AD file to retain the report in `uns["metabolite_enrichment"]`.

Open **Statistics and supervised learning → WGCNA** to build a weighted network from the active layer and selected cells and features. Use cells or mean intensities grouped by an `obs` sample identifier, such as a file or donor. Inspect the soft-threshold diagnostics, dynamic tree cut and module tracks, topological overlap (TOM), eigengene and trait heatmaps, and hub feature networks. The feature table records module membership (`var["wgcna_module"]`), eigengene correlation (`var["wgcna_kME"]`), and within-module connectivity (`var["wgcna_kWithin"]`). Diagnostics, TOM and sample-level eigengenes are saved in `uns["wgcna"]`, with cell-level eigengenes also available in `obsm["X_wgcna"]` for cell-based networks.

Filter features by the values of a `var` field before previewing β or building the network. The dendrogram can focus on one module and show extra categorical or numeric color strips. The all-feature network keeps every feature in the fitted network, including nodes with no displayed edges. Both network views support node coloring by `var`. Select edges by TOM or absolute correlation, and map edge width and color independently. Signed correlation uses blue for negative values and red for positive values. The fitted Pearson or Spearman coefficients are stored in `uns["wgcna"]["correlation"]`. The **Correlation analysis** tab has separate sections for the correlation heatmap, pairwise association, and feature correlation distribution.

In **Clustering and embeddings → Trajectory**, infer an oriented minimum spanning tree of cluster medians in the selected representation. Set an optional maximum edge length to leave disconnected clusters unassigned. The branch key and its `_pseudotime` column are saved in `obs`. Click cells in sequence and add control points to draw an editable manual path. Both single-feature trends and trend clustering can use selected branch labels as a cell filter.

In **Differential features across groups**, choose an expression heatmap, a bubble plot, or a forest plot matrix. Bubble colors represent group means in the current layer and bubble area represents the positive raw-intensity detection fraction. Forest plot columns compare a selected group with the reference group, showing the difference of means and a Welch confidence interval. Use the independent sample identifier to aggregate replicate cells when applicable. [Welch interval reference](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/diffmean.htm)

Module–trait correlations are descriptive for cell-level networks. For pseudobulk networks, p-values and Benjamini–Hochberg FDR assume independent analysis units. Categorical traits use one-vs-rest comparisons with at least two analysis units on each side, and samples with mixed levels for that trait are omitted. See the [WGCNA reference](https://cran.r-project.org/web/packages/WGCNA/refman/WGCNA.html) and the [Python dynamic tree cut implementation](https://github.com/kylessmith/dynamicTreeCut).

Venn and UpSet plots compare feature or compound sets grouped by any selected `obs` key. For annotated-compound sets, select the `var` annotation column or accepted library candidates. Empty annotations and isotope features are filtered before counting. Grouped compound-class composition can be displayed as counts or percentages.

### Inspect and export results

The results page provides dynamically loaded cell-by-feature tables with optional frozen metadata headers. Save the dataset as H5AD and export tables or reports. Plot dialogs provide Matplotlib previews and PNG/SVG saving through a local file chooser. SVG exports preserve text objects.

![Results table](docs/images/results.png)

*Results interface example from the SCMeTA2 usage guide. Version 0.3.0 also provides dynamically loaded tables and selectable frozen metadata headers.*

## Data model

| AnnData field | Contents |
| --- | --- |
| `X` | Matrix selected for current analysis |
| `layers` | Raw intensities and alternative preprocessing results |
| `obs` | Cell metadata, source file, original frame ID, QC metrics, keep flags, clusters, and pseudotime |
| `var` | Feature m/z, keep flags, isotope assignments, and annotation fields |
| `obsm` | Cell embeddings and diffusion components |
| `uns` | Processing settings, source metadata, summed spectra, and annotation evidence |

## Python and command-line use

The source distribution also exposes the processing API and CLI.

```python
from scMM import CyESIData

data = CyESIData.load_from_file(
    r"D:\SCMeTA2_DATA\example.mzML",
    reference_mz=[734.5929],
    mz_range=(100.0, 1000.0),
    ppm_tol=5.0,
)
data.save("results/example.h5ad")
data.export_csv("results/csv")
```

Replace the example path and reference ion with values appropriate for the acquisition.

```powershell
scmm process sample.mzML results/sample.h5ad --reference-mz 734.5929
scmm inspect results/sample.h5ad
scmm export results/sample.h5ad results/csv
```

For development, install the editable package and run the tests.

```powershell
python -m pip install -e ".[web,ml,dev]"
python -m pytest -q
```

## Citation

When using SCMeTA2 for research, cite the original software workflow and the CyESI method.

1. Qiao, Y.; Zhao, B.; Cheng, R.; Peng, Y.; Ma, X.; Zhang, S. Twelve-Hour Dynamic Monitoring of Microalgae Response to Oxidative Stress by Single-Cell Metabolomics Analysis. *Analytical Chemistry* **2026**, *98* (44), 31041–31051. [DOI 10.1021/acs.analchem.6c04519](https://doi.org/10.1021/acs.analchem.6c04519)
2. Yao, H.; Zhao, H.; Zhao, X.; Pan, X.; Feng, J.; Xu, F.; Zhang, S.; Zhang, X. Label-free Mass Cytometry for Unveiling Cellular Metabolic Heterogeneity. *Analytical Chemistry* **2019**, *91* (15), 9777–9783. [DOI 10.1021/acs.analchem.9b01419](https://doi.org/10.1021/acs.analchem.9b01419)

## Support

Report reproducible issues through the [GitHub issue tracker](https://github.com/creeper349/SCMeTA2/issues). Include the software version, input format, relevant settings, and the terminal traceback.
