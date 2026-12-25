# SCMeTA2 插件

展开网页左侧“导入插件”，选择可信的 ZIP 插件包并点击“信任并导入插件”。插件由运行 SCMeTA2 的 Python 执行，可访问该进程能访问的数据和文件。导入的插件在当前网页会话内生效，可在同一面板卸载。

ZIP 中放一个顶层 Python 包目录，在其 `__init__.py` 中定义唯一的 `PLUGIN_ID` 和 `register(plugin)`。模块通过相对导入引用包内代码，资源文件可按 `__file__` 定位。

```text
sample_overview.zip
└── sample_overview/
    ├── __init__.py
    ├── panel.py
    └── resources/
        └── help.txt
```

下面是 `__init__.py` 的示例。它在侧栏新增页面，在“降维、聚类与轨迹”新增标签页，并在已有的“聚类”标签页中插入面板。

```python
from .panel import overview

PLUGIN_ID = "sample_overview"

def register(plugin):
    plugin.page("样本速览", overview)
    plugin.section("discovery", "样本速览", overview)
    plugin.section("discovery", "聚类输入速览", overview, under="clustering")
```

`panel.py` 中的 `overview(ctx)` 可用 `ctx.st.dataframe(ctx.data.obs.head(20))` 显示样本元数据。绘制前可检查用户是否已加载数据。

每个绘制函数获得 `ctx.st`、当前数据 `ctx.data` 和专属的控件键前缀 `ctx.key`。可用 `ctx.execute(title, run, on_success=save)` 运行耗时任务，`run(progress)` 计算结果，`save(result)` 在成功后提交数据修改。使用 `ctx.plot(figure, name)` 可接入交互绘图与导出。

| 页面 ID | 内置面板 ID，供 `under` 使用 |
| --- | --- |
| `data` | `extraction` |
| `preview` | `chromatogram`, `spectrum`, `cells`, `processed` |
| `preprocess` | `normalize`, `impute`, `batch`, `cell_filters`, `feature_filters`, `quality` |
| `discovery` | `reduction`, `clustering`, `trajectory`, `embedding`, `evaluation` |
| `analysis` | `differential`, `enrichment`, `wgcna`, `network`, `supervised`, `trends` |
| `annotation` | `isotopes`, `ms1`, `msms`, `summary`, `manual` |
| `results` | `table`, `export` |
| `terminal` | 通过页面级 `section` 扩展 |

通过 `plugin.algorithm(kind, name, run, parameters=None, scale=False)` 将算法加入现有选择框。算法名使用小写字母、数字和下划线，以字母开头。可选的 `parameters(st, data, key)` 绘制参数控件并返回参数字典。

| `kind` | `run` 的输入和输出 |
| --- | --- |
| `reduction` | `run(X, n_components=..., random_state=..., **params)` 返回细胞 × 分量矩阵 |
| `clustering` | `run(X, random_state=..., **params)` 返回每个细胞的标签 |
| `supervised` | `run(random_state=..., **params)` 返回兼容 scikit-learn 的分类器。指定 `scale=True` 时训练流水线先标准化输入 |

例如，在 `register` 中加入 `plugin.algorithm("clustering", "my_cluster", fit)`，即可让 `fit` 出现在聚类算法选择框。聚类稳健性评估会在不同细胞子集上按相同参数多次调用该函数。

从项目根目录的 `plugins` 文件夹选择 [SCMM-Palantir.zip](../plugins/SCMM-Palantir.zip) 导入，再打开“降维、聚类与轨迹 → Palantir”。首次使用可在该页安装依赖。选择输入表示、根细胞以及可选的终末细胞即可运行。伪时间和熵写入 `obs`，扩散分量和命运概率写入 `obsm`。

## 仪器方法导出

在 `register(plugin)` 中调用 `plugin.method_exporter("instrument_model", exporter)`，即可在“物质注释 → 导出 PRM 方法”选择该机型。机型名使用小写字母、数字和下划线，以字母开头。内置机型键为 `q_exactive`。

`exporter` 提供用户可见的 `label` 和以下方法。采集项以 `scMM.file.prm.MethodItem` 表示，其 `mz`、`enabled` 和 `settings` 分别保存前体 m/z、启用状态和该行的采集参数。

| 方法 | 用途 |
| --- | --- |
| `defaults(polarity)` | 返回新采集项的参数字典。`polarity` 来自注释的采集模式。 |
| `method_settings(st, key)` | 绘制方法级控件并返回设置字典。 |
| `item_settings(st, item, key)` | 绘制选中采集项的控件并返回更新后的参数字典。 |
| `preview(item)` | 为表格返回 `scan`、`polarity`、`duration`（秒）、`energy` 和 `editable_mz`。 |
| `table_edit(item, changes, *, step_index=None)` | 可选。应用表格中的极性、能量和时长编辑并返回更新后的采集项。可用 `table_limits` 提供数值上下限。 |
| `build(items, **settings)` | 按传入顺序校验和写入已启用的采集项，返回原生 `.meth` 字节。 |

内置 Q Exactive 插件复用现有 Thermo RAW 组件写入并回读 `.meth`。用户在导出窗口指定采集电脑上的 `.mstune` 路径。AIF 使用宽隔离窗口的 PRM 扫描。

“添加注释靶离子”中的 MS/MS、同位素和接受注释条件用于设置默认勾选范围。手动更改“采集”列后，该行优先采用手动选择。“按条件重新勾选”恢复默认选择。“隐藏未勾选的离子”只改变表格显示，预览和导出始终采用当前的勾选结果。

按 Ctrl+Z 撤销标注，按 Ctrl+Y 或 Ctrl+Shift+Z 重做。PRM 窗口使用独立的编辑历史，批量粘贴和填充各计为一次操作。点击“关闭窗口”退出弹窗。

在“多能量设置”中，每行填写一个 CE 或 NCE 值和该段时长，生成独立的 PRM 采集段。“插入 MS1”可按 PRM 采集段或前体组设置间隔、首尾插入、采集时长和扫描参数。插入的 MS1 共用这组参数。对应位置已有启用的手动 MS1 时，排程保留该采集项。

双击表格单元格或按 F2 可修改前体 m/z、极性、时长和碰撞能量。能量可填写 `CE 20`、`NCE 30` 或沿用当前单位直接填数字。多能量前体展开后可逐段修改时长和能量，同一前体下的各段共用 m/z 和极性。拖动选区右下角或按 Ctrl+D 可向下填充。拖选区域后按 Ctrl+C 复制，按 Ctrl+V 可粘贴来自 Excel 的多行数据。按前体 m/z、极性、时长（秒）、碰撞能量的顺序排列四列，选中首行的前体 m/z 即可一起粘贴。

表格预览和方法文件采用同一份展开后的排程。隔离中心与全宽、隔离上下限在界面中双向联动。生成后可在对应版本的 Thermo Method Editor 核对采集时间、隔离窗口和扫描参数。

## 批次校正扩展

通过 `plugin.algorithm("batch", "my_method", correct, parameters=controls)` 注册新方法。网页将其列入“预处理与质量控制 → 批次效应校正”。`controls(st, data, key)` 返回方法参数字典。`correct(X, *, obs, batch_key, covariates, **params)` 接收当前层中有效细胞 × 有效特征的浮点矩阵，以及行序对应的细胞元数据，返回尺寸相同的有限数值矩阵。SCMeTA2 负责将校正结果写入新层，并记录输入层、批次字段和参数。
