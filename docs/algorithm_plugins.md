# SCMeTA2 提取算法与流程节点插件

## 试用示例

在侧栏导入可信的 [spectral_tools.zip](../examples/workflow_plugins/spectral_tools.zip)。该包只用到 SCMeTA2 已安装的 NumPy 和 SciPy。[插件源码](../examples/workflow_plugins/spectral_tools/) 和 [执行测试](../tests/test_plugin_algorithms.py) 可供开发时参考。

1. 选择“先找细胞，再提特征”。在“提取参考信号”中选单个 m/z，指定参考离子。参考信号与特征 EIC 可以分别选用“高斯加权平均”。默认标准差为 3 ppm，计算范围由各自节点的 ppm 容差决定。每帧窗口内的权重归一化后求平均，窗口内没有采样点时返回 0。
2. 在叠加谱与“提取候选 m/z”之间接入“平滑叠加谱”。按采样点数设置高斯平滑标准差，默认 1 个点。调高后相邻峰的分离度可能下降。
3. 在“提取候选 m/z”选择“连续小波提峰”。小波扫描从 1 个采样点到指定的最大宽度，在脊线附近搜索局部峰顶。提高小波信噪比下限或相对突出度可减少弱峰。相对突出度 0.0001 表示最高峰强度的 0.01%。
4. 在“特征降噪”选择噪声算法“背景中位绝对偏差 (MAD)”。按文件、按特征统计所有背景帧扣除基线后的残差，以正态尺度校准的 MAD 估计噪声，整条 EIC 共用该值。可指定最低噪声强度。
5. 先用一段数据试算，检查参考信号、窗口、候选 m/z 和特征 SNR，然后运行完整流程。保存的流程记录算法、参数和插件版本。换机时一起分发流程文件和对应版本的插件 ZIP。

截取时间或帧范围试算时，程序在两端读取额外帧来估计基线和噪声。正式处理仅使用指定范围，边界处的事件判断可能变化。如果流程先找细胞、再叠加细胞帧，这一差异也会传递到候选 m/z。逐值验证时，请使用相同的输入范围和处理模式。

## 注册和调用

ZIP 顶层是一个 Python 包目录，在 `__init__.py` 里定义 `PLUGIN_ID`、`PLUGIN_VERSION` 和 `register(plugin)`。使用相对导入组织子模块。插件在本机运行，拥有当前进程的文件访问权限。完整导入流程见[插件说明](plugins.md)。

```python
PLUGIN_ID = "signal_demo"
PLUGIN_VERSION = "1.0"

def detect(intensity, snr, *, threshold, minimum):
    return (snr >= threshold) & (intensity >= minimum)

def register(plugin):
    plugin.algorithm(
        "detection", "above_minimum", detect,
        label={"zh_CN": "信噪比和最低净强度", "en": "SNR and net intensity"},
        parameters={"minimum": {"label": "最低净强度", "type": "float",
                                "default": 1.0, "min": 0.0}},
    )
```

算法名由插件 ID 和包内名称组成，例如 `signal_demo.above_minimum`。通过源码运行时，在相应的流程节点上指定算法。

```python
from pathlib import Path
from scMM.plugins import PluginRegistry
from scMM.processing_graph import workflow_template
from scMM.workflows import run_processing

def process(config, plugin_path):
    registry = PluginRegistry()
    registry.load(Path(plugin_path).read_bytes())
    with registry.activate():
        graph = workflow_template("cells", modern=True)
        node = next(n for n in graph["nodes"] if n["id"] == "denoise")
        node["parameters"]["algorithms"] = {
            "noise": {"id": "spectral_tools.mad", "parameters": {"floor": 2.0}}
        }
        return run_processing(config, workflow=graph)
```

这里 `config` 为 `ProcessingConfig`，`plugin_path` 指向上面的示例 ZIP。在 Windows 脚本的 `if __name__ == "__main__":` 中调用 `process`，使文件并行处理按预期启动。

## 算法约定

下表中的参数由程序提供。插件定义的参数以同名关键字额外传入。形状用 T 表示有效帧数，M 表示目标 m/z 数，C 表示候选事件数，B 表示当前块中的特征数。输入数组按只读处理。回调可在不同文件进程及不同帧块或特征块线程上同时执行。

| 注册类型 | 回调输入 | 返回值与用途 |
| --- | --- | --- |
| `reference_signal` | `(mz, intensity, *, frame_id, rt_seconds)` | 每帧一个数值。传入有效帧筛选和锁质量校正后的采样点，作为该帧的参考信号。 |
| `eic` | `(frames, targets, *, ppm)` | 当前块帧数 × M 的强度矩阵。每个帧对象提供 `frame_id`、`rt_seconds`、`mz`、`intensity`。保留目标 m/z 原有顺序。 |
| `centroid` | `(mz, intensity, *, resolution)` | 单帧的峰 m/z 与强度两个等长一维数组。后续匹配继续使用节点设定的规则与 ppm 容差。 |
| `peak_picker` | `(mz, intensity, *, resolution)` | 叠加谱完成基线扣除与谱图信噪比过滤后调用。返回峰 m/z 与强度两个等长一维数组，质量排序后用于候选清单。 |
| `cell_detection` | `(reference_signal, reference_baseline, reference_ratio, *, cell_signal_threshold, reference_mode)` | 前三个数组的形状均为 T × 参考信号数。返回 T 个布尔值，True 表示脉冲候选帧。后续执行峰谷拆分、事件区域裁剪和参考信号复核。 |
| `baseline` | `(signal, *, window)` | 特征 EIC 块 T × B，返回同形基线。 |
| `noise` | `(residual, *, background, window)` | 输入 T × B 残差和长度 T 的背景帧布尔掩码，返回 T × B 噪声标准差。程序对无效或过小估计使用全局背景噪声回退。 |
| `denoise` | `(data, windows, *, options)` | 一次接收整个文件的 EIC DataFrame 和事件窗口字典，返回下述完整结果。 |
| `detection` | `(intensity, snr, *, threshold)` | 输入 C × M 净强度和 SNR，返回同形布尔检出矩阵。试算阈值扫描与正式定量共用此判断。之后按已确认细胞计算最大零值比例和 S 筛选。 |

单个参考离子和特征 EIC 的提取均可使用 `eic` 或 `centroid`，每个节点选其中一个。两种回调都从当前帧的谱图采样点开始，沿用锁质量校正及质心谱还原。开启重叠峰拟合时，重叠目标列仍由拟合结果更新。使用 `centroid` 回调时选择“质心匹配”。

`denoise` 覆盖完整降噪过程，`baseline` 和 `noise` 用于单独更换其中的步骤。两条路径都可继续使用 `detection`。实现完整降噪时，可调用 `scMM.util.peak.denoise_cell_features(data, windows, **options)` 并按需调整结果。字典须包含 `intensity` 与 `snr`（C × M）和 `feature_enrichment`（M 个 S 值）。`return_full_baseline` 为真时提供 `baseline`（T × M）。`return_feature_diagnostics` 为真时提供 `feature_noise`（T × M）和 `feature_apex_frames`（C × M，零基行号）。`return_apex_frames` 为真时也需要峰顶行号。

## 新增节点

使用 `plugin.workflow_node("smooth", smooth, inputs={"spectrum": "spectrum"}, output="spectrum", ...)` 注册输入端口、输出类型和参数。回调 `smooth(ctx, inputs, params)` 按端口名取值，返回新对象。用 `ctx.progress(0.5, "平滑叠加谱")` 报告进度，用 `ctx.node_id`、`ctx.files` 和 `ctx.trial` 获取节点、文件和试算状态。

| 端口 | 对象 |
| --- | --- |
| `frames` | `FrameSource`，文件与有效帧设置 |
| `spectrum` | `Spectrum`，含 mz、intensity、source 和 resolution |
| `mz` | `MassAxis`，目标质量轴 |
| `signal`、`eic` | `Traces`，参考信号或特征 EIC |
| `cells` | `Windows`，按文件组织的事件窗口 |
| `peaks` | 由 EIC、窗口和定量结果组成的元组 |

这些数据类位于 `scMM.file.graph_processing`。逐文件谱图或质量轴进入输出类型为 `spectrum` 或 `mz` 的插件节点时，调度器按文件逐一调用并保留文件对应关系。示例用 `dataclasses.replace` 生成平滑后的谱图，同一份输入也可供并列分支使用。

插件节点可接入多个具名输入，返回一个指定类型的结果。端口 `signal` 连接「识别细胞脉冲」，特征 EIC 连接「特征降噪」。终点保留「定量并输出 H5AD」，特征定量路径保留有效帧、特征 EIC 和降噪三个内置节点。替换这三个步骤中的具体算法时，使用上表的算法接口。谱图、质量轴、信号和窗口沿用内置预览，也可用 `preview=callback` 返回与 `scMM.file.graph_processing._preview` 同结构的结果。

参数支持布尔、整数、浮点、文本和带 `options` 的选择项。可提供 `label`、`help`、`default`、`min`、`max` 和 `step`。标签和帮助可用 `{"zh_CN": "中文", "en": "English"}` 指定两种语言。

## 版本和运行环境

流程 JSON 和 H5AD 记录用到的节点、端口、参数与版本。打开缺少插件的流程时，编辑器保留节点和连线，补充导入对应 ZIP 后可以继续运行。后台任务仅从当前会话取得所用插件包，文件进程启动时加载一次。加载流程文件本身不会安装或执行插件。插件拥有当前用户的本机权限，请核实 ZIP 来源后再导入。
