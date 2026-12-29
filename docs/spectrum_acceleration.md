# 谱图叠加与 EIC 加速

## 图形界面的计算方式

图形界面的提峰、EIC 预览和注释叠谱固定使用新版 C/Cython 内核。Windows 版同时检查原生降噪组件。组件缺失或版本过旧时，源码版请关闭程序并运行 `setup_scmm.cmd`，便携版请重新解压完整压缩包。各 EIC 节点可独立设置是否复用文件质心表。

在流程图选中 **参考离子 EIC、特征 EIC、跨文件叠加质谱、逐文件叠加质谱、特征降噪** 中的任一节点，在 **按文件并行** 中设置该步骤。点击 **保存流程** 即可将这些选择与流程图一并保存。

| 选项 | 节点字段 `file_workers` | 运行方式 |
|---|---:|---|
| 关闭 | 1 | 默认值。旧方法缺少此字段时也按文件依次处理 |
| 自动 | 0 | 根据文件数量、逻辑处理器数和可用内存估算进程数 |
| 指定进程数 | ≥ 2 | 手动指定上限，实际进程数还受输入文件数和逻辑处理器数限制 |

单个文件由一个进程处理。多个文件可先试用 2 个进程，观察峰值内存后再增加。Windows 上每个节点最多使用 60 个工作进程。同一批文件相邻节点使用相同进程数时，每个工作进程尽量沿用最近一次解码的谱图。输入更多文件时依次轮换。

自动模式首次处理一组文件时，取可用内存的 80% 作为预算。每进程按最大文件大小的 5 倍加 0.5 GiB 估算，最低按 1 GiB 计算。压缩率、帧数和候选特征数量会影响实际内存需求。

跨文件叠加按原文件顺序汇总局部谱，再统一提取候选 m/z。逐文件寻峰保留各文件自己的质量轴以及该节点的合并设置。

## 计算线程和降噪执行方式

在流程图选中跨文件或逐文件叠加质谱、提取候选 m/z、参考离子 EIC、特征 EIC 或特征降噪，调整 **线程并行**。每个节点都有独立的开关，单文件也能使用。新流程默认开启并自动分配。加载旧方法时，已保存的选择继续生效，缺少线程设置的节点采用默认值。

| 选项 | `compute_threads` | 运行方式 |
|---|---:|---|
| 开启，自动分配 | 0 | 默认值。根据物理核心数、并发文件数、内存与任务量分配，每进程最多 8 线程，候选谱滤波最多 6 线程 |
| 关闭 | 1 | 每个文件进程使用单个计算线程，继续使用原生内核，按文件并行的设置保持不变 |
| 指定线程数 | ≥ 2 | 每进程上限。可用逻辑处理器、并行任务和暂存空间会限制实际并发量 |

四文件处理可以先将 **按文件并行** 设为 4 个进程，各节点的线程数保持 **自动分配**。建议让特征 EIC 和特征降噪使用相同的文件进程数。若想按顺序处理文件，在各节点关闭 **按文件并行** 即可。单参考离子通常已在 RAW 索引中提取，提取器直接复用这份结果。

多文件流程的 **特征降噪 → 降噪执行方式** 有三种设置。

- **自动**（`auto`）在特征 EIC 或降噪启用计算线程后，优先使用就地降噪。
- **优先在 EIC 进程中降噪**（`inline`）将每个文件的 EIC 直接交给该进程的降噪内核。只有首文件预览需要额外保留帧强度，采用内存映射。在共享质量轴、细胞窗口已知、EIC 仅供紧邻的降噪节点使用、两节点进程数相同且内存充足时生效。多分支复用等情况沿用常规路径。
- **独立降噪进程**（`separate`）保留逐文件临时矩阵传递。Windows 多进程 RAW 工作流有足够内存时预热独立数值进程。单文件直接在当前进程中运行。

H5AD 的 `uns["processing"]` 中，`spectrum_backend` 记录计算后端，`file_workers` 记录各节点的文件进程数，`compute_threads` 记录调度后的计算线程上限。旧字段 `parallel_workers` 保留全局设置。节点的配置值保存在 `uns["processing_workflow"]` 的 `effective_node_parameters` 中。

网页开启计算线程后，会在任务完成时关闭数据文件，保留空闲工作进程 60 秒供下一批复用。点击停止计算或处理出错时会回收该任务的进程树。需要恢复单次进程模式时，关闭所有节点的 **线程并行**，降噪执行方式选 **自动**。

## Thermo RAW 读取与基线计算

Windows 版在流程图中自动启用 C# 批量读取。安装脚本在安装 Thermo RawFileReader 后构建 `Scmeta.Raw.dll`，已有环境首次运行时也会检查组件。构建或加载组件失败时，运行记录会显示原因并使用 Python 读取。需要对照时，在启动前设置 `$env:SCMM_RAW_READER = 'python'`。此设置独立于谱图计算的 C/Cython 开关。

开启“复用文件中的质心峰表”时，文件工作进程缓存质心表，参考离子和特征 EIC 可以共用。缺表的帧按原参数计算质心。叠谱时按需读取 Profile，首文件的预览 TIC 沿用原始强度累加。在先找细胞的流程中，如有可用线程，首文件会在叠加细胞帧时预读其余有效帧的 TIC。未缓存的帧仍可按需读取。可在 `uns["files"][文件名]["raw_backend"]` 查看 C# 读取标记 `C# batch`。

参考离子与特征降噪使用一维滑动中位数。每条 EIC 独立进行镜像填充，滤波后截取原始帧范围。缺失值、定制边界和自定义滤波器沿用对应处理路径。全部候选特征参与降噪，SNR 和零值比例筛选顺序保持不变。

## P0 / P1 加速与回退

Windows x64 的流程图默认尝试使用以下加速路径。提峰参数、文件顺序、参考离子判定和 H5AD 的数值字段沿用本地版本。

| 阶段 | 自动选择的实现 | 兼容路径 |
|---|---|---|
| 读取质心表 | 对支持的 Thermo FT Profile 帧调用 GetSimplifiedCentroids | 读取标准质心表，缺表的帧继续从 Profile 计算 |
| 参考离子 EIC | 开启复用、最近质心匹配、关闭锁质量和拆峰时，索引扫描的同时计算参考离子强度 | 目标或容差变化、质心表缺失、包含 Centroid 帧时按原流程提取 |
| Profile 解码 | 每个 RAW 进程使用独立读取器，最多 4 路。切换节点时读取器同步采用该步骤的线程限制，关闭时单路读取 | V12 组件加载或读取失败时尝试原 C# 组件 |
| 特征 EIC 与降噪 | 满足就地降噪条件时，提取 EIC 后在同一进程内按降噪节点的设置切换线程数 | 独立进程模式支持预热，内存紧张时可按节点顺序执行 |
| 基线与噪声估计 | C 内核滚动维护非零信号的有序表，支持 AVX2 的处理器可同时更新多列窗口统计量 | 缺失值、负数、自定义滤波和不支持的窗口退回原滤波器 |

运行记录中的 `lite` 表示轻量读取帧数，`inline` 表示已缓存参考离子匹配结果，`Profile ×N` 表示已使用的最大解码并发数。文件进程数仍由流程图中相应节点控制。

使用已有环境更新源码后，运行 `setup_scmm.cmd` 即可检查本地组件。原生降噪使用 Zig 编译，已安装编译器时也可以在项目目录下单独运行 `python scripts/build_denoise.py --ensure`。原 C# 组件 `Scmeta.Raw.dll` 与新增的 `Scmeta.V12.Raw.dll` 分开构建。

通过 Python 包开展对照测试时，可用 `SCMM_V12=0` 关闭 V12 批量读取等优化。在 `backend="auto"` 下，`SCMETA_DENOISE=off` 关闭原生降噪，`SCMETA_DENOISE=c` 使用 C 实现。图形界面的提峰任务独立指定原生内核。

## 查看资源与停止计算

展开页面顶部 **CPU 与内存占用** 查看本软件、其他程序和空闲资源。收起时暂停采样。**停止计算** 按钮始终在监控面板外侧。网页提峰任务在独立进程中运行，停止时同时结束本次提峰的所有工作进程，清理临时数据。新 H5AD 写入并读回成功后才替换目标文件。运行记录会保留已停止的步骤和进度。

其他通过后台任务运行的分析在下一次进度回调或运算返回时响应停止。长时间运行的第三方函数可能需要等待当前调用结束，停止前已经写入当前数据的修改会保留。

## 从源码运行

使用流程图时，节点上保存的 `compute_threads` 优先于 `ProcessingConfig.parallel_workers`。后者仅作为未指定线程数的节点的全局设置。导入方法后可以在流程图查看每个节点的线程状态。

直接调用 `CyESIData.load_from_file`、`load_from_directory` 或不带流程图调用 `run_processing` 时，默认自动分配线程。用 `serial_steps` 指定要单线程执行的阶段。以下命令使用 4 个计算线程，并将候选 m/z 提取和降噪改为单线程。

```powershell
scmm process sample.mzML result.h5ad --reference-mz 758.5694 --threads 4 --serial-steps candidates denoise
```

对应的 Python 调用为 `CyESIData.load_from_file("sample.mzML", [758.5694], parallel_workers=4, serial_steps=("candidates", "denoise"))`。可选阶段包括 `spectrum`（叠谱）、`candidates`（候选 m/z）、`eic`（EIC 提取）和 `denoise`（降噪）。命令行的 `--threads` 和无流程图调用的 `parallel_workers` 省略时自动分配，显式传入 1 为单线程，0 沿用原有的全部逻辑 CPU 模式。

`ProcessingConfig`、`CyESIData.load_from_file`、`load_from_filelist`、`sum_spec`、`align_frame`、`extract_peaks` 和 `filter_spectrum` 均接受 `backend`。命令行 `process` 使用 `--backend`。可选值如下。

| 值 | 行为 |
| --- | --- |
| `auto` | 默认。优先加载当前 Python 匹配的扩展，缺失时使用原算法 |
| `python` | 使用原算法，适合回退和对照 |
| `native` | 要求编译组件可用，缺失时给出错误 |

环境变量 `SCMM_SPECTRA_BACKEND` 可改写程序包中 `auto` 的选择。显式传入的 `python` 或 `native` 优先。使用原 Python 算法处理单个文件的示例见下方。参考离子请根据样本调整。

```python
from scMM.file.data import CyESIData

data = CyESIData.load_from_file("sample.mzML", reference_mz=[760.5851], backend="python")
```

## 构建编译组件

Windows 源码发行包优先使用匹配的 CPython 3.11 x64 扩展。运行 `setup_scmm.cmd` 时会检查源码时间和编译组件的接口。缺少组件、源码已更新或旧内核缺少批处理接口时会尝试重新编译，编译工具按需放入项目的 `.setup-cache/spectra`。运行 `setup_scmm.cmd --check` 可检查实际加载的后端。构建失败时，图形界面会提示修复，Python 包仍可通过 `backend="python"` 调用原算法。手动编译时，先关闭正在使用扩展的进程，在项目根目录运行以下命令。Windows 下可使用 MSVC 的 C++ 生成工具。

```powershell
$python = '.\.scmm-env\python.exe'
& $python -m pip install "Cython>=3,<4" setuptools
& $python scripts/build_spectra.py
& $python -c "from scMM.file._acceleration import native_kernels; print(native_kernels('native').__file__)"
```

也可以用 Zig 的 C 编译器代替 MSVC。将第二条构建命令换成 `& $python scripts/build_spectra.py --zig 'C:\tools\zig\zig.exe'`，按本机路径调整。Windows x64 实测使用 Cython 3.2.9 和 Zig 0.14.1。切换 Python 次版本或修改 `.pyx`、`.pxi`、`.h` 后重新编译。源码分发包包含构建脚本和源码，二进制扩展按平台单独生成。

## EIC 和候选峰筛选

线程数控制每个文件的计算并发上限。内置算法根据帧数和目标数选择执行方式，单独设置的文件并行和 RAW 解码并行继续生效。

| 任务 | 处理方式 |
|---|---|
| 从 Profile 重算质心 | 每批最多 64 帧。SciPy 定位峰顶，Cython 在同一次调用中完成候选峰选择、峰谷划分、质心计算与匹配。至少 64 个目标且超过 128 帧时，可让峰顶定位与原生匹配流水执行，最多两个匹配工作线程。其余情况在当前线程计算。 |
| 复用文件质心表 | 最近质心匹配和按峰分配取最大值都支持分批计算。仅对缺少质心表的帧重新计算。 |
| 窗口提取和直接插值 | 一次遍历检查采样点顺序及有效性。少于 8 个目标或总帧数上限不超过 64 时使用单线程。 |
| 叠加谱筛峰 | Cython 维护滑动窗口内的有序残差，计算中位绝对偏差（MAD）。两端按实际可用点数计算，基线分位数、噪声系数与 SNR 阈值沿用原方法。 |

当一帧内目标数少于峰顶数时，质心匹配先用采样窗口筛选可能命中的峰。计算峰谷边界时保留相邻峰信息。目标密集时直接计算该帧的质心。两条路径使用相同的峰宽、峰高或积分方式、ppm 容差和匹配规则。m/z 和质心计算采用双精度，默认 EIC 强度矩阵采用单精度。

## 数值与测试

- 叠谱在 C 循环中沿公共质量轴插值，直接累加到各文件的双精度缓冲区。乱序、重复和非有限采样点按原规则处理。
- 质心匹配复用原有的峰顶筛选和谷底边界。Cython 计算定向质心和强度，按目标密度选择顺序搜索或二分查找，再还原输入顺序。复用文件质心表仍由 EIC 节点决定。
- 窗口提取和直接插值共用有序目标搜索。重叠峰拆分复用相同网格的拟合模板，仍使用原拟合模型、阈值与未解析标记。
- 每个工作进程负责一个文件，保留完整时间序列。工作进程按文件写入各自的 EIC 临时数组，主进程按输入顺序合并结果并写出 H5AD。

安装 pytest 后，运行 `& $python -m pytest -q tests/test_spectrum_acceleration.py tests/test_native_centroid_fusion.py tests/test_eic_checks.py tests/test_spectrum_mad.py tests/test_accel_centroids.py tests/test_accel_overlap.py tests/test_file_workers.py tests/test_processing_job.py`。未编译时依赖原生组件的用例自动跳过。
