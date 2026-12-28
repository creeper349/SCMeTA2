# SCMeTA2 Windows 配置与使用指南 / Windows Setup and Usage Guide

本文档适用于 64 位 Windows 10/11。SCMeTA2 使用项目目录中的 `.scmm-env`（Conda 或 Python venv），网页界面默认运行在 `http://127.0.0.1:8501`。

This guide applies to 64-bit Windows 10/11. SCMeTA2 uses `.scmm-env` (Conda or Python venv) inside the project directory. The Web GUI runs at `http://127.0.0.1:8501` by default.

---

## 中文说明

### 1. 安装 Miniconda

1. 从 [Miniconda 官方页面](https://docs.conda.io/projects/miniconda/en/latest/) 下载 64 位 Windows 安装程序。
2. 完成安装后打开 **Miniconda Prompt**。
3. 如果 Conda 提示尚未接受 Anaconda 软件源协议，依次运行：

```powershell
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2
```

4. 关闭 Miniconda Prompt，并重新打开终端，使 Conda 命令生效。

可以直接运行 `setup_scmm.cmd`，缺少 Conda 时，脚本会自动下载官方 Miniconda，校验签名，经用户确认许可条款后安装到 `%LOCALAPPDATA%\SCMM\Miniconda3`。使用已有 64 位 Python 3.11 时，通过 `--python` 指定其路径。

### 2. 自动配置 SCMeTA2

将 SCMeTA2 完整目录放在本地磁盘中。在资源管理器中双击：

```text
setup_scmm.cmd
```

也可以在 PowerShell 中运行：

```powershell
cd D:\SCMeTA2
.\setup_scmm.cmd
```

配置脚本将执行以下操作：

1. 复用已有环境，或查找 Conda，缺少时自动下载 Miniconda 并提示确认许可条款。也可使用 `--python` 指定 Python 3.11。
2. 创建或复用项目目录中的 `.scmm-env`。
3. 根据 `pyproject.toml` 检查 SCMeTA2 和运行所需的 Python 包。
4. 将所有缺失包合并安装，已安装项目直接跳过。
5. 询问是否安装 Thermo RAW 直接读取组件。

脚本可以重复运行。更新 SCMeTA2 源码或补充依赖时，再次运行脚本即可。

所有安装逻辑集中在 `setup_scmm.cmd`。只检查环境可运行 `setup_scmm.cmd --check`；指定 Python 可运行 `setup_scmm.cmd --python "C:\Python311\python.exe"`。安装与启动出错时均保留具体错误和退出码，按键后关闭终端。

### 3. Thermo RAW 直接读取组件

配置过程中将看到以下询问：

```text
Install this component and accept the license above? [y/N]
```

- 输入 `y`：安装 `pythonnet` 和 Thermo 官方 RawFileReader 程序集，支持逐帧直接读取 Thermo `.RAW` 文件。
- 输入 `n` 或直接按 Enter：跳过该组件，mzML 和 mzXML 功能仍可使用。

Thermo 组件安装到 `.scmm-env\Library\bin\ThermoRawFileReader`。组件完整存在时，后续配置会自动跳过。SCMeTA2 的 Thermo RAW 读取过程直接调用官方接口，无需 MSConvert 和中间 mzML 文件。

### 4. 启动网页界面

配置完成后双击：

```text
start_scmm.cmd
```

或在 PowerShell 中运行：

```powershell
cd D:\SCMeTA2
.\start_scmm.cmd
```

浏览器将打开：

```text
http://127.0.0.1:8501
```

关闭启动终端或在终端按 `Ctrl+C` 可以停止 SCMeTA2。

### 5. 网页端基本使用流程

以下操作对应 `main` 分支。更新源码后请先运行 `setup_scmm.cmd`，再运行 `start_scmm.cmd`。

1. 在默认打开的「数据导入与峰提取」选择一个或多个文件，也可以选择整个目录。支持 mzML、mzXML 和安装可选读取组件后的 Thermo RAW。
2. 选择流程模板。默认「先找细胞，再提特征」。按需选择跨文件叠谱、逐文件寻峰后合并候选 m/z，或逐文件独立定量后合并结果。
3. 点击节点设置参考 m/z、EIC 算法、细胞判定与特征筛选条件。检查 m/z 范围、分辨率和裁剪区间。默认排除 MS2 帧。详见[正式提取指南](docs/processing_controls.md)。
4. 可选用左侧「参数优化」先做小范围试算。点击「从文件处理复制」，检查参与试算的文件，选择[对照离子](docs/optimization_ions.md)，运行完整试算。在「参数比较」中选定方案，点击「应用此方案到文件处理」。详细步骤见[参数优化指南](docs/parameter_optimization.md)。
5. 回到「数据导入与峰提取」，确认文件和 H5AD 输出位置，点击「开始峰提取」。点击「保存流程」可将节点、连线与参数保存为一个文件。
6. 在「结果查看」检查 TIC、EIC、单帧质谱、细胞标记、叠加谱和锁质量校正结果。可在「结果与导出」查看 `X`、`obs` 和 `var`。细胞代表帧序号保存在 `obs["frame_id"]`。
7. 按实验需求继续筛选、归一化、插补、质控、降维、聚类、轨迹分析、监督学习或差异分析，保存 H5AD、CSV 和图片。

### 6. 命令行使用（可选）

处理单个文件：

```powershell
.\.scmm-env\Scripts\scmm.exe process `
  "D:\data\sample.mzML" `
  "D:\results\sample.h5ad" `
  --reference-mz 734.5929 760.6085 `
  --ppm 10
```

处理 Thermo RAW 文件：

```powershell
.\.scmm-env\Scripts\scmm.exe process `
  "D:\data\sample.RAW" `
  "D:\results\sample.h5ad" `
  --reference-mz 760.5847 `
  --ppm 10
```

处理目录并使用统一特征轴：

```powershell
.\.scmm-env\Scripts\scmm.exe process `
  "D:\data\experiment" `
  "D:\results\experiment.h5ad" `
  --reference-mz 734.5929 760.6085 `
  --feature-strategy shared
```

提峰结果保存在 H5AD 中。可在网页的「预处理与质量控制 → 交互式 QC」查看并导出质控图。命令行可用于检查结果和导出表格。

```powershell
.\.scmm-env\Scripts\scmm.exe inspect "D:\results\experiment.h5ad"
.\.scmm-env\Scripts\scmm.exe export "D:\results\experiment.h5ad" "D:\results\csv"
```

查看完整参数：

```powershell
.\.scmm-env\Scripts\scmm.exe process --help
```

### 7. 更新和故障处理

- **更新代码后**：再次运行 `setup_scmm.cmd`。脚本会复用环境并补充缺失包。
- **需要稍后安装 RAW 组件**：再次运行 `setup_scmm.cmd`，在询问处输入 `y`。
- **8501 端口被占用**：在项目目录运行：

```powershell
.\.scmm-env\python.exe -m streamlit run .\scMM\webapp.py --server.port 8502
```

- **Conda 协议错误**：在 Miniconda Prompt 中执行第 1 节的三条 `conda tos accept` 命令。
- **单位电脑启用了应用控制策略**：请管理员将 Miniconda、项目目录和 `.scmm-env` 中的 Python 与二进制扩展加入允许列表。
- **环境需要重新创建**：先将 `.scmm-env` 改名作为备份，再运行 `setup_scmm.cmd` 创建新环境。确认新环境可用后再处理备份目录。

---

## English Instructions

### 1. Install Miniconda

1. Download the 64-bit Windows installer from the [official Miniconda page](https://docs.conda.io/projects/miniconda/en/latest/).
2. Complete the installation and open **Miniconda Prompt**.
3. If Conda reports that the Anaconda channel Terms of Service have not been accepted, run:

```powershell
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2
```

4. Close and reopen the terminal so that the Conda command is available.

Run `setup_scmm.cmd` directly. When Conda is missing, setup downloads official Miniconda, verifies its signature, and asks you to accept its license before installing it in `%LOCALAPPDATA%\SCMM\Miniconda3`. To use an existing 64-bit Python 3.11, specify its path with `--python`.

### 2. Configure SCMeTA2 Automatically

Keep the complete SCMeTA2 directory on a local drive. Double-click:

```text
setup_scmm.cmd
```

Alternatively, run it from PowerShell:

```powershell
cd D:\SCMeTA2
.\setup_scmm.cmd
```

The setup script performs the following operations:

1. Reuses the existing environment or finds Conda. When Conda is missing, downloads Miniconda and requests license acceptance. Alternatively, uses Python 3.11 specified with `--python`.
2. Creates or reuses `.scmm-env` in the project directory.
3. Reads `pyproject.toml` and checks SCMeTA2 and its runtime Python distributions.
4. Installs the missing packages in one operation and skips installed packages.
5. Asks whether to install the Thermo RAW direct-reader component.

The script is safe to run again after updating SCMeTA2 or when additional dependencies are required.

All installation logic is contained in `setup_scmm.cmd`. Use `setup_scmm.cmd --check` for a read-only check, or `setup_scmm.cmd --python "C:\Python311\python.exe"` to select Python. Setup and startup failures display the error and exit code, and keep the terminal open until a key is pressed.

### 3. Thermo RAW Direct Reader

During setup, the following prompt appears:

```text
Install this component and accept the license above? [y/N]
```

- Enter `y` to install `pythonnet` and the official Thermo RawFileReader assemblies for direct frame-by-frame access to Thermo `.RAW` files.
- Enter `n`, or press Enter, to skip this optional component. mzML and mzXML processing remains available.

The Thermo assemblies are stored in `.scmm-env\Library\bin\ThermoRawFileReader`. A complete existing installation is detected and skipped on later setup runs. Thermo RAW files are read through the official API without MSConvert or an intermediate mzML file.

### 4. Start the Web GUI

After setup, double-click:

```text
start_scmm.cmd
```

Or run:

```powershell
cd D:\SCMeTA2
.\start_scmm.cmd
```

The browser opens:

```text
http://127.0.0.1:8501
```

Close the launcher terminal or press `Ctrl+C` in that terminal to stop SCMeTA2.

### 5. Basic Web Workflow

These steps describe the `main` branch. After updating the source, run `setup_scmm.cmd` and then `start_scmm.cmd`.

1. In **Data import and peak extraction**, select one or more files or a folder. Supported inputs are mzML, mzXML and Thermo RAW with the optional reader.
2. Select a workflow. The default detects cells before picking features. Other templates sum spectra across files, merge candidate lists before quantification, or quantify each file independently and merge the results.
3. Select nodes to set reference m/z, EIC extraction, cell detection and feature filters. Check the m/z range, resolution and crop intervals. MS2 scans are excluded by default.
4. Optionally open **Parameter Optimization**, choose **Copy from data import**, check the trial files and select **Control ions**. Run a full trial, compare settings and choose **Apply to data import**. See [Parameter optimization](README.md#parameter-optimization).
5. Return to the import page, confirm the production files and H5AD destination, and start peak extraction. **Save workflow** stores nodes, connections and parameters in one file.
6. Open **View Results** to check TIC, EIC, individual and summed spectra, detected cell windows and lock mass QC. Inspect `X`, `obs` and `var` in the results table. `obs["frame_id"]` records the representative frame for each cell.
7. Continue with filtering, normalization, imputation, QC, dimension reduction, clustering, trajectory analysis, supervised learning or differential analysis. Save H5AD, CSV and figures as needed.

### 6. Command-Line Usage (Optional)

Process one file:

```powershell
.\.scmm-env\Scripts\scmm.exe process `
  "D:\data\sample.mzML" `
  "D:\results\sample.h5ad" `
  --reference-mz 734.5929 760.6085 `
  --ppm 10
```

Process a Thermo RAW file:

```powershell
.\.scmm-env\Scripts\scmm.exe process `
  "D:\data\sample.RAW" `
  "D:\results\sample.h5ad" `
  --reference-mz 760.5847 `
  --ppm 10
```

Process a directory with a shared feature axis:

```powershell
.\.scmm-env\Scripts\scmm.exe process `
  "D:\data\experiment" `
  "D:\results\experiment.h5ad" `
  --reference-mz 734.5929 760.6085 `
  --feature-strategy shared
```

Extraction saves the results in H5AD. Open **Interactive QC** in the preprocessing page to review and export quality plots. Use the commands below to inspect the results and export tables.

```powershell
.\.scmm-env\Scripts\scmm.exe inspect "D:\results\experiment.h5ad"
.\.scmm-env\Scripts\scmm.exe export "D:\results\experiment.h5ad" "D:\results\csv"
```

Display all processing options:

```powershell
.\.scmm-env\Scripts\scmm.exe process --help
```

### 7. Updates and Troubleshooting

- **After updating the source**: run `setup_scmm.cmd` again. It reuses the environment and installs only missing packages.
- **To add RAW support later**: run `setup_scmm.cmd` again and enter `y` at the Thermo prompt.
- **If port 8501 is occupied**, run:

```powershell
.\.scmm-env\python.exe -m streamlit run .\scMM\webapp.py --server.port 8502
```

- **For a Conda Terms-of-Service error**: run the three `conda tos accept` commands from Section 1 in Miniconda Prompt.
- **On managed computers with application-control policies**: ask the administrator to allow Miniconda, the project directory, and Python/binary extensions inside `.scmm-env`.
- **To recreate the environment**: rename `.scmm-env` as a backup, then run `setup_scmm.cmd`. Remove the backup after confirming that the new environment works.
