# Plant Diseases Recognition

一个基于传统视觉与深度特征融合的方法进行植物病害识别的实验仓库，包含以下四个任务：

- Task 1: SIFT + BOW
- Task 2: SIFT + BOW + SPM
- Task 3: SIFT + Fisher Vector + SPM
- Ext Task: ResNet 局部卷积描述子 + BOW + SPM

## 1. 项目结构

```text
plant_diseases_recognition/
├─ data_set/
│  ├─ PDD271/Sample/
│  │  ├─ label_rename.txt
│  │  ├─ 100/
│  │  ├─ 101/
│  │  └─ ...
│  └─ PlantDoc-Dataset-master/
│     ├─ train/
│     └─ test/
├─ task_1/sift_bow_plant_disease.py
├─ task_2/sift_bow_spm_plant_disease.py
├─ task_3/sift_fisher_spm_plant_disease.py
└─ ext_task/resnet_bow_spm_plant_disease.py
```

## 2. 环境准备

建议使用 Python 3.10+（已在 `.venv` 中运行通过）。

### 2.1 创建并激活虚拟环境（Windows）

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2.2 安装依赖

```bash
pip install --upgrade pip
pip install numpy opencv-contrib-python scikit-learn openpyxl pillow torch torchvision
```

说明：
- `opencv-contrib-python` 提供 `cv2` 与 SIFT 相关接口。
- 若不需要导出 Excel，可不安装 `openpyxl`（脚本会给出提示）。

## 3. 数据集说明

支持两种数据集：

- `pdd271`：默认路径 `data_set/PDD271/Sample`
- `plantdoc`：默认路径 `data_set/PlantDoc-Dataset-master`

脚本统一参数：
- `--dataset` 取值为 `pdd271` 或 `plantdoc`
- `--train-ratio` 仅对 `pdd271` 生效（按类划分训练/测试）

## 4. 运行方式

在仓库根目录执行以下命令。

### 4.1 Task 1: SIFT + BOW

```bash
python task_1/sift_bow_plant_disease.py --dataset plantdoc
```

常用参数：
- `--num-clusters` 视觉词典大小（默认 300）
- `--classifier` 分类器：`svm` 或 `rf`
- `--save-model` 模型保存路径（默认 `task_1/sift_bow_model.pkl`）
- `--save-report` 实验报告路径（默认 `task_1/experiment_report.xlsx`）

### 4.2 Task 2: SIFT + BOW + SPM

```bash
python task_2/sift_bow_spm_plant_disease.py --dataset plantdoc
```

常用参数：
- `--num-clusters` 视觉词典大小（默认 100）
- `--spm-levels` 空间金字塔层级（默认 `0,1`）
- `--classifier` 分类器：`svm` 或 `rf`

### 4.3 Task 3: SIFT + Fisher Vector + SPM

```bash
python task_3/sift_fisher_spm_plant_disease.py --dataset plantdoc
```

常用参数：
- `--fisher-components` GMM 分量数（默认 32）
- `--spm-levels` 空间金字塔层级（默认 `0,1`）
- `--classifier` 分类器：`svm`、`linear_svm` 或 `rf`

### 4.4 Ext Task: ResNet + BOW + SPM

```bash
python ext_task/resnet_bow_spm_plant_disease.py --dataset plantdoc
```

常用参数：
- `--resnet-model`：`resnet18` 或 `resnet34`
- `--resnet-layer`：`layer2`、`layer3`、`layer4`
- `--window-size` / `--window-stride`：特征图滑窗参数
- `--num-clusters`：视觉词典大小（默认 300）
- `--spm-levels`：默认 `0,1,2`
- `--classifier`：`svm`、`linear_svm` 或 `rf`

## 5. 输出结果

各任务都会输出：

- 模型文件（`.pkl`）
- 实验报告（`.xlsx`，包含配置、分类指标、逐样本预测）

默认输出路径：
- Task 1: `task_1/sift_bow_model.pkl` 与 `task_1/experiment_report.xlsx`
- Task 2: `task_2/sift_bow_spm_model.pkl` 与 `task_2/experiment_report.xlsx`
- Task 3: `task_3/sift_fisher_spm_model.pkl` 与 `task_3/experiment_report.xlsx`
- Ext Task: `ext_task/resnet_bow_spm_model.pkl` 与 `ext_task/experiment_report.xlsx`

## 6. 常见问题

### 6.1 `ModuleNotFoundError: No module named 'cv2'`

原因：未安装 OpenCV 或安装在错误的 Python 环境。

解决：

```bash
pip install opencv-contrib-python
```

若使用虚拟环境，请确认命令在对应环境中执行。

### 6.2 参数写错：`--dataste`

正确参数名为：

```bash
--dataset
```

例如：

```bash
python ext_task/resnet_bow_spm_plant_disease.py --dataset plantdoc
```

## 7. 许可证与致谢

- PlantDoc 数据集版权与使用规范见 `data_set/PlantDoc-Dataset-master/LICENSE.txt`。
- 本仓库代码用于课程/实验研究场景。
