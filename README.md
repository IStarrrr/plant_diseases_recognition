# Plant Diseases Recognition

一个基于传统视觉、深度特征融合与深度学习方法进行植物病害识别的实验仓库，包含以下五个任务：

- Task 1: SIFT + BOW
- Task 2: SIFT + BOW + SPM
- Task 3: SIFT + Fisher Vector + SPM
- Ext Task: ResNet 局部卷积描述子 + BOW + SPM
- Task 4: 自建 CNN + VGG16 / GoogLeNet / ResNet50 迁移学习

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
├─ task_4/
│  ├─ main.py
│  ├─ config.py
│  ├─ data_utils.py
│  ├─ models.py
│  ├─ train.py
│  ├─ evaluate.py
│  └─ requirements.txt
└─ ext_task/resnet_bow_spm_plant_disease.py
```

## 2. 环境准备

建议使用 Python 3.10+。Task 4 的 README 中要求 Python 3.8+，当前仓库整体建议统一使用 Python 3.10+。

### 2.1 创建并激活虚拟环境（Windows）

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2.2 安装依赖

基础任务依赖：

```bash
pip install --upgrade pip
pip install numpy opencv-contrib-python scikit-learn openpyxl pillow torch torchvision
```

Task 4 可单独安装其依赖：

```bash
pip install -r task_4/requirements.txt
```

说明：
- `opencv-contrib-python` 提供 `cv2` 与 SIFT 相关接口。
- 若不需要导出 Excel，可不安装 `openpyxl`，脚本会给出提示。
- Task 4 使用 PyTorch / torchvision / matplotlib / tqdm / scikit-learn / Pillow。

## 3. 数据集说明

支持两种数据集：

- `pdd271` / `PDD271`：默认路径 `data_set/PDD271/Sample`，共 271 类，主要为实验室背景图像。
- `plantdoc` / `PlantDoc`：默认路径 `data_set/PlantDoc-Dataset-master`，Task 4 默认使用 `data_set/PlantDoc-Dataset-master/train`，共 27 类，主要为田间场景图像。

传统视觉任务的统一参数：
- `--dataset` 取值为 `pdd271` 或 `plantdoc`
- `--train-ratio` 仅对 `pdd271` 生效，用于按类划分训练/测试

Task 4 的数据路径在 `task_4/config.py` 中配置：
- `PDD271_ROOT = data_set/PDD271/Sample`
- `PLANTDOC_ROOT = data_set/PlantDoc-Dataset-master/train`

Task 4 使用 `torchvision.datasets.ImageFolder` 加载数据，要求每个类别是一个子文件夹，子文件夹内存放对应图片。数据会按分层抽样划分为训练集、验证集、测试集，比例为 60/20/20，并通过随机种子保证可复现。

## 4. 运行方式

在仓库根目录执行以下命令。

### 4.1 Task 1: SIFT + BOW

```bash
python task_1/sift_bow_plant_disease.py --dataset plantdoc
```

常用参数：
- `--num-clusters` 视觉词典大小，默认 300
- `--classifier` 分类器：`svm` 或 `rf`
- `--save-model` 模型保存路径，默认 `task_1/sift_bow_model.pkl`
- `--save-report` 实验报告路径，默认 `task_1/experiment_report.xlsx`

### 4.2 Task 2: SIFT + BOW + SPM

```bash
python task_2/sift_bow_spm_plant_disease.py --dataset plantdoc
```

常用参数：
- `--num-clusters` 视觉词典大小，默认 100
- `--spm-levels` 空间金字塔层级，默认 `0,1`
- `--classifier` 分类器：`svm` 或 `rf`

### 4.3 Task 3: SIFT + Fisher Vector + SPM

```bash
python task_3/sift_fisher_spm_plant_disease.py --dataset plantdoc
```

常用参数：
- `--fisher-components` GMM 分量数，默认 32
- `--spm-levels` 空间金字塔层级，默认 `0,1`
- `--classifier` 分类器：`svm`、`linear_svm` 或 `rf`

### 4.4 Ext Task: ResNet + BOW + SPM

```bash
python ext_task/resnet_bow_spm_plant_disease.py --dataset plantdoc
```

常用参数：
- `--resnet-model`：`resnet18` 或 `resnet34`
- `--resnet-layer`：`layer2`、`layer3`、`layer4`
- `--window-size` / `--window-stride`：特征图滑窗参数
- `--num-clusters`：视觉词典大小，默认 300
- `--spm-levels`：默认 `0,1,2`
- `--classifier`：`svm`、`linear_svm` 或 `rf`

### 4.5 Task 4: 自建 CNN + 迁移学习分类

Task 4 会比较四个模型：

- `PlantCNN`：自建 CNN
- `VGG16`：基于 ImageNet 预训练权重，替换分类头
- `GoogLeNet`：基于 ImageNet 预训练权重，微调部分高层模块和分类头
- `ResNet50`：基于 ImageNet 预训练权重，微调 `layer4` 和分类头

训练单个模型：

```bash
python task_4/main.py --dataset PDD271 --model PlantCNN
```

在 PlantDoc 上运行全部模型：

```bash
python task_4/main.py --dataset PlantDoc --model all
```

Task 4 参数：
- `--dataset`：`PDD271` 或 `PlantDoc`
- `--model`：`PlantCNN`、`VGG16`、`GoogLeNet`、`ResNet50` 或 `all`

Task 4 默认会使用 GPU；若没有可用 GPU，则自动使用 CPU。训练图像采用 ImageNet 归一化，并包含随机裁剪、水平翻转、旋转和颜色扰动等增强。

## 5. 输出结果

传统视觉任务通常会输出：

- 模型文件（`.pkl`）
- 实验报告（`.xlsx`，包含配置、分类指标、逐样本预测等信息）

默认输出路径：
- Task 1: `task_1/sift_bow_model.pkl` 与 `task_1/experiment_report.xlsx`
- Task 2: `task_2/sift_bow_spm_model.pkl` 与 `task_2/experiment_report.xlsx`
- Task 3: `task_3/sift_fisher_spm_model.pkl` 与 `task_3/experiment_report.xlsx`
- Ext Task: `ext_task/resnet_bow_spm_model.pkl` 与 `ext_task/experiment_report.xlsx`

Task 4 输出路径：
- 最佳模型权重：`task_4/results/models/<dataset>/<model>_best.pth`
- 分类指标和混淆矩阵：`task_4/results/metrics/<dataset>/<model>/`
- 模型汇总结果：`task_4/results/metrics/<dataset>/results_summary.txt`
- 模型对比表和对比图：`task_4/results/metrics/<dataset>/model_comparison.txt`、`model_comparison.png`
- 训练曲线：`task_4/results/history/<dataset>/<model>_history.png`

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

### 6.3 Task 4 预训练模型权重下载失败

`VGG16`、`GoogLeNet` 和 `ResNet50` 会尝试加载 torchvision 的 ImageNet 默认预训练权重。如果本地没有缓存，首次运行可能需要联网下载。网络受限时，可以提前缓存权重，或修改 `task_4/models.py` 中对应模型的权重加载逻辑。

## 7. 许可证与致谢

- PlantDoc 数据集版权与使用规范见 `data_set/PlantDoc-Dataset-master/LICENSE.txt`。
- 本仓库代码用于课程/实验研究场景。
