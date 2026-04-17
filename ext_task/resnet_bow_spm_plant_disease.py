import argparse
import os
import pickle
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import pairwise_distances_argmin
from sklearn.svm import LinearSVC, SVC
from torchvision.models import ResNet18_Weights, ResNet34_Weights, resnet18, resnet34

try:
    from openpyxl import Workbook
except ImportError:
    Workbook = None


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".JPG", ".JPEG", ".PNG")


@dataclass
class DatasetSplit:
    train_paths: List[str]
    train_labels: List[int]
    test_paths: List[str]
    test_labels: List[int]
    id_to_label: Dict[int, str]


def create_sift():
    # 兼容不同 OpenCV 版本的 SIFT 接口
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create()
    if hasattr(cv2, "xfeatures2d") and hasattr(cv2.xfeatures2d, "SIFT_create"):
        return cv2.xfeatures2d.SIFT_create()
    raise RuntimeError("OpenCV does not provide SIFT. Install opencv-contrib-python.")


def list_images_in_dir(folder: str) -> List[str]:
    # 从目录中收集图像文件，供后续训练/测试使用
    if not os.path.isdir(folder):
        return []
    files = []
    for name in os.listdir(folder):
        p = os.path.join(folder, name)
        if os.path.isfile(p) and name.endswith(IMG_EXTS):
            files.append(p)
    files.sort()
    return files


def parse_pdd_label_map(mapping_file: str) -> Dict[str, str]:
    # 读取 PDD271 的“类别ID -> 中文类别名”映射
    mapping: Dict[str, str] = {}
    if not os.path.isfile(mapping_file):
        return mapping

    with open(mapping_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            class_id = parts[-1]
            class_name = " ".join(parts[:-1])
            mapping[class_id] = class_name
    return mapping


def build_pdd271_split(sample_root: str, train_ratio: float, seed: int) -> DatasetSplit:
    # 按每个类别独立划分训练集和测试集
    if not os.path.isdir(sample_root):
        raise FileNotFoundError(f"PDD271 path not found: {sample_root}")

    mapping_file = os.path.join(sample_root, "label_rename.txt")
    label_map = parse_pdd_label_map(mapping_file)

    class_dirs = []
    for name in os.listdir(sample_root):
        p = os.path.join(sample_root, name)
        if os.path.isdir(p) and name.isdigit():
            class_dirs.append(name)
    class_dirs.sort(key=lambda x: int(x))

    train_paths: List[str] = []
    train_labels: List[int] = []
    test_paths: List[str] = []
    test_labels: List[int] = []
    id_to_label: Dict[int, str] = {}

    rng = random.Random(seed)

    for idx, class_id in enumerate(class_dirs):
        class_folder = os.path.join(sample_root, class_id)
        imgs = list_images_in_dir(class_folder)
        if len(imgs) < 2:
            continue

        rng.shuffle(imgs)
        split_idx = int(len(imgs) * train_ratio)
        split_idx = min(max(split_idx, 1), len(imgs) - 1)

        train = imgs[:split_idx]
        test = imgs[split_idx:]

        train_paths.extend(train)
        train_labels.extend([idx] * len(train))
        test_paths.extend(test)
        test_labels.extend([idx] * len(test))
        id_to_label[idx] = label_map.get(class_id, class_id)

    return DatasetSplit(train_paths, train_labels, test_paths, test_labels, id_to_label)


def build_plantdoc_split(root: str) -> DatasetSplit:
    # PlantDoc 直接使用官方 train/test 文件夹划分
    train_root = os.path.join(root, "train")
    test_root = os.path.join(root, "test")

    if not os.path.isdir(train_root) or not os.path.isdir(test_root):
        raise FileNotFoundError(f"PlantDoc train/test folders not found under: {root}")

    train_classes = {d for d in os.listdir(train_root) if os.path.isdir(os.path.join(train_root, d))}
    test_classes = {d for d in os.listdir(test_root) if os.path.isdir(os.path.join(test_root, d))}
    classes = sorted(train_classes.intersection(test_classes))

    train_paths: List[str] = []
    train_labels: List[int] = []
    test_paths: List[str] = []
    test_labels: List[int] = []
    id_to_label: Dict[int, str] = {}

    for idx, class_name in enumerate(classes):
        train_imgs = list_images_in_dir(os.path.join(train_root, class_name))
        test_imgs = list_images_in_dir(os.path.join(test_root, class_name))
        if not train_imgs or not test_imgs:
            continue

        train_paths.extend(train_imgs)
        train_labels.extend([idx] * len(train_imgs))
        test_paths.extend(test_imgs)
        test_labels.extend([idx] * len(test_imgs))
        id_to_label[idx] = class_name

    return DatasetSplit(train_paths, train_labels, test_paths, test_labels, id_to_label)


def maybe_subsample_per_class(paths: List[str], labels: List[int], max_per_class: int, seed: int) -> Tuple[List[str], List[int]]:
    # 可选：限制每类训练样本数量，便于快速试验
    if max_per_class <= 0:
        return paths, labels

    by_class: Dict[int, List[str]] = {}
    for p, y in zip(paths, labels):
        by_class.setdefault(y, []).append(p)

    rng = random.Random(seed)
    out_paths: List[str] = []
    out_labels: List[int] = []

    for y, plist in by_class.items():
        plist = list(plist)
        rng.shuffle(plist)
        keep = plist[:max_per_class]
        out_paths.extend(keep)
        out_labels.extend([y] * len(keep))

    return out_paths, out_labels


def parse_levels(levels_str: str) -> List[int]:
    # 将 SPM 层级字符串解析成整数列表，例如 "0,1,2"
    levels = sorted({int(x.strip()) for x in levels_str.split(",") if x.strip() != ""})
    if not levels:
        raise ValueError("--spm-levels cannot be empty")
    if levels[0] < 0:
        raise ValueError("SPM levels must be non-negative")
    return levels


class ResNetConvExtractor:
    def __init__(self, model_name: str = "resnet18", layer_name: str = "layer4", use_pretrained: bool = True):
        # 加载预训练 ResNet，并在指定卷积层上注册hook
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.input_size = 224

        if model_name == "resnet18":
            weights = ResNet18_Weights.DEFAULT if use_pretrained else None
            self.model = resnet18(weights=weights)
            self.preprocess = (weights.transforms() if weights is not None else ResNet18_Weights.DEFAULT.transforms())
            self.out_channels = 512
            self.layer_map = {
                "layer2": self.model.layer2,
                "layer3": self.model.layer3,
                "layer4": self.model.layer4,
            }
        elif model_name == "resnet34":
            weights = ResNet34_Weights.DEFAULT if use_pretrained else None
            self.model = resnet34(weights=weights)
            self.preprocess = (weights.transforms() if weights is not None else ResNet34_Weights.DEFAULT.transforms())
            self.out_channels = 512
            self.layer_map = {
                "layer2": self.model.layer2,
                "layer3": self.model.layer3,
                "layer4": self.model.layer4,
            }
        else:
            raise ValueError("Only resnet18 and resnet34 are supported.")

        if layer_name not in self.layer_map:
            raise ValueError(f"Unsupported layer: {layer_name}. Choose from {list(self.layer_map.keys())}")

        self.model.eval().to(self.device)
        self.layer_name = layer_name
        self._feature_map = None
        self._hook = self.layer_map[layer_name].register_forward_hook(self._capture_hook)

    def _capture_hook(self, module, inputs, output):
        # 保存卷积层输出特征图
        self._feature_map = output

    def extract_feature_map(self, image_path: str) -> Optional[np.ndarray]:
        # 对单张图像提取指定卷积层的特征图
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception:
            return None

        tensor = self.preprocess(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _ = self.model(tensor)

        if self._feature_map is None:
            return None

        fmap = self._feature_map.squeeze(0).detach().cpu().numpy()
        return fmap

    def close(self):
        # 释放前向hook
        if self._hook is not None:
            self._hook.remove()
            self._hook = None


def extract_local_conv_descriptors(image_path: str, extractor: ResNetConvExtractor, window_size: int, stride: int):
    # 在卷积特征图上做局部窗口池化，得到局部卷积描述子
    fmap = extractor.extract_feature_map(image_path)
    if fmap is None:
        return None, None, None

    c, h, w = fmap.shape
    window_size = max(1, min(window_size, h, w))
    stride = max(1, stride)

    descriptors = []
    centers = []

    for y in range(0, h - window_size + 1, stride):
        for x in range(0, w - window_size + 1, stride):
            patch = fmap[:, y:y + window_size, x:x + window_size]
            pooled = patch.max(axis=(1, 2))
            descriptors.append(pooled)
            centers.append((x + window_size / 2.0, y + window_size / 2.0))

    if not descriptors:
        pooled = fmap.max(axis=(1, 2))
        descriptors = [pooled]
        centers = [(w / 2.0, h / 2.0)]

    return np.asarray(descriptors, dtype=np.float32), np.asarray(centers, dtype=np.float32), (h, w)


def extract_sift_guided_local_descriptors(
    image_path: str,
    extractor: ResNetConvExtractor,
    sift,
    window_size: int,
    max_keypoints: int,
):
    # 使用 SIFT 检测关键点，再在 ResNet 特征图对应邻域做 Max-Pooling
    fmap = extractor.extract_feature_map(image_path)
    if fmap is None:
        return None, None, None

    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None, None, None

    # 为了与 CNN 输入尺度对齐，先缩放到 224 再做关键点检测
    gray_224 = cv2.resize(gray, (extractor.input_size, extractor.input_size))
    keypoints = sift.detect(gray_224, None)
    if not keypoints:
        return extract_local_conv_descriptors(image_path, extractor, window_size, max(1, window_size))

    keypoints = sorted(keypoints, key=lambda k: k.response, reverse=True)[:max_keypoints]

    _, h, w = fmap.shape
    fx = w / float(extractor.input_size)
    fy = h / float(extractor.input_size)
    half = max(1, window_size // 2)

    descriptors = []
    centers = []
    for kp in keypoints:
        xf = int(round(kp.pt[0] * fx))
        yf = int(round(kp.pt[1] * fy))

        x0 = max(0, xf - half)
        x1 = min(w, xf + half + 1)
        y0 = max(0, yf - half)
        y1 = min(h, yf + half + 1)
        patch = fmap[:, y0:y1, x0:x1]
        if patch.size == 0:
            continue

        pooled = patch.max(axis=(1, 2))
        descriptors.append(pooled)
        centers.append((min(max(xf, 0), w - 1), min(max(yf, 0), h - 1)))

    if not descriptors:
        return extract_local_conv_descriptors(image_path, extractor, window_size, max(1, window_size))

    return np.asarray(descriptors, dtype=np.float32), np.asarray(centers, dtype=np.float32), (h, w)


def collect_train_descriptors(
    image_paths: List[str],
    extractor: ResNetConvExtractor,
    sift,
    window_size: int,
    max_keypoints: int,
    log_every: int = 50,
) -> np.ndarray:
    # 汇总所有训练图像的 SIFT 引导局部卷积描述子，用于训练 BOW 词典
    all_desc = []
    total = len(image_paths)
    failed = 0
    for i, p in enumerate(image_paths, start=1):
        desc, _, _ = extract_sift_guided_local_descriptors(p, extractor, sift, window_size, max_keypoints)
        if desc is not None and len(desc) > 0:
            all_desc.append(desc)
        else:
            failed += 1
        if i % log_every == 0 or i == total:
            print(f"\r[resnet] 训练描述子进度: {i}/{total}", end="", flush=True)
    if total > 0:
        print()
    if failed > 0:
        print(f"[resnet] 读取失败图像数: {failed}")
    if not all_desc:
        raise RuntimeError("No valid descriptors found for BOW training.")
    return np.vstack(all_desc)


def fit_bow_dictionary(train_desc: np.ndarray, n_clusters: int, seed: int) -> MiniBatchKMeans:
    # 用聚类把局部卷积特征压缩成视觉词典
    n_clusters = min(n_clusters, len(train_desc))
    batch_size = 2048
    epochs = 3
    n_samples = len(train_desc)
    n_batches = (n_samples + batch_size - 1) // batch_size
    print(f"[BOW] 描述子总数: {n_samples}, 词典大小: {n_clusters}, 每轮批次数: {n_batches}")

    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, batch_size=batch_size, n_init=1)
    rng = np.random.default_rng(seed)

    for epoch in range(1, epochs + 1):
        order = rng.permutation(n_samples)
        for b in range(n_batches):
            s = b * batch_size
            t = min((b + 1) * batch_size, n_samples)
            idx = order[s:t]
            kmeans.partial_fit(train_desc[idx])
            if (b + 1) % 5 == 0 or b == n_batches - 1:
                print(f"\r[BOW] 训练进度: epoch {epoch}/{epochs}, batch {b + 1}/{n_batches}", end="", flush=True)

    if n_samples > 0:
        print()
    return kmeans


def build_spm_bow_feature(
    image_path: str,
    extractor: ResNetConvExtractor,
    sift,
    kmeans: MiniBatchKMeans,
    levels: List[int],
    window_size: int,
    max_keypoints: int,
) -> np.ndarray:
    # 在不同空间层级上统计 BOW 直方图并拼接，形成 SPM 特征
    desc, centers, fmap_hw = extract_sift_guided_local_descriptors(image_path, extractor, sift, window_size, max_keypoints)
    total_cells = sum((2 ** l) ** 2 for l in levels)
    feat_dim = total_cells * kmeans.n_clusters
    out = np.zeros(feat_dim, dtype=np.float32)

    if desc is None or centers is None or fmap_hw is None or len(desc) == 0:
        return out

    h, w = fmap_hw
    words = pairwise_distances_argmin(desc, kmeans.cluster_centers_, axis=1)

    offset = 0
    max_level = max(levels)
    for l in levels:
        grids = 2 ** l
        cell_h = h / grids
        cell_w = w / grids
        level_weight = 1.0 if l == 0 else 2.0 ** (l - max_level)

        for gy in range(grids):
            y0 = gy * cell_h
            y1 = (gy + 1) * cell_h
            for gx in range(grids):
                x0 = gx * cell_w
                x1 = (gx + 1) * cell_w
                mask = (centers[:, 0] >= x0) & (centers[:, 0] < x1) & (centers[:, 1] >= y0) & (centers[:, 1] < y1)
                idxs = np.where(mask)[0]
                if len(idxs) > 0:
                    hist = np.bincount(words[idxs], minlength=kmeans.n_clusters).astype(np.float32)
                    s = hist.sum()
                    if s > 0:
                        hist /= s
                    hist *= level_weight
                    out[offset:offset + kmeans.n_clusters] = hist
                offset += kmeans.n_clusters

    norm = np.linalg.norm(out)
    if norm > 1e-12:
        out /= norm
    return out


def vectorize_spm_bow(
    image_paths: List[str],
    extractor: ResNetConvExtractor,
    sift,
    kmeans: MiniBatchKMeans,
    levels: List[int],
    window_size: int,
    max_keypoints: int,
    stage: str,
) -> np.ndarray:
    # 将整批图像转换成 SPM+BOW 特征矩阵
    feats = []
    total = len(image_paths)
    for i, p in enumerate(image_paths, start=1):
        feats.append(build_spm_bow_feature(p, extractor, sift, kmeans, levels, window_size, max_keypoints))
        if i % 25 == 0 or i == total:
            print(f"\r[{stage}] SPM-BOW向量化: {i}/{total}", end="", flush=True)
    if total > 0:
        print()
    return np.asarray(feats, dtype=np.float32)


def build_classifier(name: str, seed: int, svm_verbose: bool, linear_svm_max_iter: int):
    # 根据参数构建分类器
    name = name.lower()
    if name == "svm":
        return SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", verbose=False)
    if name == "linear_svm":
        return LinearSVC(C=1.0, class_weight="balanced", max_iter=linear_svm_max_iter, verbose=1 if svm_verbose else 0, dual="auto")
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, random_state=seed, class_weight="balanced_subsample", n_jobs=-1)
    raise ValueError("Unsupported classifier. Use 'svm', 'linear_svm' or 'rf'.")


def save_excel_report(save_path: str, args, split: DatasetSplit, y_test: np.ndarray, pred: np.ndarray, acc: float, report_dict: Dict):
    # 将实验结果写入 Excel，方便后续查看和对比
    if Workbook is None:
        raise RuntimeError("openpyxl is not installed. Please run: pip install openpyxl")

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws.append(["Item", "Value"])
    ws.append(["dataset", args.dataset])
    ws.append(["method", "ResNet+LocalConv+BOW+SPM"])
    ws.append(["resnet_model", args.resnet_model])
    ws.append(["resnet_layer", args.resnet_layer])
    ws.append(["window_size", args.window_size])
    ws.append(["window_stride", args.window_stride])
    ws.append(["descriptor_mode", "SIFT-guided deep local descriptor"])
    ws.append(["max_keypoints", args.max_keypoints])
    ws.append(["spm_levels", args.spm_levels])
    ws.append(["classifier", args.classifier])
    ws.append(["num_clusters", args.num_clusters])
    ws.append(["train_images", len(split.train_paths)])
    ws.append(["test_images", len(split.test_paths)])
    ws.append(["classes", len(split.id_to_label)])
    ws.append(["accuracy", float(acc)])

    ws_report = wb.create_sheet("ClassReport")
    ws_report.append(["class", "precision", "recall", "f1-score", "support"])
    for name, metrics in report_dict.items():
        if isinstance(metrics, dict):
            ws_report.append([
                name,
                metrics.get("precision", ""),
                metrics.get("recall", ""),
                metrics.get("f1-score", ""),
                metrics.get("support", ""),
            ])

    ws_pred = wb.create_sheet("Predictions")
    ws_pred.append(["image_path", "y_true", "y_pred", "true_label", "pred_label", "correct"])
    for p, yt, yp in zip(split.test_paths, y_test.tolist(), pred.tolist()):
        true_label = split.id_to_label.get(int(yt), str(yt))
        pred_label = split.id_to_label.get(int(yp), str(yp))
        ws_pred.append([p, int(yt), int(yp), true_label, pred_label, int(yt == yp)])

    wb.save(save_path)


def main():
    # 主流程：数据准备 -> 特征提取 -> 词典构建 -> 分类训练 -> 结果导出
    parser = argparse.ArgumentParser(description="Ext Task: ResNet local conv descriptors + BOW + SPM")
    parser.add_argument("--dataset", choices=["pdd271", "plantdoc"], required=True)
    parser.add_argument("--pdd-root", default="data_set/PDD271/Sample")
    parser.add_argument("--plantdoc-root", default="data_set/PlantDoc-Dataset-master")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--resnet-model", choices=["resnet18", "resnet34"], default="resnet18")
    parser.add_argument("--resnet-layer", choices=["layer2", "layer3", "layer4"], default="layer3")
    parser.add_argument("--window-size", type=int, default=3, help="Sliding window size on feature map")
    parser.add_argument("--window-stride", type=int, default=2, help="Sliding window stride on feature map")
    parser.add_argument("--max-keypoints", type=int, default=500, help="Max SIFT keypoints per image")
    parser.add_argument("--num-clusters", type=int, default=300)
    parser.add_argument("--spm-levels", default="0,1,2", help="Comma-separated SPM levels, e.g. 0,1,2")
    parser.add_argument("--classifier", choices=["svm", "linear_svm", "rf"], default="linear_svm")
    parser.add_argument("--svm-verbose", action="store_true", help="Show classifier training output")
    parser.add_argument("--linear-svm-max-iter", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-per-class", type=int, default=0)
    parser.add_argument("--use-pretrained", action="store_true", dest="use_pretrained", default=True, help="Use ImageNet pretrained ResNet weights")
    parser.add_argument("--no-pretrained", action="store_false", dest="use_pretrained", help="Do not use pretrained ResNet weights")
    parser.add_argument("--save-model", default="ext_task/resnet_bow_spm_model.pkl")
    parser.add_argument("--save-report", default="ext_task/experiment_report.xlsx")
    args = parser.parse_args()

    levels = parse_levels(args.spm_levels)

    if args.dataset == "pdd271":
        split = build_pdd271_split(args.pdd_root, args.train_ratio, args.seed)
    else:
        split = build_plantdoc_split(args.plantdoc_root)

    if not split.train_paths or not split.test_paths:
        raise RuntimeError("No valid train/test samples found. Check dataset paths.")

    if args.max_train_per_class > 0:
        split.train_paths, split.train_labels = maybe_subsample_per_class(
            split.train_paths,
            split.train_labels,
            args.max_train_per_class,
            args.seed,
        )

    # 输出数据集基本统计信息
    print(f"Train images: {len(split.train_paths)}")
    print(f"Test images : {len(split.test_paths)}")
    print(f"Classes     : {len(split.id_to_label)}")
    print(f"SPM levels  : {levels}")
    print(f"ResNet      : {args.resnet_model} / {args.resnet_layer}")
    print(f"Window      : {args.window_size} x {args.window_size}")

    # 初始化 ResNet 特征提取器
    extractor = ResNetConvExtractor(model_name=args.resnet_model, layer_name=args.resnet_layer, use_pretrained=args.use_pretrained)
    sift = create_sift()

    try:
        # 1) 提取训练集局部卷积描述子  2) 构建 BOW 词典
        print("在训练集上提取 ResNet 局部卷积特征...")
        train_desc = collect_train_descriptors(split.train_paths, extractor, sift, args.window_size, args.max_keypoints)

        print("构建BOW词典...")
        kmeans = fit_bow_dictionary(train_desc, args.num_clusters, args.seed)

        # 3) 将训练集和测试集转成 SPM+BOW 特征
        print("向量化训练集和测试集（SPM+BOW）...")
        x_train = vectorize_spm_bow(split.train_paths, extractor, sift, kmeans, levels, args.window_size, args.max_keypoints, stage="train")
        x_test = vectorize_spm_bow(split.test_paths, extractor, sift, kmeans, levels, args.window_size, args.max_keypoints, stage="test")

        y_train = np.array(split.train_labels, dtype=np.int32)
        y_test = np.array(split.test_labels, dtype=np.int32)

        # 4) 训练分类器并进行评估
        clf = build_classifier(args.classifier, args.seed, args.svm_verbose, args.linear_svm_max_iter)
        print(f"使用分类器: {args.classifier}")
        if args.classifier == "svm":
            print("[SVM] 训练中...", end="", flush=True)
        clf.fit(x_train, y_train)
        if args.classifier == "svm":
            print("\r[SVM] 训练完成      ")

        pred = clf.predict(x_test)
        acc = accuracy_score(y_test, pred)

        print(f"\n测试准确率: {acc:.4f}")
        target_names = [split.id_to_label[i] for i in sorted(split.id_to_label.keys())]
        report_text = classification_report(y_test, pred, target_names=target_names, digits=4, zero_division=0)
        print("\n分类报告:")
        print(report_text)

        # 保存文本版和结构化版分类报告
        report_dict = classification_report(y_test, pred, target_names=target_names, digits=4, zero_division=0, output_dict=True)
        save_excel_report(args.save_report, args, split, y_test, pred, acc, report_dict)

        save_dir = os.path.dirname(args.save_model)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        payload = {
            "dataset": args.dataset,
            "method": "ResNet+LocalConv+BOW+SPM",
            "resnet_model": args.resnet_model,
            "resnet_layer": args.resnet_layer,
            "window_size": args.window_size,
            "window_stride": args.window_stride,
            "max_keypoints": args.max_keypoints,
            "descriptor_mode": "SIFT-guided deep local descriptor",
            "spm_levels": levels,
            "kmeans": kmeans,
            "classifier": clf,
            "id_to_label": split.id_to_label,
            "num_clusters": kmeans.n_clusters,
        }
        # 保存模型和类别映射，便于后续复现
        with open(args.save_model, "wb") as f:
            pickle.dump(payload, f)

        print(f"模型已保存到: {args.save_model}")
        print(f"实验报告已保存到: {args.save_report}")
    finally:
        extractor.close()


if __name__ == "__main__":
    main()
