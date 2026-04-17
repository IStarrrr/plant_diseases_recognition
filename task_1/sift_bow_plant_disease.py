import argparse
import os
import pickle
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import pairwise_distances_argmin
from sklearn.svm import SVC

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

# 从文件夹里筛出“可用图片文件路径列表”
def list_images_in_dir(folder: str) -> List[str]:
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
    # 读取“类别ID -> 中文病害名称”的映射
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

#把 PDD271 数据集按“每个类别独立的训练/测试划分”整理成统一的数据结构
def build_pdd271_split(sample_root: str, train_ratio: float, seed: int) -> DatasetSplit:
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
        # 按每个类别独立切分 70/30（可通过参数调整）
        split_idx = int(len(imgs) * train_ratio)
        split_idx = min(max(split_idx, 1), len(imgs) - 1)

        train = imgs[:split_idx]
        test = imgs[split_idx:]

        train_paths.extend(train)
        train_labels.extend([idx] * len(train))
        test_paths.extend(test)
        test_labels.extend([idx] * len(test))

        id_to_label[idx] = label_map.get(class_id, class_id)

    return DatasetSplit(
        train_paths=train_paths,
        train_labels=train_labels,
        test_paths=test_paths,
        test_labels=test_labels,
        id_to_label=id_to_label,
    )


def build_plantdoc_split(root: str) -> DatasetSplit:
    train_root = os.path.join(root, "train")
    test_root = os.path.join(root, "test")

    if not os.path.isdir(train_root) or not os.path.isdir(test_root):
        raise FileNotFoundError(f"PlantDoc train/test folders not found under: {root}")

    # PlantDoc 使用官方目录划分：train 训练、test 测试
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

    return DatasetSplit(
        train_paths=train_paths,
        train_labels=train_labels,
        test_paths=test_paths,
        test_labels=test_labels,
        id_to_label=id_to_label,
    )


def maybe_subsample_per_class(paths: List[str], labels: List[int], max_per_class: int, seed: int) -> Tuple[List[str], List[int]]:
    # 可选：对每类训练样本限量，便于快速实验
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


def extract_sift_descriptors(
    image_paths: List[str],
    sift,
    stage: str = "dataset",
    log_every: int = 200,
) -> List[Optional[np.ndarray]]:
    # 对每张图像提取 SIFT 描述子；若读图失败则记录为 None
    desc_list: List[Optional[np.ndarray]] = []
    failed = 0
    total = len(image_paths)
    for i, p in enumerate(image_paths, start=1):
        img = cv2.imread(p)
        if img is None:
            desc_list.append(None)
            failed += 1
            if failed <= 3:
                print(f"[{stage}] 警告：读取失败 -> {p}")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, des = sift.detectAndCompute(gray, None)
        desc_list.append(des)
        if i % log_every == 0 or i == total:
            print(f"\r[{stage}] SIFT进度: {i}/{total}", end="", flush=True)
    if total > 0:
        print()
    if failed > 3:
        print(f"[{stage}] 共有 {failed} 张图像读取失败（仅显示前3条路径）")
    return desc_list


def fit_bow_dictionary(train_desc: List[Optional[np.ndarray]], n_clusters: int, seed: int) -> MiniBatchKMeans:
    # 将所有训练图像描述子聚类，构建视觉词典（Bag of Visual Words）
    all_desc = [d for d in train_desc if d is not None and len(d) > 0]
    if not all_desc:
        raise RuntimeError("No SIFT descriptors extracted from training images.")

    stacked = np.vstack(all_desc)
    n_clusters = min(n_clusters, len(stacked))

    # 使用 partial_fit 手动迭代，打印可见进度，避免长时间无输出
    bow_batch_size = 2048
    bow_epochs = 3
    n_samples = len(stacked)
    n_batches = (n_samples + bow_batch_size - 1) // bow_batch_size
    print(f"[BOW] 描述子总数: {n_samples}, 词典大小: {n_clusters}, 每轮批次数: {n_batches}")

    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=seed,
        batch_size=bow_batch_size,
        n_init=1,
    )

    rng = np.random.default_rng(seed)
    for epoch in range(1, bow_epochs + 1):
        order = rng.permutation(n_samples)
        for b in range(n_batches):
            start = b * bow_batch_size
            end = min((b + 1) * bow_batch_size, n_samples)
            batch_idx = order[start:end]
            kmeans.partial_fit(stacked[batch_idx])

            if (b + 1) % 5 == 0 or b == n_batches - 1:
                print(
                    f"\r[BOW] 训练进度: epoch {epoch}/{bow_epochs}, batch {b + 1}/{n_batches}",
                    end="",
                    flush=True,
                )

    if n_samples > 0:
        print()

    return kmeans


def descriptors_to_bow_hist(desc_list: List[Optional[np.ndarray]], kmeans: MiniBatchKMeans) -> np.ndarray:
    # 把每张图像的局部特征映射到视觉词，并统计归一化直方图
    k = kmeans.n_clusters
    feats = np.zeros((len(desc_list), k), dtype=np.float32)

    for i, des in enumerate(desc_list):
        if des is None or len(des) == 0:
            continue
        words = pairwise_distances_argmin(des, kmeans.cluster_centers_, axis=1)
        hist = np.bincount(words, minlength=k).astype(np.float32)
        s = hist.sum()
        if s > 0:
            hist /= s
        feats[i] = hist

    return feats


def build_classifier(name: str, seed: int):
    # 可在 SVM 与随机森林之间切换
    name = name.lower()
    if name == "svm":
        return SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced")
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, random_state=seed, class_weight="balanced_subsample", n_jobs=-1)
    raise ValueError("Unsupported classifier. Use 'svm' or 'rf'.")


def print_dataset_stats(split: DatasetSplit):
    print(f"Train images: {len(split.train_paths)}")
    print(f"Test images : {len(split.test_paths)}")
    print(f"Classes     : {len(split.id_to_label)}")


def save_excel_report(
    save_path: str,
    args,
    split: DatasetSplit,
    y_test: np.ndarray,
    pred: np.ndarray,
    acc: float,
    report_dict: Dict,
):
    if Workbook is None:
        raise RuntimeError("openpyxl is not installed. Please run: pip install openpyxl")

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    wb = Workbook()

    # Sheet1: 汇总信息
    ws_summary = wb.active
    ws_summary.title = "Summary"
    ws_summary.append(["Item", "Value"])
    ws_summary.append(["dataset", args.dataset])
    ws_summary.append(["classifier", args.classifier])
    ws_summary.append(["num_clusters", args.num_clusters])
    ws_summary.append(["seed", args.seed])
    ws_summary.append(["train_images", len(split.train_paths)])
    ws_summary.append(["test_images", len(split.test_paths)])
    ws_summary.append(["classes", len(split.id_to_label)])
    ws_summary.append(["accuracy", float(acc)])

    # Sheet2: 分类报告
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

    # Sheet3: 逐样本预测结果
    ws_pred = wb.create_sheet("Predictions")
    ws_pred.append(["image_path", "y_true", "y_pred", "true_label", "pred_label", "correct"])
    for p, yt, yp in zip(split.test_paths, y_test.tolist(), pred.tolist()):
        true_label = split.id_to_label.get(int(yt), str(yt))
        pred_label = split.id_to_label.get(int(yp), str(yp))
        ws_pred.append([p, int(yt), int(yp), true_label, pred_label, int(yt == yp)])

    wb.save(save_path)


def main():
    # 参数化运行：支持两套数据集与不同分类器配置
    parser = argparse.ArgumentParser(description="SIFT + BOW plant disease classification")
    parser.add_argument("--dataset", choices=["pdd271", "plantdoc"], required=True, help="Dataset type")
    parser.add_argument("--pdd-root", default="data_set/PDD271/Sample", help="PDD271 sample root")
    parser.add_argument("--plantdoc-root", default="data_set/PlantDoc-Dataset-master", help="PlantDoc root")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="PDD271 per-class train ratio")
    parser.add_argument("--num-clusters", type=int, default=300, help="BOW codebook size")
    parser.add_argument("--classifier", choices=["svm", "rf"], default="svm", help="Classifier type")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--max-train-per-class",
        type=int,
        default=0,
        help="Optional cap for each class in training set (0 means use all)",
    )
    parser.add_argument(
        "--save-report",
        default="task_1/experiment_report.xlsx",
        help="Path to save Excel report (.xlsx)",
    )
    parser.add_argument("--save-model", default="task_1/sift_bow_model.pkl", help="Path to save model")
    args = parser.parse_args()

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

    print_dataset_stats(split)

    # 1) 提取训练集 SIFT  2) 聚类形成 BOW 词典  3) 向量化训练/测试集
    sift = create_sift()
    print("在训练集上提取SIFT特征...")
    train_desc = extract_sift_descriptors(split.train_paths, sift, stage="train")

    print("构建BOW词典...")
    kmeans = fit_bow_dictionary(train_desc, args.num_clusters, args.seed)

    print("向量化训练集和测试集...")
    x_train = descriptors_to_bow_hist(train_desc, kmeans)
    test_desc = extract_sift_descriptors(split.test_paths, sift, stage="test")
    x_test = descriptors_to_bow_hist(test_desc, kmeans)

    y_train = np.array(split.train_labels, dtype=np.int32)
    y_test = np.array(split.test_labels, dtype=np.int32)

    clf = build_classifier(args.classifier, args.seed)
    print(f"使用分类器: {args.classifier}")
    clf.fit(x_train, y_train)

    pred = clf.predict(x_test)
    acc = accuracy_score(y_test, pred)

    print(f"\n测试准确率: {acc:.4f}")
    print("\n分类报告:")
    target_names = [split.id_to_label[i] for i in sorted(split.id_to_label.keys())]
    print(classification_report(y_test, pred, target_names=target_names, digits=4, zero_division=0))
    report_dict = classification_report(
        y_test,
        pred,
        target_names=target_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    save_excel_report(
        save_path=args.save_report,
        args=args,
        split=split,
        y_test=y_test,
        pred=pred,
        acc=acc,
        report_dict=report_dict,
    )

    # 保存词典、分类器和标签映射，便于后续推理复用
    save_dir = os.path.dirname(args.save_model)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    payload = {
        "dataset": args.dataset,
        "kmeans": kmeans,
        "classifier": clf,
        "id_to_label": split.id_to_label,
        "num_clusters": kmeans.n_clusters,
    }
    with open(args.save_model, "wb") as f:
        pickle.dump(payload, f)

    print(f"模型已保存到: {args.save_model}")
    print(f"实验报告已保存到: {args.save_report}")


if __name__ == "__main__":
    main()
