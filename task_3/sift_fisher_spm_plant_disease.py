import argparse
import os
import pickle
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.mixture import GaussianMixture
from sklearn.svm import LinearSVC, SVC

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
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create()
    if hasattr(cv2, "xfeatures2d") and hasattr(cv2.xfeatures2d, "SIFT_create"):
        return cv2.xfeatures2d.SIFT_create()
    raise RuntimeError("OpenCV does not provide SIFT. Install opencv-contrib-python.")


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
    levels = sorted({int(x.strip()) for x in levels_str.split(",") if x.strip() != ""})
    if not levels:
        raise ValueError("--spm-levels cannot be empty")
    if levels[0] < 0:
        raise ValueError("SPM levels must be non-negative")
    return levels


def extract_sift_with_keypoints(image_path: str, sift):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None, None
    keypoints, des = sift.detectAndCompute(img, None)
    return img.shape[:2], keypoints, des


def collect_train_descriptors(image_paths: List[str], sift, log_every: int = 200) -> np.ndarray:
    all_desc = []
    total = len(image_paths)
    failed = 0
    for i, p in enumerate(image_paths, start=1):
        _, _, des = extract_sift_with_keypoints(p, sift)
        if des is not None and len(des) > 0:
            all_desc.append(des)
        elif des is None:
            failed += 1
        if i % log_every == 0 or i == total:
            print(f"\r[gmm] SIFT进度: {i}/{total}", end="", flush=True)
    if total > 0:
        print()
    if failed > 0:
        print(f"[gmm] 读取失败图像数: {failed}")
    if not all_desc:
        raise RuntimeError("No valid SIFT descriptors found for GMM training.")
    return np.vstack(all_desc)


def fit_gmm_for_fisher(
    stacked_desc: np.ndarray,
    n_components: int,
    seed: int,
    max_desc: int,
    max_iter: int,
    tol: float,
    n_init: int,
) -> GaussianMixture:
    if max_desc > 0 and len(stacked_desc) > max_desc:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(stacked_desc), size=max_desc, replace=False)
        train_x = stacked_desc[idx]
    else:
        train_x = stacked_desc

    n_components = min(n_components, len(train_x))
    print(f"[GMM] 用于拟合的描述子数: {len(train_x)}, 高斯分量: {n_components}")

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="diag",
        random_state=seed,
        reg_covar=1e-6,
        max_iter=max_iter,
        tol=tol,
        n_init=n_init,
        init_params="kmeans",
        verbose=2,
    )
    gmm.fit(train_x)
    return gmm


def fisher_vector(des: np.ndarray, gmm: GaussianMixture) -> np.ndarray:
    k = gmm.n_components
    d = gmm.means_.shape[1]
    dim = 2 * k * d

    if des is None or len(des) == 0:
        return np.zeros(dim, dtype=np.float32)

    x = des.astype(np.float64)
    q = gmm.predict_proba(x)
    n = x.shape[0]

    pi = gmm.weights_
    mu = gmm.means_
    var = gmm.covariances_
    sigma = np.sqrt(var)

    q_sum = q.sum(axis=0)[:, np.newaxis]
    q_x = q.T @ x
    q_x2 = q.T @ (x ** 2)

    d_mu = (q_x - q_sum * mu) / (n * np.sqrt(pi)[:, np.newaxis] * sigma)
    d_sigma = (q_x2 - 2 * q_x * mu + q_sum * (mu ** 2) - q_sum * var) / (
        n * np.sqrt(2 * pi)[:, np.newaxis] * var
    )

    fv = np.hstack([d_mu.reshape(-1), d_sigma.reshape(-1)]).astype(np.float32)
    fv = np.sign(fv) * np.sqrt(np.abs(fv) + 1e-12)
    norm = np.linalg.norm(fv)
    if norm > 1e-12:
        fv /= norm
    return fv


def build_spm_fisher_feature(image_path: str, sift, gmm: GaussianMixture, levels: List[int]) -> np.ndarray:
    shape, keypoints, des = extract_sift_with_keypoints(image_path, sift)
    cell_dim = 2 * gmm.n_components * gmm.means_.shape[1]
    total_cells = sum((2 ** l) ** 2 for l in levels)
    out = np.zeros(total_cells * cell_dim, dtype=np.float32)

    if shape is None or keypoints is None or des is None or len(des) == 0:
        return out

    h, w = shape
    pts = np.array([kp.pt for kp in keypoints], dtype=np.float32)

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
                mask = (pts[:, 0] >= x0) & (pts[:, 0] < x1) & (pts[:, 1] >= y0) & (pts[:, 1] < y1)
                idxs = np.where(mask)[0]
                if len(idxs) > 0:
                    fv = fisher_vector(des[idxs], gmm) * level_weight
                    out[offset:offset + cell_dim] = fv
                offset += cell_dim

    norm = np.linalg.norm(out)
    if norm > 1e-12:
        out /= norm
    return out


def vectorize_spm_fisher(image_paths: List[str], sift, gmm: GaussianMixture, levels: List[int], stage: str) -> np.ndarray:
    feats = []
    total = len(image_paths)
    for i, p in enumerate(image_paths, start=1):
        feats.append(build_spm_fisher_feature(p, sift, gmm, levels))
        if i % 50 == 0 or i == total:
            print(f"\r[{stage}] SPM-Fisher向量化: {i}/{total}", end="", flush=True)
    if total > 0:
        print()
    return np.asarray(feats, dtype=np.float32)


def build_classifier(name: str, seed: int, svm_verbose: bool, linear_svm_max_iter: int):
    name = name.lower()
    if name == "svm":
        return SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            class_weight="balanced",
            verbose=False,
        )
    if name == "linear_svm":
        return LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=linear_svm_max_iter,
            verbose=1 if svm_verbose else 0,
            dual="auto",
        )
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, random_state=seed, class_weight="balanced_subsample", n_jobs=-1)
    raise ValueError("Unsupported classifier. Use 'svm', 'linear_svm' or 'rf'.")


def save_excel_report(save_path: str, args, split: DatasetSplit, y_test: np.ndarray, pred: np.ndarray, acc: float, report_dict: Dict):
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
    ws.append(["method", "SIFT+Fisher+SPM"])
    ws.append(["spm_levels", args.spm_levels])
    ws.append(["classifier", args.classifier])
    ws.append(["fisher_components", args.fisher_components])
    ws.append(["train_images", len(split.train_paths)])
    ws.append(["test_images", len(split.test_paths)])
    ws.append(["classes", len(split.id_to_label)])
    ws.append(["accuracy", float(acc)])

    ws_report = wb.create_sheet("ClassReport")
    ws_report.append(["class", "precision", "recall", "f1-score", "support"])
    for name, metrics in report_dict.items():
        if isinstance(metrics, dict):
            ws_report.append([name, metrics.get("precision", ""), metrics.get("recall", ""), metrics.get("f1-score", ""), metrics.get("support", "")])

    ws_pred = wb.create_sheet("Predictions")
    ws_pred.append(["image_path", "y_true", "y_pred", "true_label", "pred_label", "correct"])
    for p, yt, yp in zip(split.test_paths, y_test.tolist(), pred.tolist()):
        true_label = split.id_to_label.get(int(yt), str(yt))
        pred_label = split.id_to_label.get(int(yp), str(yp))
        ws_pred.append([p, int(yt), int(yp), true_label, pred_label, int(yt == yp)])

    wb.save(save_path)


def main():
    parser = argparse.ArgumentParser(description="Task3: SIFT + Fisher Vector + SPM plant disease classification")
    parser.add_argument("--dataset", choices=["pdd271", "plantdoc"], required=True)
    parser.add_argument("--pdd-root", default="data_set/PDD271/Sample")
    parser.add_argument("--plantdoc-root", default="data_set/PlantDoc-Dataset-master")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--spm-levels", default="0,1", help="Comma-separated SPM levels, e.g. 0,1,2")
    parser.add_argument("--fisher-components", type=int, default=32)
    parser.add_argument("--max-gmm-descriptors", type=int, default=200000)
    parser.add_argument("--gmm-max-iter", type=int, default=200)
    parser.add_argument("--gmm-tol", type=float, default=1e-3)
    parser.add_argument("--gmm-n-init", type=int, default=2)
    parser.add_argument("--classifier", choices=["svm", "linear_svm", "rf"], default="linear_svm")
    parser.add_argument("--svm-verbose", action="store_true", help="Deprecated: kept for compatibility, no longer prints libsvm spam")
    parser.add_argument("--linear-svm-max-iter", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-per-class", type=int, default=0)
    parser.add_argument("--save-model", default="task_3/sift_fisher_spm_model.pkl")
    parser.add_argument("--save-report", default="task_3/experiment_report.xlsx")
    args = parser.parse_args()

    levels = parse_levels(args.spm_levels)

    if args.dataset == "pdd271":
        split = build_pdd271_split(args.pdd_root, args.train_ratio, args.seed)
    else:
        split = build_plantdoc_split(args.plantdoc_root)

    if not split.train_paths or not split.test_paths:
        raise RuntimeError("No valid train/test samples found. Check dataset paths.")

    if args.max_train_per_class > 0:
        split.train_paths, split.train_labels = maybe_subsample_per_class(split.train_paths, split.train_labels, args.max_train_per_class, args.seed)

    print(f"Train images: {len(split.train_paths)}")
    print(f"Test images : {len(split.test_paths)}")
    print(f"Classes     : {len(split.id_to_label)}")
    print(f"SPM levels  : {levels}")

    sift = create_sift()

    print("在训练集上提取GMM用SIFT...")
    stacked_desc = collect_train_descriptors(split.train_paths, sift)

    print("拟合Fisher GMM...")
    gmm = fit_gmm_for_fisher(
        stacked_desc,
        args.fisher_components,
        args.seed,
        args.max_gmm_descriptors,
        args.gmm_max_iter,
        args.gmm_tol,
        args.gmm_n_init,
    )

    print("向量化训练集和测试集（SPM+Fisher）...")
    x_train = vectorize_spm_fisher(split.train_paths, sift, gmm, levels, stage="train")
    x_test = vectorize_spm_fisher(split.test_paths, sift, gmm, levels, stage="test")

    y_train = np.array(split.train_labels, dtype=np.int32)
    y_test = np.array(split.test_labels, dtype=np.int32)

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

    report_dict = classification_report(y_test, pred, target_names=target_names, digits=4, zero_division=0, output_dict=True)
    save_excel_report(args.save_report, args, split, y_test, pred, acc, report_dict)

    save_dir = os.path.dirname(args.save_model)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    payload = {
        "dataset": args.dataset,
        "method": "SIFT+Fisher+SPM",
        "spm_levels": levels,
        "gmm": gmm,
        "classifier": clf,
        "id_to_label": split.id_to_label,
    }
    with open(args.save_model, "wb") as f:
        pickle.dump(payload, f)

    print(f"模型已保存到: {args.save_model}")
    print(f"实验报告已保存到: {args.save_report}")


if __name__ == "__main__":
    main()
