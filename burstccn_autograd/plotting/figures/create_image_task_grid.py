from collections import defaultdict
import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os
import random
from typing import List, Tuple

from burstccn.datasets.dataset_utils import get_cached_image_folder
from PIL import Image


def is_image_folder_like(dataset):
    return hasattr(dataset, "samples")


def collect_examples_by_class_fast(
    dataset,
    examples_per_class: int,
    num_classes_to_show: int,
    transform,
    seed: int = 42
) -> Tuple[dict, List[str]]:
    """
    Efficiently collect image examples using dataset.samples (ImageFolder-style).
    """
    random.seed(seed)
    class_to_paths = defaultdict(list)
    for path, label in dataset.samples:
        class_to_paths[label].append(path)

    available_classes = sorted(class_to_paths.keys())
    selected_classes = random.sample(available_classes, num_classes_to_show)

    class_to_images = {}
    for idx in selected_classes:
        paths = random.sample(class_to_paths[idx], examples_per_class)
        images = [transform(Image.open(p).convert("RGB")) for p in paths]
        class_to_images[idx] = images

    class_names = [dataset.classes[idx] for idx in selected_classes]
    return class_to_images, class_names


def collect_examples_by_class_cifar(
    dataset,
    examples_per_class: int,
    num_classes_to_show: int,
    seed: int = 42
) -> Tuple[dict, List[str]]:
    """
    Collect examples from in-memory dataset like CIFAR-10.
    """
    random.seed(seed)
    class_to_images = defaultdict(list)

    all_classes = list(set(label for _, label in dataset))
    selected_classes = random.sample(all_classes, num_classes_to_show)

    for img, label in dataset:
        if label in selected_classes and len(class_to_images[label]) < examples_per_class:
            class_to_images[label].append(img)
        if all(len(v) == examples_per_class for v in class_to_images.values()):
            break

    class_names = [dataset.classes[i] for i in selected_classes]
    return {cls: class_to_images[cls] for cls in selected_classes}, class_names


def collect_examples_by_class_auto(
    dataset,
    examples_per_class: int,
    num_classes_to_show: int,
    transform,
    seed: int = 42
) -> Tuple[dict, List[str]]:
    """
    Automatically choose fast or in-memory strategy based on dataset type.
    """
    if is_image_folder_like(dataset):
        return collect_examples_by_class_fast(dataset, examples_per_class, num_classes_to_show, transform, seed)
    else:
        return collect_examples_by_class_cifar(dataset, examples_per_class, num_classes_to_show, seed)


def plot_class_grid(
    class_to_images,
    class_names,
    examples_per_class,
    dataset_name="Dataset",
    save_path="figure_pdfs/grid.pdf",
    max_visible_rows=4
):
    """
    Plot a grid of image examples grouped by class, showing up to max_visible_rows classes.
    """
    total_rows = len(class_names)
    rows_to_show = min(max_visible_rows, total_rows)

    fig, axes = plt.subplots(rows_to_show, examples_per_class,
                             figsize=(examples_per_class * 2, rows_to_show * 2))
    fig.suptitle(dataset_name, fontsize=40, y=1.02)

    if rows_to_show == 1:
        axes = axes[None, :]
    if examples_per_class == 1:
        axes = axes[:, None]

    class_keys = list(class_to_images.keys())

    def render_row(row_idx, label, images):
        for col_idx in range(examples_per_class):
            ax = axes[row_idx, col_idx]
            img = images[col_idx]
            if isinstance(img, torch.Tensor):
                img = img.permute(1, 2, 0).numpy()
            ax.imshow(img, interpolation='nearest')
            ax.set_aspect('equal')
            ax.axis('off')
            if col_idx == 0:
                ax.set_ylabel(label, rotation=0, labelpad=50,
                              va='center', ha='right', fontsize=10)

    for row in range(rows_to_show):
        class_idx = class_keys[row]
        class_name = class_names[row]
        render_row(row, class_name, class_to_images[class_idx])

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Saved grid to {save_path}")


# ==== Main Entry Point ====
if __name__ == "__main__":
    # dataset_name = "ImageNet"  # or "ImageNet"
    dataset_names = ["CIFAR-10", "ImageNet"]
    for dataset_name in dataset_names:
        examples_per_class = 5
        num_classes_to_show = 5

        if dataset_name == "CIFAR-10":
            transform = transforms.Compose([
                # transforms.Resize(224),
                transforms.ToTensor(),
            ])
            dataset = torchvision.datasets.CIFAR10(
                root='../../data', train=True, download=True, transform=transform
            )

        elif dataset_name == "ImageNet":
            root = r"E:\CLS-LOC"
            split = "val"
            data_dir = os.path.join(root, split)
            cache_file = os.path.join(root, f"imagenet_{split}_cache.pkl")

            transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
            ])

            dataset = get_cached_image_folder(data_dir, cache_file=cache_file, transform=transform)

        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")

        class_to_images, class_names = collect_examples_by_class_auto(
            dataset, examples_per_class, num_classes_to_show, transform
        )

        plot_class_grid(
            class_to_images,
            class_names,
            examples_per_class,
            dataset_name=dataset_name,
            save_path=f"pdf_resources/image_tasks/{dataset_name.lower()}_grid.pdf"
        )
