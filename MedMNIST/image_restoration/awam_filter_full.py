from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from medmnist import PneumoniaMNIST

from correction_filter import snp, calculate_weights, manhattan_distance, reconstruct_pixel

# =========================
# Sem detecção de ruído, filtra imagem toda
# =========================

def get_clean_neighbors_full(image, pixel, n=3):
    i0, j0 = pixel
    height, width = image.shape
    D = 1
    neighbors = []
    max_distance = height + width

    while len(neighbors) < n and D <= max_distance:
        neighbors = []
        for i in range(height):
            for j in range(width):
                distance = manhattan_distance(
                    (i, j),
                    (i0, j0)
                )
                # Considera pixels intermediários como limpos
                if distance <= D and 0 < image[i, j] < 1:
                    neighbors.append((i, j))
        D += 1
    return neighbors


def awam_filter_full(image, n=3, beta=3):
    image = np.asarray(image, dtype=float)
    if image.ndim == 3 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 2:
        raise ValueError("A imagem deve ter formato 2D.")
    if n < 1 or beta <= 0:
        raise ValueError("n deve ser >= 1 e beta deve ser > 0.")
    restored = image.copy()
    height, width = image.shape
    for i in range(height):
        for j in range(width):
            # Identifica candidatos a ruído
            if image[i, j] == 0 or image[i, j] == 1:
                pixel = (i, j)
                neighbors = get_clean_neighbors_full(
                    image,
                    pixel,
                    n=n
                )
                if len(neighbors) == 0:
                    continue
                weights = calculate_weights(
                    neighbors,
                    pixel,
                    beta=beta
                )
                restored[i, j] = reconstruct_pixel(
                    image,
                    neighbors,
                    weights
                )

    return np.clip(restored, 0, 1)


def main():
    pneumonia_test = PneumoniaMNIST(
        split="test",
        download=True,
        transform=transforms.ToTensor()
    )
    img, _ = pneumonia_test[0]

    noisy_img, noise_mask = snp(img, k=200, p=50, seed=1950)
    noisy_np = noisy_img.squeeze().numpy()
    restored_full = awam_filter_full(noisy_np,n=3,beta=3)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes = axes.flatten()

    images = [
        (img.squeeze().numpy(), "Original", "gray"),
        (noisy_img.squeeze().numpy(), "Com ruído Salt & Pepper", "gray"),
        (restored_full, "AWAM Full", "gray")
    ]

    for ax, (image, title, cmap) in zip(axes, images):
        ax.imshow(image, cmap=cmap)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.axis('off')

    output_dir = Path(__file__).resolve().parent / "assets"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "awam_filter_full.png"

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    main()
