import numpy as np
import torch
import matplotlib.pyplot as plt
from torchvision import transforms
from medmnist import PneumoniaMNIST, OCTMNIST, BreastMNIST

transform = transforms.ToTensor()
pneumonia = PneumoniaMNIST(split='train', download=True, transform=transform)
breast    = BreastMNIST(split='train', download=True, transform=transform)
octmnist  = OCTMNIST(split='train', download=True, transform=transform)

# =========================
# Função SnP
# =========================

def snp(img_tensor, k, p, seed):
    rng = np.random.default_rng(seed)
    pixels = rng.choice(784, size=k, replace=False)
    n_salt = int(k * p / 100)
    n_pepper = k - n_salt
    noise_values = np.array(
        [1.0] * n_salt + [0.0] * n_pepper
    )
    rng.shuffle(noise_values)
    flat = img_tensor.view(-1).clone().numpy()
    mask = np.zeros(784, dtype=np.uint8)
    flat[pixels] = noise_values
    mask[pixels] = 1
    noisy_image = torch.tensor(flat).view(1, 28, 28)
    noise_mask = torch.tensor(mask).view(1, 28, 28)

    return noisy_image, noise_mask

# =========================
# Distância Manhattan
# =========================

def manhattan_distance(p1, p2):
    i1, j1 = p1
    i2, j2 = p2
    return abs(i1 - i2) + abs(j1 - j2)


# =========================
# Busca de pixels limpos
# =========================

def get_clean_neighbors(image, mask, pixel, n=3):
    i0, j0 = pixel
    height, width = image.shape
    D = 1
    neighbors = []
    while len(neighbors) < n:
        neighbors = []
        for i in range(height):
            for j in range(width):
                distance = manhattan_distance(
                    (i, j),
                    (i0, j0)
                )
                if distance <= D and mask[i, j] == 0:
                    neighbors.append((i, j))

        if len(neighbors) >= n:
            break
        D += 1
    return neighbors


# =========================
# Cálculo dos pesos
# =========================

def calculate_weights(neighbors, pixel, beta=3):

    distances = [
        manhattan_distance(pixel, neighbor)
        for neighbor in neighbors
    ]
    alpha = np.array([
        1 / (beta ** distance)
        for distance in distances
    ])
    weights = alpha / alpha.sum()

    return weights


# =========================
# Reconstrução
# =========================

def reconstruct_pixel(image, neighbors, weights):
    values = np.array([
        image[i, j]
        for i, j in neighbors
    ])
    return np.sum(values * weights)


# =========================
# AWAM
# =========================

def awam_filter(image, mask, n=3, beta=3):

    image = np.asarray(image, dtype=float)
    mask = np.asarray(mask, dtype=np.uint8)
    restored = image.copy()
    height, width = image.shape

    for i in range(height):
        for j in range(width):
            if mask[i, j] == 1:
                pixel = (i, j)
                neighbors = get_clean_neighbors(
                    image,
                    mask,
                    pixel,
                    n=n
                )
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


# =========================
# Primeiro Teste
# =========================

img, label = octmnist[0]

noisy_img, noise_mask = snp(
    img,
    k=200,
    p=50,
    seed=1950
)

noisy_np = noisy_img.squeeze().numpy()
mask_np = noise_mask.squeeze().numpy()

restored_np = awam_filter(
    noisy_np,
    mask_np,
    n=3,
    beta=3
)

# =========================
# Visualização
# =========================

fig, axes = plt.subplots(1, 4, figsize=(16, 4))

axes[0].imshow(img.squeeze(), cmap="gray")
axes[0].set_title("Original")

axes[1].imshow(noisy_np, cmap="gray")
axes[1].set_title("Salt and Pepper")

axes[2].imshow(mask_np, cmap="gray")
axes[2].set_title("Noise Mask")

axes[3].imshow(restored_np, cmap="gray")
axes[3].set_title("AWAM")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig("./MedMNIST/image_restoration/assets/awam_filter_example.png", dpi=300, bbox_inches="tight")
plt.show()