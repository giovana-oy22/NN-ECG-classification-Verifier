import torch
import matplotlib.pyplot as plt
from torchvision import transforms
from medmnist import PneumoniaMNIST
import numpy as np
import os
from fuzzy_detector import fuzzy_detector

transform = transforms.Compose([transforms.ToTensor()])

pneumonia = PneumoniaMNIST(split='test', download=True, transform=transform)
script_dir = os.path.dirname(os.path.abspath(__file__))
assets_dir = os.path.join(script_dir, "assets")
os.makedirs(assets_dir, exist_ok=True)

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


# Pega um exemplo do conjunto de teste e cria uma versão com ruído
original_img, label = pneumonia[1]
label = int(np.asarray(label).item())
class_names = {0: "Normal", 1: "Pneumonia"}
label_name = class_names[label]
noisy_img, noise_mask = snp(original_img, k=200, p=50, seed=1950)


# Pega imagem perturbada e passa por detector
## Detector Fuzzy
fuzzy_detector_result = fuzzy_detector(noisy_img)
gt = noise_mask.squeeze().numpy().astype(bool)
pred = fuzzy_detector_result["mask"].astype(bool)

TP = np.sum(gt & pred)
FP = np.sum(~gt & pred)
FN = np.sum(gt & ~pred)
TN = np.sum(~gt & ~pred)

precision = TP / (TP + FP) if TP + FP > 0 else 0
recall = TP / (TP + FN) if TP + FN > 0 else 0

print("RESULTADOS DO DETECTOR FUZZY")
print("============================")
print(f"Pixels realmente ruidosos: {np.sum(gt)}")
print(f"Pixels identificados:      {np.sum(pred)}")
print(f"Verdadeiros positivos:     {TP}")
print(f"Falsos positivos:          {FP}")
print(f"Falsos negativos:           {FN}")
print(f"Verdadeiros negativos:     {TN}")

print(f"\nPrecision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")


# Resultado da lógica do detector fuzzy
fig, axes = plt.subplots(2, 3, figsize=(12, 6))
axes = axes.flatten()

images = [
    (fuzzy_detector_result["erosion"], "Erosão", "gray"),
    (fuzzy_detector_result["dilation"], "Dilatação", "gray"),
    (fuzzy_detector_result["opening"], "Abertura", "gray"),
    (fuzzy_detector_result["closing"], "Fechamento", "gray"),
    (fuzzy_detector_result["d"], "Mapa d(i,j)", "coolwarm"),
    (fuzzy_detector_result["mask"], "Detector Fuzzy", "gray")
]

for ax, (image, title, cmap) in zip(axes, images):
    ax.imshow(image, cmap=cmap)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.axis('off')


plt.suptitle(
    f"Operações morfológicas - {label_name}",
    fontsize=16,
    fontweight='bold'
)

plt.tight_layout()
output_path = os.path.join(assets_dir, "fuzzy_morphology_1.png")
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"Imagem salva em: {output_path}")



# Plot geral
fig, axes = plt.subplots(1, 4, figsize=(12, 4))
axes = axes.flatten()

images = [
    (original_img.squeeze().numpy(), "Original", "gray"),
    (noisy_img.squeeze().numpy(), "Com ruído Salt & Pepper", "gray"),
    (noise_mask.squeeze().numpy(), "Ground Truth", "gray"),
    (fuzzy_detector_result["mask"], "Detector Fuzzy", "gray")
]

for ax, (image, title, cmap) in zip(axes, images):
    ax.imshow(image, cmap=cmap, vmin=0, vmax=1)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.axis('off')

plt.tight_layout()
output_path = os.path.join(assets_dir, "image_SnP_1.png")
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"Imagem salva em: {output_path}")