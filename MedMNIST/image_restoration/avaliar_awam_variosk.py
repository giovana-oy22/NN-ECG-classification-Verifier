import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from medmnist import PneumoniaMNIST
from torchvision import transforms
from skimage.metrics import structural_similarity

from correction_filter import snp, awam_filter


# CONFIGURAÇÕES
K_VALUES = [200, 300, 400, 500, 600, 700]
P = 50
BASE_SEED = 1950

# Dataset
dataset = PneumoniaMNIST(
    split="test",
    transform=transforms.ToTensor(),
    download=True
)

resultados = []

print("Iniciando avaliação do AWAM...\n")

for K in K_VALUES:

    print(f"Testando K = {K}...")

    mse_degradada = []
    mse_filtrada = []

    psnr_degradada = []
    psnr_filtrada = []

    ssim_degradada = []
    ssim_filtrada = []

    for indice in range(len(dataset)):

        imagem, _ = dataset[indice]

        # Imagem original
        original = imagem.squeeze().numpy().copy()

        # Aplicação do ruído
        seed = BASE_SEED + indice
        degradada, mascara = snp(
            imagem.clone(), K, P, seed
        )

        degradada = degradada.squeeze().numpy()

        # Filtragem AWAM
        filtrada = awam_filter(degradada, mascara)

        filtrada = np.asarray(filtrada).squeeze()
        filtrada = np.clip(filtrada, 0, 1)

        # MSE
        mse_degradada.append(
            np.mean((original - degradada) ** 2)
        )

        mse_filtrada.append(
            np.mean((original - filtrada) ** 2)
        )

        # PSNR
        psnr_degradada.append(
            10 * np.log10(1 / mse_degradada[-1])
        )

        psnr_filtrada.append(
            10 * np.log10(1 / mse_filtrada[-1])
        )

        # SSIM
        ssim_degradada.append(
            structural_similarity(
                original, degradada, data_range=1.0
            )
        )

        ssim_filtrada.append(
            structural_similarity(
                original, filtrada, data_range=1.0
            )
        )

    # Médias
    resultados.append({
        "K": K,
        "MSE degradada": np.mean(mse_degradada),
        "MSE filtrada": np.mean(mse_filtrada),
        "PSNR degradada": np.mean(psnr_degradada),
        "PSNR filtrada": np.mean(psnr_filtrada),
        "SSIM degradada": np.mean(ssim_degradada),
        "SSIM filtrada": np.mean(ssim_filtrada)
    })

    print(f"K = {K} concluído!\n")


# Tabela de resultados
df = pd.DataFrame(resultados)

print("\nRESULTADOS:")
print(df.to_string(index=False))

df.to_csv("resultados_varios_k.csv", index=False)


# GRÁFICOS
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

# MSE
axes[0].plot(
    df["K"], df["MSE degradada"],
    marker="o", label="Degradada"
)
axes[0].plot(
    df["K"], df["MSE filtrada"],
    marker="o", label="Filtrada"
)
axes[0].set_title("MSE")
axes[0].set_xlabel("K")
axes[0].set_ylabel("Erro")
axes[0].legend()
axes[0].grid(True)

# PSNR
axes[1].plot(
    df["K"], df["PSNR degradada"],
    marker="o", label="Degradada"
)
axes[1].plot(
    df["K"], df["PSNR filtrada"],
    marker="o", label="Filtrada"
)
axes[1].set_title("PSNR")
axes[1].set_xlabel("K")
axes[1].set_ylabel("PSNR (dB)")
axes[1].legend()
axes[1].grid(True)

# SSIM
axes[2].plot(
    df["K"], df["SSIM degradada"],
    marker="o", label="Degradada"
)
axes[2].plot(
    df["K"], df["SSIM filtrada"],
    marker="o", label="Filtrada"
)
axes[2].set_title("SSIM")
axes[2].set_xlabel("K")
axes[2].set_ylabel("Similaridade estrutural")
axes[2].legend()
axes[2].grid(True)

plt.suptitle("Avaliação do AWAM para diferentes níveis de ruído")
plt.tight_layout()

plt.savefig("grafico_awam_varios_k.png", dpi=300)
plt.show()