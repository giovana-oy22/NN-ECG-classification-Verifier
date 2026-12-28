import os
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt

from medmnist import PneumoniaMNIST
from torchvision import transforms
from skimage.metrics import structural_similarity

from correction_filter import snp, awam_filter

# =====================================================
# CONFIGURAÇÕES
# =====================================================

K = 400
P = 50
BASE_SEED = 1950

OUTPUT_DIR = "resultados_awam"
NUM_EXEMPLOS = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================================
# MÉTRICAS
# =====================================================

def calcular_mse(original, reconstruida):
    return np.mean((original - reconstruida) ** 2)


def calcular_psnr(original, reconstruida):
    mse = calcular_mse(original, reconstruida)

    if mse == 0:
        return float("inf")

    max_pixel = 1.0

    return 10 * np.log10((max_pixel ** 2) / mse)

def calcular_ssim(original, reconstruida):
    return structural_similarity(
        original,
        reconstruida,
        data_range=1.0
    )

def avaliar_imagem(original, reconstruida):
    original = np.asarray(original, dtype=np.float32)
    reconstruida = np.asarray(reconstruida, dtype=np.float32)

    original = np.clip(original, 0, 1)
    reconstruida = np.clip(reconstruida, 0, 1)

    return {
        "MSE": calcular_mse(original, reconstruida),
        "PSNR": calcular_psnr(original, reconstruida),
        "SSIM": calcular_ssim(original, reconstruida)
    }

# =====================================================
# VISUALIZAÇÃO
# =====================================================

def salvar_comparacao(original, degradada, filtrada, indice):

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))

    imagens = [
        (original, "Original"),
        (degradada, "Degradada (SnP)"),
        (filtrada, "Filtrada (AWAM)")
    ]

    for ax, (imagem, titulo) in zip(axes, imagens):
        ax.imshow(imagem, cmap="gray", vmin=0, vmax=1)
        ax.set_title(titulo)
        ax.axis("off")

    plt.tight_layout()

    caminho = os.path.join(
        OUTPUT_DIR,
        f"comparacao_{indice}.png"
    )

    plt.savefig(caminho, dpi=150)
    plt.close(fig)


# =====================================================
# EXECUÇÃO
# =====================================================

def main():

    print("Carregando PneumoniaMNIST...")

    dataset = PneumoniaMNIST(
        split="test",
        transform=transforms.ToTensor(),
        download=True
    )

    resultados = []

    print(f"Total de imagens: {len(dataset)}")
    print("Iniciando avaliação...\n")

    for indice in range(len(dataset)):

        # Imagem original
        imagem_original, label = dataset[indice]

        original_np = (
            imagem_original.squeeze().numpy().astype(np.float32)
        )

        # Aplicação do SnP
        seed = BASE_SEED + indice

        imagem_degradada, mascara = snp(
            imagem_original,
            K,
            P,
            seed
        )
        degradada_np = (
            imagem_degradada.squeeze().numpy().astype(np.float32)
        )

        # Aplicação do filtro AWAM
        imagem_filtrada = awam_filter(
            imagem_degradada,
            mascara
        )

        filtrada_np = np.asarray(
            imagem_filtrada,
            dtype=np.float32
        ).squeeze()

        filtrada_np = np.clip(filtrada_np, 0, 1)

        # Avaliação das imagens
        metricas_degradada = avaliar_imagem(
            original_np,
            degradada_np
        )

        metricas_filtrada = avaliar_imagem(
            original_np,
            filtrada_np
        )
        resultados.append({
            "imagem": indice,
            "label": int(np.asarray(label).squeeze()),

            "MSE_degradada": metricas_degradada["MSE"],
            "PSNR_degradada": metricas_degradada["PSNR"],
            "SSIM_degradada": metricas_degradada["SSIM"],

            "MSE_filtrada": metricas_filtrada["MSE"],
            "PSNR_filtrada": metricas_filtrada["PSNR"],
            "SSIM_filtrada": metricas_filtrada["SSIM"]
        })

        # Salvar comparações visuais
        if indice < NUM_EXEMPLOS:
            salvar_comparacao(
                original_np,
                degradada_np,
                filtrada_np,
                indice
            )

        if (indice + 1) % 100 == 0:
            print(f"Avaliadas {indice + 1}/{len(dataset)} imagens")

    # =================================================
    # SALVAR RESULTADOS
    # =================================================

    caminho_csv = os.path.join(
        OUTPUT_DIR,
        "metricas_individuais.csv"
    )

    with open(caminho_csv, "w", newline="") as arquivo:

        writer = csv.DictWriter(
            arquivo,
            fieldnames=resultados[0].keys()
        )

        writer.writeheader()
        writer.writerows(resultados)

    # =================================================
    # RESUMO ESTATÍSTICO
    # =================================================

    metricas = [
        "MSE",
        "PSNR",
        "SSIM"
    ]

    caminho_resumo = os.path.join(
        OUTPUT_DIR,
        "resumo_metricas.txt"
    )

    with open(caminho_resumo, "w") as arquivo:

        arquivo.write("RESULTADOS DA AVALIAÇÃO DO AWAM\n")
        arquivo.write("=" * 45 + "\n\n")

        for metrica in metricas:

            degradada = np.array([
                r[f"{metrica}_degradada"]
                for r in resultados
            ])

            filtrada = np.array([
                r[f"{metrica}_filtrada"]
                for r in resultados
            ])

            arquivo.write(f"{metrica}\n")

            arquivo.write(
                f"Degradada: média = {np.mean(degradada):.6f} | "
                f"desvio = {np.std(degradada):.6f}\n"
            )

            arquivo.write(
                f"Filtrada:  média = {np.mean(filtrada):.6f} | "
                f"desvio = {np.std(filtrada):.6f}\n\n"
            )

    # =================================================
    # RESULTADOS NO TERMINAL
    # =================================================

    print("\nAVALIAÇÃO FINALIZADA!")
    print(f"\nArquivos salvos em: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()