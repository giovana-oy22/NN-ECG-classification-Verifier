import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view


def min_filter(image, window_size=5):
    """
    Erosão: calcula o mínimo local.
    Preenchimento neutro nas bordas: 255.
    """

    pad = window_size // 2

    padded = np.pad(
        image,
        pad,
        mode='constant',
        constant_values=255
    )

    windows = sliding_window_view(
        padded,
        (window_size, window_size)
    )

    return np.min(windows, axis=(-2, -1))


def max_filter(image, window_size=5):
    """
    Dilatação: calcula o máximo local.
    Preenchimento neutro nas bordas: 0.
    """

    pad = window_size // 2

    padded = np.pad(
        image,
        pad,
        mode='constant',
        constant_values=0
    )

    windows = sliding_window_view(
        padded,
        (window_size, window_size)
    )

    return np.max(windows, axis=(-2, -1))


def opening(image, window_size=5):
    """
    Abertura = dilatação(erosão(image))
    """

    eroded = min_filter(image, window_size)
    opened = max_filter(eroded, window_size)

    return opened


def closing(image, window_size=5):
    """
    Fechamento = erosão(dilatação(image))
    """

    dilated = max_filter(image, window_size)
    closed = min_filter(dilated, window_size)

    return closed


def fuzzy_detector(image_tensor, window_size=5, threshold=10):
    """
    Retorna as imagens intermediárias e a máscara de detecção.
    """

    # Converter imagem de [0,1] para [0,255]
    image = (
        image_tensor.detach()
        .cpu()
        .squeeze()
        .numpy()
        .astype(np.float32) * 255.0
    )

    # Erosão e dilatação
    eroded = min_filter(image, window_size)
    dilated = max_filter(image, window_size)

    # Abertura e fechamento
    opened = opening(image, window_size)
    closed = closing(image, window_size)

    # Fechamento da abertura
    closing_opening = closing(opened, window_size)

    # Abertura do fechamento
    opening_closing = opening(closed, window_size)

    # Calculo de d(i,j)
    d = (
        closing_opening / 2
        + opening_closing / 2
        - image
    )

    # Extremos locais da imagem original
    local_min = min_filter(image, window_size)
    local_max = max_filter(image, window_size)

    is_min = np.isclose(image, local_min)
    is_max = np.isclose(image, local_max)

    # Regra de detecção 
    noise_mask = (
        (is_min | is_max)
        & (np.abs(d) >= threshold)
    )

    noise_mask = noise_mask.astype(np.uint8)

    return {
        "original": image,
        "erosion": eroded,
        "dilation": dilated,
        "opening": opened,
        "closing": closed,
        "closing_opening": closing_opening,
        "opening_closing": opening_closing,
        "d": d,
        "mask": noise_mask
    }