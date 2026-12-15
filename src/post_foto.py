"""Foto de produto para post (1080x1350, 4:5): um relógio VALMONT sobre linho
bege, com luz dourada de fim de tarde entrando pela janela.

O relógio é sempre o pixel da foto original (flatlay.place), apenas escalado
e girado no plano da mesa. A luz altera só o brilho neutro do produto (nunca
acima do original); a cor quente da luz tinge apenas o tecido.

Uso:
  python3 src/post_foto.py                 # Gold (padrão)
  python3 src/post_foto.py --modelo black
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flatlay as fl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
W, H = 1080, 1350


def sstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def luz_janela(cx, cy):
    """Luz dourada baixa vinda da direita, com a sombra suave do caixilho
    da janela atravessando a parte de baixo do quadro."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # feixe largo, inclinado, centrado no relógio
    beam = sstep(1 - np.abs((xx - cx) * 0.78 - (yy - cy) * 0.45) / 720)
    L = 0.56 + 0.50 * beam
    # caixilhos (sombra projetada, bem suave) — passam longe do mostrador
    a = xx * 0.45 + yy * 0.89
    bar = sstep(1 - np.abs(a - 1330) / 70)
    L = L * (1 - 0.20 * bar)
    # queda de luz para os cantos (como numa sala real)
    d = np.sqrt(((xx - cx) / (W * 0.9)) ** 2 + ((yy - cy) / (H * 0.9)) ** 2)
    L = L * (1 - 0.18 * sstep(d - 0.25))
    return L


MODELOS = {
    # modelo: (centro, diâmetro da caixa, ângulo)
    "gold": ((545, 680), 530, -20.0),
    "silver": ((545, 680), 530, -20.0),
    "rose": ((545, 680), 530, -20.0),
    "black": ((545, 680), 530, -20.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="gold", choices=list(MODELOS))
    args = ap.parse_args()
    fl.init()
    (cx, cy), diam, ang = MODELOS[args.modelo]

    canvas = fl.linen(W, H, seed=77, base_col=(214, 199, 176))
    comp, mask = fl.place(canvas, args.modelo, (cx, cy), diam, ang,
                          light=(-1.0, 0.35), shadow_len=2.2, return_mask=True, geo_edge=True)
    L = luz_janela(cx, cy)[..., None]
    m = mask[..., None]
    tint = np.array([1.12, 0.96, 0.83], np.float32)
    produto = comp * np.clip(L, 0.72, 1.0)   # só brilho neutro
    tecido = comp * L * tint                  # a cor da luz fica no tecido
    out = m * produto + (1 - m) * tecido

    # profundidade de campo: mostrador e logotipo nítidos, bordas suaves
    out = fl.depth_of_field(out, (cx, cy), 520, 2.6)
    # grão fotográfico leve só no tecido
    rng = np.random.default_rng(5)
    out = out + (1 - m) * rng.normal(0, 1.6, (H, W, 1)).astype(np.float32)

    dest = ROOT / f"output/post-{args.modelo}-1080x1350.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8)).save(dest, quality=95, subsampling=0)
    print("foto:", dest)


if __name__ == "__main__":
    main()
