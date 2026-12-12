"""VALMONT — "Do amanhecer ao anoitecer" (18 s, 1080x1920, 30 fps).

Conceito: um VALMONT para cada momento do dia. A protagonista é a LUZ:
  amanhecer (Silver) · manhã, janela (Silver) · tarde, sol (Gold)
  fim de tarde entre folhas (Rosé) · noite com abajur (Black)
  depois os quatro, o preço, a oferta e a assinatura ao anoitecer.

Fidelidade: os relógios são os pixels das fotos originais (flatlay.place).
A iluminação é aplicada como variação de BRILHO neutra no produto (nunca
muda matiz, logotipo, ponteiros ou forma); a cor da luz (fria, quente,
dourada) tinge apenas o tecido em volta.

Uso:
  python3 src/render_momentos.py
  python3 src/render_momentos.py --still 0.4 3 9
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render as base  # noqa: E402
import render_natal as rn  # noqa: E402
import flatlay as fl  # noqa: E402
from render import GOLD, GOLD_HI, GOLD_LO, ROOT, e_out_cubic, e_sine, gold, gradient_fill, lerp, put, seg, text_layer  # noqa: E402

W, H, FPS, DUR = 1080, 1920, 30, 18.0
NFRAMES = int(round(FPS * DUR))
OS = 1.12  # composições maiores que o quadro (folga para a câmera)
BUILD = ROOT / "build"
OUTPUT = ROOT / "output"
INK = (40, 31, 27)
IVORY = (248, 241, 230)

# ------------------------------------------------------------ composições
# nome: (relógios [(modelo, (x, y), diâmetro, ângulo)], direção da sombra, comprimento, macro)
COMPS = {
    "macro": ([("silver", (670, 1190), 800, 4.0)], (1.0, 0.30), 1.4, True),
    "manha": ([("silver", (580, 1080), 700, -3.0)], (0.92, 0.40), 1.5, False),
    "tarde": ([("gold", (560, 1080), 700, 3.0)], (0.20, 1.0), 0.75, False),
    "fim": ([("rose", (560, 1080), 700, -2.0)], (-1.0, 0.28), 2.3, False),
    "noite": ([("black", (560, 1080), 700, 4.0)], (0.15, 0.55), 0.6, False),
    "quatro": ([("silver", (285, 430), 370, -8.0), ("gold", (800, 470), 370, 6.0),
                ("rose", (290, 1490), 370, 5.0), ("black", (795, 1455), 370, -7.0)], (0.62, 0.78), 1.0, False),
    "duo": ([("silver", (290, 540), 440, -4.0), ("rose", (800, 540), 440, 4.0)], (-1.0, 0.30), 2.0, False),
}


def build_comp(key):
    img_p = BUILD / f"mom_{key}.png"
    msk_p = BUILD / f"mom_{key}_mask.png"
    if img_p.exists() and msk_p.exists():
        return np.asarray(Image.open(img_p).convert("RGB")).astype(np.float32), \
            np.asarray(Image.open(msk_p)).astype(np.float32) / 255
    watches, light, slen, macro = COMPS[key]
    w, h = int(W * OS), int(H * OS)
    c = fl.linen(w, h, seed=sum(map(ord, key)))
    mask = np.zeros((h, w), np.float32)
    for name, (x, y), d, a in watches:
        c, mk = fl.place(c, name, (x * OS, y * OS), d * OS, a, light=light, shadow_len=slen, return_mask=True)
        mask = np.maximum(mask, mk)
    if macro:
        x, y = watches[0][1]
        c = fl.depth_of_field(c, (x * OS, y * OS), 560 * OS, 3.0)
    BUILD.mkdir(exist_ok=True)
    Image.fromarray(np.clip(c + 0.5, 0, 255).astype(np.uint8)).save(img_p)
    Image.fromarray((mask * 255).astype(np.uint8)).save(msk_p)
    return c, mask


COMP_IMG: dict = {}
COMP_MASK: dict = {}


def init():
    if COMP_IMG:
        return
    fl.init()
    for k in COMPS:
        c, mk = build_comp(k)
        COMP_IMG[k] = Image.fromarray(np.clip(c + 0.5, 0, 255).astype(np.uint8))
        COMP_MASK[k] = Image.fromarray((mk * 255).astype(np.uint8))


# ------------------------------------------------------------------ luz
GRID = 4  # o campo de luz é calculado a 1/4 da resolução (luz é suave)
GH, GW = H // GRID, W // GRID


def smooth_field(seed, cell, w=1500, h=2500):
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((h // cell + 3, w // cell + 3)).astype(np.float32)
    im = Image.fromarray(g, mode="F").resize((w + 2 * cell, h + 2 * cell), Image.BICUBIC)
    a = np.asarray(im)[cell:cell + h, cell:cell + w]
    return a / (a.std() + 1e-6)


@lru_cache(maxsize=1)
def leaves_field():
    f = smooth_field(4, 70) + 0.55 * smooth_field(9, 28)
    return Image.fromarray(f.astype(np.float32), mode="F")


def sample_leaves(X, Y, dx, dy):
    """Amostra o campo de folhas (coordenadas nominais), deslocado por (dx, dy)."""
    f = leaves_field()
    xi = np.clip((X + dx + 200).astype(np.int32), 0, f.width - 1)
    yi = np.clip((Y + dy + 200).astype(np.int32), 0, f.height - 1)
    return np.asarray(f)[yi, xi]


def sstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def lighting(scene, t, X, Y):
    """Retorna (luz no produto/tecido [H/4 x W/4], tinta RGB do tecido, piso de luz do produto).
    X, Y = coordenadas nominais (quadro 1080x1920) de cada ponto do campo."""
    if scene == "macro":  # amanhecer: penumbra azulada, um feixe de sol entra pela esquerda
        p = sstep((t - 0.05) / 1.3)
        amb = lerp(0.50, 0.80, p)
        cx = lerp(-500, 560, e_out_cubic(seg(t, 0.0, 1.6)))
        beam = sstep(1 - np.abs((X - cx) * 0.85 + (Y - 1100) * 0.35) / 620)
        L = amb + 0.36 * beam * p
        tint = np.array([lerp(0.86, 1.03, p), lerp(0.92, 0.99, p), lerp(1.10, 0.93, p)])
        return L, tint, 0.5
    if scene == "manha":  # luz fria de janela: caixilhos projetados
        sh = 30 * (t - 2.0)
        a = X + 0.30 * Y - sh
        b = Y - 0.12 * X
        win = sstep((a - 40) / 70) * sstep((b - 330) / 70)
        bar_v = 1 - sstep(1 - np.abs(a - 330) / 34) * 0.9
        bar_h = 1 - sstep(1 - np.abs(b - 560) / 30) * 0.9
        lit = win * bar_v * bar_h
        L = 0.70 + 0.36 * lit
        return L, np.array([0.96, 0.99, 1.05]), 0.62
    if scene == "tarde":  # sol quente: borda diagonal de luz direta
        edge = (X * 0.55 + Y * 0.83) - lerp(1600, 1660, (t - 4.0) / 2.0)
        sun = 1 - sstep((edge + 40) / 110)
        L = 0.68 + 0.40 * sun
        return L, np.array([1.06, 1.00, 0.90]), 0.62
    if scene == "fim":  # sol dourado e baixo vindo da direita; folhas suaves só nas bordas
        cx = lerp(600, 540, (t - 6.0) / 2.0)
        beam = sstep(1 - np.abs((X - cx) * 0.80 - (Y - 1080) * 0.42) / 760)
        L = 0.60 + 0.44 * beam
        far = sstep((np.sqrt(((X - 560) / 520) ** 2 + ((Y - 1080) / 900) ** 2) - 0.95) / 0.5)
        sway = 14 * math.sin(2.0 * (t - 6.0))
        lv = sample_leaves(X * 0.6, Y * 0.6, 30 * (t - 6.0) + sway, 0)
        L = L * (1 - 0.16 * sstep((lv - 0.2) / 0.9) * far)
        return L, np.array([1.12, 0.95, 0.82]), 0.6
    if scene == "noite":  # abajur: poça de luz quente no relógio
        r = np.sqrt(((X - 560) / 560) ** 2 + ((Y - 1050) / 760) ** 2)
        pool = np.exp(-(r ** 2) * 2.2)
        L = 0.14 + 0.92 * pool
        return L, np.array([1.12, 0.97, 0.80]), 0.36
    if scene in ("quatro", "preco"):  # dia claro e difuso
        L = 0.94 + 0.10 * (1 - X / W) - 0.05 * (Y / H)
        return L, np.array([1.0, 0.99, 0.97]), 0.7
    if scene == "duo":  # fim de tarde: faixa de sol dourado atravessando os dois relógios
        beam = sstep(1 - np.abs((Y - lerp(560, 600, (t - 14.0) / 2.0)) + 0.18 * (X - 540)) / 820)
        L = 0.66 + 0.36 * beam + 0.06 * (X / W)
        return L, np.array([1.10, 0.97, 0.86]), 0.62
    if scene == "final":  # anoitece sobre os quatro
        p = e_sine(seg(t, 16.0, 16.6))
        pools = np.zeros_like(X)
        for (x, y) in [(285, 430), (800, 470), (290, 1490), (795, 1455)]:
            pools = np.maximum(pools, np.exp(-(((X - x) / 400) ** 2 + ((Y - y) / 500) ** 2) * 1.4))
        night = 0.22 + 0.80 * pools
        L = (1 - p) * (0.94 + 0.10 * (1 - X / W)) + p * night
        tint = (1 - p) * np.array([1.0, 0.99, 0.97]) + p * np.array([1.10, 0.97, 0.82])
        return L, tint, lerp(0.7, 0.74, p)
    raise KeyError(scene)


# -------------------------------------------------------------- roteiro
# (início, fim, cena, composição, zoom (início, fim), centro da câmera)
SHOTS = [
    (0.0, 2.0, "macro", "macro", (1.00, 1.06), (0.50, 0.56)),
    (2.0, 4.0, "manha", "manha", (1.02, 1.07), (0.50, 0.52)),
    (4.0, 6.0, "tarde", "tarde", (1.07, 1.02), (0.50, 0.53)),
    (6.0, 8.0, "fim", "fim", (1.02, 1.07), (0.50, 0.52)),
    (8.0, 10.0, "noite", "noite", (1.03, 1.08), (0.50, 0.53)),
    (10.0, 12.0, "quatro", "quatro", (1.00, 1.03), (0.50, 0.50)),
    (12.0, 14.0, "preco", "quatro", (1.03, 1.06), (0.50, 0.50)),
    (14.0, 16.0, "duo", "duo", (1.00, 1.05), (0.50, 0.50)),
    (16.0, 18.0, "final", "quatro", (1.06, 1.09), (0.50, 0.50)),
]
BLINKS = [2.0, 4.0, 6.0, 8.0, 10.0, 14.0, 16.0]  # "piscar" de luz entre momentos


def shot_at(t):
    for s in SHOTS:
        if s[0] <= t < s[1]:
            return s
    return SHOTS[-1]


def render_base(t):
    a, b, scene, comp, zr, c = shot_at(t)
    p = e_sine((t - a) / (b - a))
    z = lerp(zr[0], zr[1], p)
    img, msk = COMP_IMG[comp], COMP_MASK[comp]
    sw, sh = img.size
    cw, ch = sw / z, sh / z
    cx = min(max(c[0] * sw, cw / 2), sw - cw / 2)
    cy = min(max(c[1] * sh, ch / 2), sh - ch / 2)
    box = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
    frame = np.asarray(img.resize((W, H), Image.LANCZOS, box=box)).astype(np.float32)
    m = np.asarray(msk.resize((W, H), Image.BILINEAR, box=box)).astype(np.float32)[..., None] / 255
    # campo de luz em coordenadas nominais da composição
    gx = (np.arange(GW, dtype=np.float32) + 0.5) / GW
    gy = (np.arange(GH, dtype=np.float32) + 0.5) / GH
    X = (box[0] + gx[None, :] * cw) / OS + 0 * gy[:, None]
    Y = (box[1] + gy[:, None] * ch) / OS + 0 * gx[None, :]
    L, tint, floor = lighting(scene, t, X, Y)
    L = np.asarray(Image.fromarray(L.astype(np.float32), mode="F").resize((W, H), Image.BICUBIC))[..., None]
    Lp = np.clip(L, floor, 1.0)  # produto: só brilho neutro, nunca acima do original
    surf = frame * L * np.asarray(tint, np.float32)
    prod = frame * Lp
    out = m * prod + (1 - m) * surf
    # piscar de luz entre momentos (o tempo passa)
    for tc in BLINKS:
        d = abs(t - tc)
        if d < 0.16:
            out = out * lerp(0.08, 1.0, sstep(d / 0.16))
    return np.clip(out, 0, 255)


# ------------------------------------------------------------ tipografia
def ink_for(scene):
    return IVORY if scene in ("noite", "final") else INK


def timeline(img, t):
    """Linha do dia: o ponto dourado percorre do amanhecer ao anoitecer."""
    if not (1.7 <= t < 10.0):
        return
    a = e_out_cubic(seg(t, 1.7, 2.2)) * (1 - e_sine(seg(t, 9.82, 9.98)))
    scene = shot_at(t)[2]
    col = ink_for(scene)
    d = ImageDraw.Draw(img, "RGBA")
    x0, x1, y = 150, 930, 300
    d.line((x0, y, x1, y), fill=col + (int(110 * a),), width=2)
    for i in range(4):
        xx = x0 + (x1 - x0) * (i + 0.5) / 4
        d.ellipse((xx - 3, y - 3, xx + 3, y + 3), fill=col + (int(150 * a),))
    prog = clamp01((t - 2.0) / 8.0)
    xp = x0 + (x1 - x0) * prog
    d.ellipse((xp - 9, y - 9, xp + 9, y + 9), fill=GOLD + (int(255 * a),))
    put(img, text_layer("amanhecer", "serif_it", 30, col), x0, y + 42, a * 0.85, align="left")
    lay = text_layer("anoitecer", "serif_it", 30, col)
    bb = lay[0].getchannel("A").getbbox()
    put(img, lay, x1 - (bb[2] - bb[0]), y + 42, a * 0.85, align="left")


def clamp01(x):
    return 0.0 if x < 0 else 1.0 if x > 1 else x


LABELS = {"manha": ("MANHÃ", "Silver"), "tarde": ("TARDE", "Gold"),
          "fim": ("FIM DE TARDE", "Rosé"), "noite": ("NOITE", "Black")}


def overlays(img, t):
    a, b, scene, comp, _z, _c = shot_at(t)
    # gancho
    if t < 2.0:
        for i, (txt, t0) in enumerate([("Do", 0.45), ("amanhecer", 0.55), ("ao anoitecer.", 0.75)]):
            al = e_out_cubic(seg(t, t0, t0 + 0.45)) * (1 - e_sine(seg(t, 1.82, 1.96)))
            put(img, text_layer(txt, "serif_it", 60, INK), 70, 430 + i * 70 + 14 * (1 - al), al, align="left")
    timeline(img, t)
    if scene in LABELS:
        mom, name = LABELS[scene]
        col = ink_for(scene)
        a1 = e_out_cubic(seg(t, a + 0.18, a + 0.5)) * (1 - e_sine(seg(t, b - 0.14, b - 0.02)))
        a2 = e_out_cubic(seg(t, a + 0.28, a + 0.62)) * (1 - e_sine(seg(t, b - 0.14, b - 0.02)))
        put(img, text_layer(mom, "sans_m", 24, col, 8.0), 72, 420 + 10 * (1 - a1), a1, align="left")
        put(img, text_layer(name, "serif_it", 116, col), 64, 528 + 16 * (1 - a2), a2, align="left")
    if scene == "quatro":
        al = e_out_cubic(seg(t, 10.2, 10.65)) * (1 - e_sine(seg(t, 11.84, 11.98)))
        put(img, text_layer("Um para cada", "serif_it", 84, INK), 540, 975 + 14 * (1 - al), al)
        put(img, text_layer("momento.", "serif_it", 84, INK), 540, 1068 + 14 * (1 - al), al)
    if scene == "preco":
        a1 = e_out_cubic(seg(t, 12.1, 12.45)) * (1 - e_sine(seg(t, 13.84, 13.98)))
        a2 = e_out_cubic(seg(t, 12.2, 12.6)) * (1 - e_sine(seg(t, 13.84, 13.98)))
        put(img, text_layer("COLEÇÃO GÊNESE", "sans_m", 26, INK, 9.0), 540, 935 + 8 * (1 - a1), a1)
        rs = text_layer("R$", "serif", 70, INK)
        val = text_layer("180,00", "serif", 168, INK)
        cada = text_layer("cada", "serif_it", 54, INK)
        bbs = [l[0].getchannel("A").getbbox() for l in (rs, val, cada)]
        ws = [bb[2] - bb[0] for bb in bbs]
        left = 540 - (ws[0] + 16 + ws[1] + 20 + ws[2]) / 2
        y = 1086 + 10 * (1 - a2)
        put(img, rs, left, y, a2, align="left")
        put(img, val, left + ws[0] + 16, y, a2, align="left")
        put(img, cada, left + ws[0] + 16 + ws[1] + 20, y, a2, align="left")
    if scene == "duo":
        out = 1 - e_sine(seg(t, 15.84, 15.98))
        a1 = e_out_cubic(seg(t, 14.15, 14.5)) * out
        put(img, text_layer("Leve 2 ou mais", "serif_it", 70, INK), 540, 1085 + 10 * (1 - a1), a1)
        a2 = seg(t, 14.35, 14.7)
        if a2 > 0:
            g = e_out_cubic(a2) * out
            pc = text_layer("10% OFF", "serif", 170, INK)
            put(img, pc, 540, 1232, g, scale=lerp(1.18, 1.0, e_out_cubic(a2)))
            ul = e_out_cubic(seg(t, 14.6, 14.95)) * out
            if ul > 0:
                d = ImageDraw.Draw(img)
                d.rectangle((540 - 150 * ul, 1252, 540 + 150 * ul, 1255), fill=GOLD)
    if scene == "final":
        la = e_out_cubic(seg(t, 16.3, 16.75))
        if la > 0:
            logo = logo_img(380)
            al = logo.getchannel("A").point(lambda v, o=la: int(v * o + 0.5))
            img.paste(logo.convert("RGB"), (540 - logo.width // 2, int(905 - logo.height / 2)), al)
        ta = e_out_cubic(seg(t, 16.55, 16.95))
        put(img, text_layer("A simplicidade é a base da elegância.", "serif_it", 50, IVORY), 540, 1035 + 10 * (1 - ta), ta)
        ba = e_out_cubic(seg(t, 16.75, 17.15))
        if ba > 0:
            d = ImageDraw.Draw(img, "RGBA")
            bw, bh, cy = 420, 84, 1125 + 10 * (1 - ba)
            d.rounded_rectangle((540 - bw / 2, cy - bh / 2, 540 + bw / 2, cy + bh / 2), radius=bh / 2,
                                outline=IVORY + (int(235 * ba),), width=2)
            lay = text_layer("COMPRE AGORA", "sans_m", 26, IVORY, 5.0)
            bb = lay[0].getchannel("A").getbbox()
            put(img, lay, 540, cy + (bb[3] - bb[1]) / 2, ba)


@lru_cache(maxsize=2)
def logo_img(width):
    lh = int(base.LOGO_MASK.height * width / base.LOGO_MASK.width)
    m = base.LOGO_MASK.resize((width, lh), Image.LANCZOS)
    logo = Image.new("RGBA", (width, lh), GOLD + (0,))
    logo.putalpha(m)
    return gradient_fill(logo, GOLD_HI, GOLD_LO, mid=GOLD)


def render_frame(i):
    init()
    t = i / FPS
    img = Image.fromarray((render_base(t) + 0.5).astype(np.uint8))
    overlays(img, t)
    return np.asarray(img, np.uint8).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--still", nargs="*", type=float)
    ap.add_argument("--out", default=str(OUTPUT / "valmont-momentos-18s-1080x1920.mp4"))
    ap.add_argument("--audio", default=str(BUILD / "trilha_momentos.wav"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    init()
    if args.still is not None:
        for ts in args.still:
            arr = np.frombuffer(render_frame(int(round(ts * FPS))), np.uint8).reshape(H, W, 3)
            pth = BUILD / f"mom_{ts:05.2f}.png"
            Image.fromarray(arr).save(pth)
            print(pth)
        return
    gain = rn.loudness_gain(args.audio)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", args.audio, "-map", "0:v", "-map", "1:a",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-profile:v", "high", "-level", "4.2",
        "-x264-params", "keyint=30:min-keyint=1",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-af", f"volume={gain:.2f}dB,afade=t=out:st=17.3:d=0.7",
        "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
        "-t", f"{DUR}", "-movflags", "+faststart", args.out,
    ]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(args.workers, initializer=init) as pool:
        for k, buf in enumerate(pool.imap(render_frame, range(NFRAMES), chunksize=4)):
            proc.stdin.write(buf)
            if k % 60 == 0:
                print(f"  quadro {k}/{NFRAMES}", file=sys.stderr, flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg falhou")
    print("vídeo:", args.out)


if __name__ == "__main__":
    main()
