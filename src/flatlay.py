"""Composição fotográfica dos relógios sobre superfícies reais (vista de cima).

Funções genéricas (qualquer tamanho de quadro) usadas pela campanha:
  - stone(w, h)     superfície de pedra/reboco claro com luz de janela
  - matte_black(w,h) fundo preto fosco com luz suave
  - place(...)      coloca um relógio (pixels da foto original, escalado e
                    girado só no plano) com sombra de contato, sombra original
                    transferida e bordas descontaminadas do cinza do estúdio.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render as base  # noqa: E402
import render_natal as rn  # noqa: E402

LIGHT = np.array([0.62, 0.78])  # sombra cai para baixo/direita (luz do alto à esquerda)


def init():
    rn.init_assets()


def smooth_noise(rng, h, w, cell, amp):
    gh, gw = max(2, h // cell + 3), max(2, w // cell + 3)
    g = rng.standard_normal((gh, gw)).astype(np.float32)
    im = Image.fromarray(g, mode="F").resize((w + 2 * cell, h + 2 * cell), Image.BICUBIC)
    a = np.asarray(im)[cell:cell + h, cell:cell + w]
    return a / (a.std() + 1e-6) * amp


def stone(w, h, seed=7, base_col=(233, 225, 213), ss=2):
    rng = np.random.default_rng(seed)
    H2, W2 = h * ss, w * ss
    lum = 1.0 + smooth_noise(rng, H2, W2, 520, 0.010) + smooth_noise(rng, H2, W2, 140, 0.006)
    lum = lum + smooth_noise(rng, H2, W2, 14, 0.006) + smooth_noise(rng, H2, W2, 4, 0.006)
    lum = lum + rng.normal(0, 0.010, (H2, W2)).astype(np.float32)
    yy, xx = np.mgrid[0:H2, 0:W2].astype(np.float32)
    xn, yn = xx / W2, yy / H2
    fall = 1.045 - 0.10 * (0.55 * xn + 0.45 * yn) - 0.05 * ((xn - 0.3) ** 2 + (yn - 0.25) ** 2)
    arr = np.array(base_col, np.float32) * (lum * fall)[..., None]
    warm = smooth_noise(rng, H2, W2, 300, 1.0)[..., None]
    arr = arr + warm * np.array((2.0, 0.5, -2.0), np.float32)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((w, h), Image.LANCZOS)
    return np.asarray(img).astype(np.float32)


def linen(w, h, seed=5, base_col=(214, 199, 176), pitch=5.0, ss=2):
    """Linho bege em trama simples: fios irregulares (slubs), sombreamento
    cilíndrico de cada fio e dobras suaves do tecido sob luz de janela."""
    rng = np.random.default_rng(seed)
    H2, W2 = h * ss, w * ss
    p = pitch * ss
    yy, xx = np.mgrid[0:H2, 0:W2].astype(np.float32)
    # leve ondulação dos fios (tecido nunca é perfeitamente reto)
    wx = xx + smooth_noise(rng, H2, W2, 90 * ss, 1.6 * ss)
    wy = yy + smooth_noise(rng, H2, W2, 90 * ss, 1.6 * ss)
    iu, iv = wx / p, wy / p
    fu, fv = iu - np.floor(iu), iv - np.floor(iv)
    ku, kv = np.floor(iu).astype(np.int64), np.floor(iv).astype(np.int64)
    # brilho e espessura por fio, variando ao longo do comprimento (slubs)
    nu = int(ku.max() - ku.min() + 3)
    nv = int(kv.max() - kv.min() + 3)
    warp_b = rng.normal(0, 1, nu).astype(np.float32)
    weft_b = rng.normal(0, 1, nv).astype(np.float32)
    slub_u = smooth_noise(rng, H2, W2, 26 * ss, 1.0)
    slub_v = smooth_noise(rng, H2, W2, 26 * ss, 1.0)
    bu = warp_b[ku - ku.min()] * 0.04 + np.maximum(slub_u - 1.0, 0) * 0.16
    bv = weft_b[kv - kv.min()] * 0.04 + np.maximum(slub_v - 1.0, 0) * 0.16
    over = ((ku + kv) % 2 == 0)
    prof_u = np.clip(np.cos((fu - 0.5) * np.pi), 0, 1) ** 0.8  # seção do fio vertical
    prof_v = np.clip(np.cos((fv - 0.5) * np.pi), 0, 1) ** 0.8  # seção do fio horizontal
    top = np.where(over, prof_u * (1 + bu), prof_v * (1 + bv))
    under = np.where(over, prof_v * (1 + bv), prof_u * (1 + bu)) * 0.72
    weave = np.maximum(top, under)
    lum = 0.76 + 0.28 * weave
    # dobras suaves do tecido (luz rasante vinda do alto à esquerda)
    fold = smooth_noise(rng, H2, W2, 240 * ss, 1.0)
    gy, gx = np.gradient(fold)
    lum = lum * (1 + np.clip((-gx * 0.62 - gy * 0.78) * 5.0 * ss, -0.05, 0.05)) + smooth_noise(rng, H2, W2, 400 * ss, 0.015)
    xn, yn = xx / W2, yy / H2
    lum = lum * (1.04 - 0.09 * (0.55 * xn + 0.45 * yn))
    lum = lum + rng.normal(0, 0.012, (H2, W2)).astype(np.float32)
    col = np.array(base_col, np.float32) * lum[..., None]
    col = col + smooth_noise(rng, H2, W2, 160 * ss, 1.0)[..., None] * np.array((2.0, 1.0, -1.5), np.float32)
    img = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).resize((w, h), Image.LANCZOS)
    return np.asarray(img).astype(np.float32)


def depth_of_field(arr, center, radius_sharp, max_blur=3.0):
    """Profundidade de campo de lente macro: nítido no mostrador, desfoque
    suave e crescente nas bordas do quadro (não altera forma nem cor)."""
    img = Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8))
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - center[0]) ** 2 + (yy - center[1]) ** 2)
    k = np.clip((d - radius_sharp) / (0.9 * max(h, w) - radius_sharp), 0, 1)
    out = arr.copy()
    levels = [max_blur * f for f in (0.33, 0.66, 1.0)]
    prev = arr
    prev_lv = 0.0
    for lv in levels:
        b = np.asarray(img.filter(ImageFilter.GaussianBlur(lv))).astype(np.float32)
        lo, hi = prev_lv / max_blur, lv / max_blur
        wgt = np.clip((k - lo) / (hi - lo), 0, 1)[..., None]
        out = np.where(k[..., None] > lo, prev * (1 - wgt) + b * wgt, out)
        prev, prev_lv = b, lv
    return out


def matte_black(w, h, seed=3, spot=(0.5, 0.33)):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx / w - spot[0]) / 0.75) ** 2 + ((yy / h - spot[1]) / 0.55) ** 2)
    light = 1.0 - 0.55 * np.clip(d, 0, 1.4) / 1.4
    lum = light * (1 + smooth_noise(rng, h, w, 260, 0.04) + rng.normal(0, 0.035, (h, w)).astype(np.float32))
    col = np.array((30, 29, 28), np.float32)
    return col * lum[..., None]


def strap_end_rows(name):
    ph = base.PHOTOS[name]
    P = base.PAD
    w0, h0 = ph.im.width - 2 * P, ph.im.height - 2 * P
    a = np.asarray(ph.im.crop((P, P, P + w0, P + h0)).convert("L")).astype(np.float32)
    g = np.abs(np.diff(a, axis=1))[:-1, :] + np.abs(np.diff(a, axis=0))[:, :-1]
    cx = int(ph.C[0])
    band = g[:, cx - 90:cx + 90].mean(axis=1)
    strap_level = np.median(band[int(ph.C[1] + 1.4 * ph.R):int(ph.C[1] + 1.8 * ph.R)])
    lower = np.arange(int(ph.C[1] + 1.4 * ph.R), len(band))
    y_bot = int(lower[band[lower] > 0.35 * strap_level].max()) + 2
    upper = np.arange(0, int(ph.C[1] - 1.4 * ph.R))
    y_top = int(upper[band[upper] > 0.35 * strap_level].min()) - 2
    return y_top, y_bot


_MASKS = {}


def post_mask(name):
    if name in _MASKS:
        return _MASKS[name]
    P = base.PAD
    y_top, y_bot = strap_end_rows(name)
    m = np.asarray(rn.SIL[name]).astype(np.float32)
    yy = np.arange(m.shape[0], dtype=np.float32)[:, None] - P
    keep = np.clip(np.minimum(yy - y_top, y_bot - yy) + 1.0, 0, 1)
    # Importante: nenhum "vão" interno é recortado. Reflexos brancos do metal
    # têm a mesma cor do fundo de estúdio; recortá-los alteraria o produto.
    _MASKS[name] = Image.fromarray(np.clip(m * keep, 0, 255).astype(np.uint8))
    return _MASKS[name]


_ELLIPSES = {}


def case_ellipse(name):
    """Ajusta uma elipse ao contorno da caixa (amostragem subpixel da máscara,
    longe das alças e da coroa). Retorna (coef. da cônica, centro), em px da foto."""
    if name in _ELLIPSES:
        return _ELLIPSES[name]
    ph = base.PHOTOS[name]
    P = base.PAD
    m = np.asarray(rn.SIL[name]).astype(np.float32) / 255
    cx, cy = ph.C[0] + P, ph.C[1] + P
    pts = []
    for a in np.arange(0, 360, 0.5):
        if _in_sector(a):
            continue
        th = math.radians(a)
        rs = np.arange(ph.R * 0.85, ph.R * 1.15, 0.25)
        xs, ys = cx + rs * math.cos(th), cy + rs * math.sin(th)
        x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
        fx, fy = xs - x0, ys - y0
        v = (m[y0, x0] * (1 - fx) * (1 - fy) + m[y0, x0 + 1] * fx * (1 - fy)
             + m[y0 + 1, x0] * (1 - fx) * fy + m[y0 + 1, x0 + 1] * fx * fy)
        idx = np.where(v > 0.5)[0]
        if len(idx) == 0 or idx.max() + 1 >= len(rs):
            continue
        i = idx.max()
        r = rs[i] + (v[i] - 0.5) / (v[i] - v[i + 1] + 1e-6) * (rs[i + 1] - rs[i])
        pts.append((cx + r * math.cos(th) - P, cy + r * math.sin(th) - P))
    pts = np.array(pts)
    x, y = pts[:, 0], pts[:, 1]
    D = np.c_[x * x, x * y, y * y, x, y, np.ones_like(x)]
    coef = np.linalg.svd(D)[2][-1]
    A, B, C, Dd, E, F = coef
    ctr = np.linalg.solve(np.array([[2 * A, B], [B, 2 * C]]), [-Dd, -E])
    if A * ctr[0] ** 2 + B * ctr[0] * ctr[1] + C * ctr[1] ** 2 + Dd * ctr[0] + E * ctr[1] + F > 0:
        coef = -coef  # negativo por dentro
    _ELLIPSES[name] = (coef, ctr)
    return _ELLIPSES[name]


def _in_sector(a):
    """Ângulos (graus, y para baixo) ocupados pelas alças e pela coroa."""
    a = a % 360
    return (abs(((a - 90 + 180) % 360) - 180) < 40 or abs(((a - 270 + 180) % 360) - 180) < 40
            or abs(((a + 180) % 360) - 180) < 14)


def watch_layers(name, scale, angle):
    ph = base.PHOTOS[name]
    P = base.PAD
    w0, h0 = ph.im.width - 2 * P, ph.im.height - 2 * P
    crop = (P - 60, P - 60, P + w0 + 60, P + h0 + 60)
    img = ph.im.crop(crop)
    msk = post_mask(name).crop(crop)
    nw, nh = int(img.width * scale), int(img.height * scale)
    img = img.resize((nw, nh), Image.LANCZOS)
    msk = msk.resize((nw, nh), Image.LANCZOS)
    if scale > 1.25:
        img = img.filter(ImageFilter.UnsharpMask(radius=1.3, percent=int(min(70, 18 + 30 * (scale - 1.25))), threshold=2))
    img = img.rotate(angle, Image.BICUBIC, expand=True, fillcolor=ph.bg)
    msk = msk.rotate(angle, Image.BILINEAR, expand=True, fillcolor=0)
    cx, cy = (ph.C[0] + 60) * scale, (ph.C[1] + 60) * scale
    ox, oy = nw / 2, nh / 2
    th = math.radians(angle)
    rx = (cx - ox) * math.cos(th) + (cy - oy) * math.sin(th)
    ry = -(cx - ox) * math.sin(th) + (cy - oy) * math.cos(th)
    ccx, ccy = img.width / 2 + rx, img.height / 2 + ry
    disk = Image.new("L", img.size, 0)
    r = ph.R * scale
    ImageDraw.Draw(disk).ellipse((ccx - r, ccy - r, ccx + r, ccy + r), fill=255)
    return img, msk, disk, (ccx, ccy), ph.bg


def _geo_case_alpha(name, scale, angle, x0, y0, rot_size, H, W):
    """Alfa geométrico da borda da caixa (elipse medida), num anel de poucos px
    em volta da caixa, fora das alças e da coroa."""
    coef, ctr = case_ellipse(name)
    A, B, C, Dd, E, F = coef
    ph = base.PHOTOS[name]
    th = math.radians(angle)
    s = scale
    nw = int((ph.im.width - 2 * base.PAD + 120) * s)
    nh = int((ph.im.height - 2 * base.PAD + 120) * s)
    Wr, Hr = rot_size
    # centro da caixa no quadro -> caixa delimitadora de trabalho
    ex, ey = (ctr[0] + 60) * s - nw / 2, (ctr[1] + 60) * s - nh / 2
    ox = ex * math.cos(th) + ey * math.sin(th) + Wr / 2 + x0
    oy = -ex * math.sin(th) + ey * math.cos(th) + Hr / 2 + y0
    rad = ph.R * 1.25 * s
    bx0, bx1 = int(max(0, ox - rad)), int(min(W, ox + rad))
    by0, by1 = int(max(0, oy - rad)), int(min(H, oy + rad))
    vv, uu = np.mgrid[by0:by1, bx0:bx1].astype(np.float64)
    rx, ry = uu - x0 - Wr / 2, vv - y0 - Hr / 2
    dx = rx * math.cos(th) - ry * math.sin(th)
    dy = rx * math.sin(th) + ry * math.cos(th)
    X = (dx + nw / 2) / s - 60
    Y = (dy + nh / 2) / s - 60
    val = A * X * X + B * X * Y + C * Y * Y + Dd * X + E * Y + F
    gx, gy = 2 * A * X + B * Y + Dd, B * X + 2 * C * Y + E
    sd = val / np.sqrt(gx * gx + gy * gy) * s + 0.6  # distância assinada em px do quadro (recuo de 0,6 px)
    ang = np.degrees(np.arctan2(Y - ctr[1], X - ctr[0])) % 360
    sector = np.vectorize(_in_sector)(np.round(ang, 1))
    ring = (np.abs(sd) < 5) & ~sector
    if not ring.any():
        return None
    return by0, by1, bx0, bx1, ring, np.clip(0.5 - sd, 0, 1), sd


def place(canvas, name, center, case_diam, angle=0.0, shadow_k=1.0, light=None, shadow_len=1.0,
          return_mask=False, geo_edge=False):
    """light = direção para onde a sombra cai (vetor), shadow_len = comprimento
    relativo (sol baixo = sombra longa). return_mask devolve também a máscara
    do produto (0..1), usada para iluminar o produto sem mudar sua cor."""
    L = np.asarray(LIGHT if light is None else light, np.float32)
    L = L / (np.linalg.norm(L) + 1e-6)
    H, W = canvas.shape[:2]
    ph = base.PHOTOS[name]
    scale = case_diam / (2 * ph.R)
    img, msk, disk, (ccx, ccy), bg = watch_layers(name, scale, angle)
    x0 = int(round(center[0] - ccx))
    y0 = int(round(center[1] - ccy))
    full_m = Image.new("L", (W, H), 0)
    full_m.paste(msk, (x0, y0))
    full_d = Image.new("L", (W, H), 0)
    full_d.paste(disk, (x0, y0))
    full_i = Image.new("RGB", (W, H), bg)
    full_i.paste(img, (x0, y0))
    m = np.asarray(full_m).astype(np.float32) / 255
    geo = _geo_case_alpha(name, scale, angle, x0, y0, img.size, H, W) if geo_edge else None
    shadow_src = full_m
    if geo is not None:  # a borda lisa da caixa também define sombra e máscara
        by0, by1, bx0, bx1, ring, ag, sd = geo
        m = m.copy()
        m[by0:by1, bx0:bx1] = np.where(ring, ag, m[by0:by1, bx0:bx1])
        shadow_src = Image.fromarray((m * 255 + 0.5).astype(np.uint8))
    k = case_diam / 304.0  # sombras proporcionais ao tamanho

    def shadow(mask_img, blur, dist, a):
        sm = mask_img.filter(ImageFilter.GaussianBlur(blur * k * (0.75 + 0.25 * shadow_len)))
        dd = dist * k * shadow_len
        sm = sm.transform(sm.size, Image.AFFINE, (1, 0, -L[0] * dd, 0, 1, -L[1] * dd))
        return np.asarray(sm).astype(np.float32) / 255 * a * shadow_k

    s = np.maximum(shadow(shadow_src, 2.5, 2, 0.30), shadow(shadow_src, 9, 7, 0.22))
    s = np.maximum(s, shadow(full_d, 15, 13, 0.40))
    canvas = canvas * (1 - s * (1 - m))[..., None]
    t = np.asarray(full_i).astype(np.float32)
    B = np.array(bg, np.float32)

    kk = 2 * max(2, int(round(1.6 * max(scale, 1.0)))) + 1  # faixa de borda proporcional à ampliação
    hard = full_m.point(lambda v: 255 if v > 127 else 0)
    inner = hard.filter(ImageFilter.MinFilter(kk)).filter(ImageFilter.GaussianBlur(kk / 4))
    inner = np.asarray(inner).astype(np.float32) / 255
    outer = np.asarray(full_m.point(lambda v: 255 if v > 4 else 0).filter(ImageFilter.MaxFilter(kk))).astype(np.float32) / 255
    band = np.clip(outer - inner, 0, 1)
    w_in = Image.fromarray((inner * 255).astype(np.uint8))
    num = np.stack([np.asarray(Image.fromarray(np.clip(t[..., c] * inner, 0, 255).astype(np.uint8))
                               .filter(ImageFilter.GaussianBlur(3))).astype(np.float32) for c in range(3)], -1)
    den = np.asarray(w_in.filter(ImageFilter.GaussianBlur(3))).astype(np.float32)[..., None]
    F_est = np.where(den > 2, num / np.maximum(den, 1e-3), t)
    dt = np.linalg.norm(t - B, axis=-1)
    dF = np.linalg.norm(F_est - B, axis=-1)
    alpha = np.clip(dt / np.maximum(dF, 30.0), 0, 1)
    a3 = alpha[..., None]
    F = np.where(a3 > 0.25, np.clip((t - (1 - a3) * B) / np.maximum(a3, 1e-3), 0, 255), F_est)
    # Na borda, o mais escuro entre "recorte" e "multiplicar": tira o halo claro
    # do fundo de estúdio sem nunca clarear o produto.
    edge_px = np.minimum(a3 * F + (1 - a3) * canvas, t * canvas / B)
    outside = np.minimum(t / B, 1.0) * canvas
    i3, b3 = inner[..., None], band[..., None]
    rest = np.clip(1 - i3 - b3, 0, 1)
    out = i3 * t + b3 * edge_px + rest * outside
    if geo is not None:
        ag3 = ag[..., None]
        prod = np.where((sd < -1.2)[..., None], t[by0:by1, bx0:bx1], F_est[by0:by1, bx0:bx1])
        new = ag3 * prod + (1 - ag3) * canvas[by0:by1, bx0:bx1]
        out = out.copy()
        out[by0:by1, bx0:bx1] = np.where(ring[..., None], new, out[by0:by1, bx0:bx1])
    if return_mask:
        mk = np.clip(i3[..., 0] + b3[..., 0] * a3[..., 0], 0, 1)
        if geo is not None:  # a máscara segue o contorno novo da caixa
            mk[by0:by1, bx0:bx1] = np.where(ring, ag, mk[by0:by1, bx0:bx1])
        return out, mk
    return out
