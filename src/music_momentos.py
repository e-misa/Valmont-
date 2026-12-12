"""Trilha original "Do amanhecer ao anoitecer" (18 s, 120 BPM, Lá maior).

Piano cinematográfico + cordas suaves + pulso discreto. Cada compasso (2 s)
é um momento do dia; a "noite" usa o acorde menor (Ré menor) e a assinatura
resolve em Lá maior. Composição própria, sem samples: uso comercial livre.
Saída: build/trilha_momentos.wav
"""
from pathlib import Path
import wave

import numpy as np

import music as m
from music import SR, BEAT, fft_filter, mtof, t_axis

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/trilha_momentos.wav"
DUR = 18.0
N = int(SR * DUR)
rng = np.random.default_rng(11)


def add(buf, sig, start, gain=1.0, pan=0.0):
    i0 = int(round(start * SR))
    if i0 >= N:
        return
    if sig.ndim == 1:
        l = np.cos((pan + 1) * np.pi / 4)
        r = np.sin((pan + 1) * np.pi / 4)
        sig = np.stack([sig * l * np.sqrt(2), sig * r * np.sqrt(2)], axis=1)
    if i0 < 0:
        sig, i0 = sig[-i0:], 0
    n = min(len(sig), N - i0)
    buf[i0:i0 + n] += sig[:n] * gain


def piano(freq, length=2.5, vel=0.8):
    """Piano sintetizado: parciais levemente inarmônicos, decaimento por
    parcial e ataque de martelo."""
    n = int(length * SR)
    t = t_axis(n)
    B = 0.00018
    s = np.zeros(n)
    for k in range(1, 14):
        fk = freq * k * np.sqrt(1 + B * k * k)
        if fk > 12000:
            break
        amp = (1 / k ** 1.1) * (1.0 if k == 1 else 0.85) * (0.6 + 0.4 * vel)
        dec = 1.6 + 0.55 * k + freq / 900
        s += amp * np.sin(2 * np.pi * fk * t + rng.uniform(0, 6.28)) * (
            0.7 * np.exp(-t * dec) + 0.3 * np.exp(-t * dec * 0.25))
    ham = fft_filter(rng.standard_normal(n), lo=800, hi=5000) * np.exp(-t * 90) * 0.08
    env = 1 - np.exp(-t * 600)
    rel = int(0.08 * SR)
    out = (s + ham) * env * vel
    out[-rel:] *= np.linspace(1, 0, rel)
    return out


CHORDS = [
    (0.0, [45, 57, 61, 64, 68, 71]),   # Amaj9   (amanhecer)
    (2.0, [44, 56, 59, 64, 68]),       # E/G#    (manhã)
    (4.0, [42, 54, 57, 61, 64, 68]),   # F#m9    (tarde)
    (6.0, [38, 54, 57, 61, 64]),       # Dmaj9   (fim de tarde)
    (8.0, [38, 53, 57, 59, 62]),       # Dm6     (noite)
    (10.0, [49, 57, 61, 64, 69]),      # A/C#
    (12.0, [47, 57, 62, 64, 66]),      # Bm7(11)
    (14.0, [50, 57, 61, 64, 66]),      # Dmaj7(6)
    (16.0, [45, 57, 61, 64, 68, 71]),  # Amaj9   (assinatura)
]
ARP = [0, 2, 4, 3, 5, 3, 4, 2]


def main():
    dry = np.zeros((N, 2))
    wet = np.zeros((N, 2))
    pad = np.zeros((N, 2))
    low = np.zeros((N, 2))

    for i, (st, notes) in enumerate(CHORDS):
        length = 2.0 if st < 16 else 2.0
        p = m.pad_chord([x for x in notes[1:]], length + 0.1, attack=0.5 if st == 0 else 0.3,
                        release=1.4 if st >= 16 else 0.5)
        p = fft_filter(p, hi=1100)
        add(pad, p, st - (0 if st == 0 else 0.05), gain=0.42)
        # piano: baixo no tempo 1, arpejo em colcheias
        add(low, piano(mtof(notes[0]), 2.4, 0.75), st, gain=0.20)
        add(low, piano(mtof(notes[0] + 12), 2.2, 0.55), st + 1.0, gain=0.10)
        upper = [x + 12 for x in notes[1:]]
        steps = 4 if st >= 16 else 8
        for k in range(steps):
            note = upper[ARP[k % 8] % len(upper)]
            vel = 0.62 + 0.18 * (k % 4 == 0) + rng.uniform(-0.05, 0.05)
            tt = st + k * BEAT / 2 + rng.uniform(-0.006, 0.006)
            pn = piano(mtof(note), 1.8, vel)
            pan = (k % 4 - 1.5) * 0.18
            add(dry, pn, tt, gain=0.085, pan=pan)
            add(wet, pn, tt, gain=0.06, pan=-pan)

    # acorde final do piano
    for j, nt in enumerate([57, 64, 68, 71, 76]):
        pn = piano(mtof(nt), 3.0, 0.7)
        add(dry, pn, 16.0 + j * 0.035, gain=0.10)
        add(wet, pn, 16.0 + j * 0.035, gain=0.12)

    # pulso discreto (meio-tempo) e shaker suave
    kicks = [b for b in np.arange(2.0, 16.0, 2.0)] + [b + 1.25 for b in np.arange(4.0, 16.0, 4.0)]
    for kt in kicks:
        add(dry, m.kick(), kt, gain=0.40)
    for st in np.arange(3.0, 16.0, 2.0):
        s = m.snap()
        add(dry, s, st, gain=0.12)
        add(wet, s, st, gain=0.16)
    tt = 2.0
    k = 0
    while tt < 16.0 - 1e-6:
        n = int(0.06 * SR)
        tx = t_axis(n)
        sh = fft_filter(rng.standard_normal(n), lo=6000, hi=13000) * np.exp(-tx * (60 if k % 2 else 35))
        add(dry, sh, tt, gain=0.035 * (1.0 if k % 2 else 0.6), pan=0.3)
        tt += BEAT / 2
        k += 1

    # transições de luz (piscar) e acentos
    for tc in (2.0, 4.0, 6.0, 8.0, 10.0):
        add(wet, m.reverse_swell(0.45), tc - 0.45, gain=0.06)
    add(dry, m.impact(2.6, 0.7), 0.0, gain=0.30)
    add(dry, m.impact(2.4, 0.6), 8.0, gain=0.26)
    add(dry, m.impact(2.4, 0.7), 12.0, gain=0.26)
    add(dry, m.impact(2.8, 0.9), 16.0, gain=0.38)
    for mm, d in [(81, 0.0), (88, 0.04)]:
        b = m.bell(mtof(mm), 2.6)
        add(wet, b, 16.0 + d, gain=0.08)

    duck = np.ones(N)
    rel = int(0.3 * SR)
    curve = 1 - 0.3 * np.exp(-np.linspace(0, 5, rel))
    for kt in kicks:
        i0 = int(kt * SR)
        nn = min(rel, N - i0)
        duck[i0:i0 + nn] = np.minimum(duck[i0:i0 + nn], curve[:nn])
    pad *= duck[:, None]

    rev = m.convolve(wet + pad * 0.4 + low * 0.3, m.reverb_ir(3.2, 4.0))
    mix = dry + pad + low + rev * 0.6
    mix = fft_filter(mix, lo=30)
    mix = mix / np.max(np.abs(mix)) * 0.9
    mix = np.tanh(1.2 * mix) / np.tanh(1.2)
    fade = int(0.9 * SR)
    mix[-fade:] *= np.linspace(1, 0, fade)[:, None] ** 1.5
    fin = int(0.004 * SR)
    mix[:fin] *= np.linspace(0, 1, fin)[:, None]
    mix *= 0.89 / np.max(np.abs(mix))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(OUT), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(mix, -1, 1) * 32767).astype("<i2").tobytes())
    print("trilha momentos:", OUT)


if __name__ == "__main__":
    main()
