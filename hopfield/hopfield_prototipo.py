import numpy as np
from PIL import Image, ImageDraw
from typing import List, Tuple, Dict
import csv, os

# ----------------- Configuración reproducible -----------------
np.random.seed(7)
N = 10                     # imagen 10x10
R = 3                      # "radio" del rombo (L1)
BORDER_THICKNESS = 1       # grosor del contorno del rombo (1 = perímetro)
ROUND_CORNERS = True       # suavizar puntas (añade 1px cerca de vértices)
NOISE = 0.35               # proporción de bits volteados en la entrada

# ----------------- Referencia fija (escuadra) -----------------
def ref_L_positions() -> List[Tuple[int,int]]:
    # (fila, col) en esquina inf-izq; inalterable
    return [(N-2, 0), (N-1, 0), (N-1, 1)]

# ----------------- Figura: cuadrado rotado 45° (rombo) --------
def make_diamond(center: Tuple[int,int]=(5,5),
                 r: int=R, thickness: int=BORDER_THICKNESS,
                 rounded: bool=ROUND_CORNERS) -> np.ndarray:
    """Rombo (cuadrado a 45°) en métrica L1. thickness=0 -> sólido; >=1 -> anillo."""
    img = np.zeros((N, N), dtype=int)
    cx, cy = center  # u(col), v(fila)
    for i in range(N):
        for j in range(N):
            d1 = abs(i - cy) + abs(j - cx)
            if thickness == 0:
                if d1 <= r: img[i, j] = 1
            else:
                if (r - thickness) < d1 <= r:
                    img[i, j] = 1
    if rounded and thickness >= 1:
        # Suavizar "puntas" agregando 1px diagonal alrededor de los vértices
        corners = [(cy-r, cx), (cy+r, cx), (cy, cx-r), (cy, cx+r)]
        for (iy, ix) in corners:
            for dy, dx in [(-1,-1), (-1,1), (1,-1), (1,1)]:
                y, x = iy+dy, ix+dx
                if 0 <= y < N and 0 <= x < N:
                    img[y, x] = 1
    return img

def compose_scene(center=(5,5)) -> np.ndarray:
    img = make_diamond(center=center)
    for r,c in ref_L_positions():
        img[r,c] = 1
    return img

# ----------------- Conversión binaria/bipolar -----------------
def to_bipolar(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, 1.0, -1.0).astype(float)

def to_binary(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(int)

# ----------------- Entrenamientos: Hebb y Pseudoinversa -------
def train_hebb(patterns: List[np.ndarray]) -> np.ndarray:
    n = patterns[0].size
    W = np.zeros((n, n), dtype=float)
    for p in patterns:
        v = to_bipolar(p).reshape(-1,1)
        W += v @ v.T
    np.fill_diagonal(W, 0.0)  # sin autoconexión
    return W

def train_pseudoinverse(patterns: List[np.ndarray]) -> np.ndarray:
    U = np.stack([to_bipolar(p).reshape(-1) for p in patterns], axis=1)  # n x q
    Udag = np.linalg.pinv(U)                                            # q x n
    W = U @ Udag                                                        # n x n
    np.fill_diagonal(W, 0.0)
    return W

# ----------------- Energía de Hopfield ------------------------
def energy(W: np.ndarray, x_bip: np.ndarray) -> float:
    # x_bip: vector columna bipolar (n x 1). Sin umbrales -> E = -0.5 x^T W x
    return float(-0.5 * (x_bip.T @ (W @ x_bip)))

# ----------------- Dinámica con traza por iteración -----------
def recall_with_trace(W: np.ndarray, x0: np.ndarray, max_iter: int=40):
    """Actualización síncrona. Devuelve (x_final_bin, iters, trace_list).
       trace_list: [{'iter':k,'energy':E_k,'state':(N,N) binaria}]"""
    n = x0.size
    x = to_bipolar(x0).reshape(-1,1)
    trace = []
    # energía inicial (estado de partida)
    trace.append({
        'iter': 0,
        'energy': energy(W, x),
        'state': to_binary(x.reshape(N,N))
    })
    for it in range(1, max_iter+1):
        x_new = np.sign(W @ x)
        x_new[x_new==0] = 1
        E = energy(W, x_new)
        trace.append({
            'iter': it,
            'energy': E,
            'state': to_binary(x_new.reshape(N,N))
        })
        if np.array_equal(x_new, x):
            return to_binary(x.reshape(N,N)), it, trace
        x = x_new
    return to_binary(x.reshape(N,N)), max_iter, trace

# ----------------- Ruido, métricas y utilidades ---------------
def add_noise(x: np.ndarray, flip_ratio: float=NOISE) -> np.ndarray:
    noisy = x.copy().reshape(-1)
    k = int(noisy.size * flip_ratio)
    idx = np.random.choice(noisy.size, size=k, replace=False)
    noisy[idx] = 1 - noisy[idx]
    return noisy.reshape(N,N)

def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum(a.reshape(-1) != b.reshape(-1)))

def centroid_scan(x: np.ndarray, exclude: List[Tuple[int,int]]=None):
    if exclude is None: exclude = []
    total = 0; su = 0.0; sv = 0.0
    for r in range(N):
        for c in range(N):
            if (r,c) in exclude: 
                continue
            if x[r,c] == 1:
                total += 1; su += c; sv += r
    if total == 0: return (float('nan'), float('nan'))
    return (su/total, sv/total)

def ascii_img(x: np.ndarray) -> str:
    return '\n'.join(''.join('#' if v else '.' for v in row) for row in x)

# ----------------- PNG 2x2 para evidencia ---------------------
def to_img(x: np.ndarray, scale: int=28):
    arr = (x*255).astype(np.uint8)
    return Image.fromarray(arr, mode='L').resize((N*scale, N*scale), resample=Image.NEAREST)

def save_grid(clean, noisy, rec_hebb, rec_pinv, out_path="hopfield_2x2_grid.png"):
    scale, pad = 28, 18
    Wc = 2*(N*scale) + 3*pad
    Hc = 2*(N*scale) + 3*pad
    canvas = Image.new('L', (Wc, Hc), color=255)
    pos = [(pad,pad), (pad*2+N*scale,pad), (pad,pad*2+N*scale), (pad*2+N*scale,pad*2+N*scale)]
    imgs = [to_img(clean), to_img(noisy), to_img(rec_hebb), to_img(rec_pinv)]
    for im, p in zip(imgs, pos):
        canvas.paste(im, p)
    d = ImageDraw.Draw(canvas)
    d.text((pad, pad-14), "Imagen original", fill=0)
    d.text((pad*2+N*scale, pad-14), "Imagen con ruido", fill=0)
    d.text((pad, pad*2+N*scale-14), "Recuperada (Hebb)", fill=0)
    d.text((pad*2+N*scale, pad*2+N*scale-14), "Recuperada (Pseudoinv.)", fill=0)
    canvas.save(out_path)

# ----------------- Main: corre todo y exporta -----------------
def main():
    # 1) Escena limpia y ruidosa
    center = (5,5)
    clean = compose_scene(center=center)
    noisy = add_noise(clean, flip_ratio=NOISE)

    # 2) Entrenar
    W_hebb = train_hebb([clean])
    W_pinv = train_pseudoinverse([clean])

    # 3) Recuperar con traza (Hebb) y sin traza (PInv + traza corta)
    rec_hebb, it_hebb, trace_hebb = recall_with_trace(W_hebb, noisy, max_iter=40)
    rec_pinv, it_pinv, trace_pinv = recall_with_trace(W_pinv, noisy, max_iter=40)

    # 4) Centroide (excluyendo la escuadra)
    ex = ref_L_positions()
    u_h, v_h = centroid_scan(rec_hebb, exclude=ex)
    u_p, v_p = centroid_scan(rec_pinv, exclude=ex)

    # 5) PNG y CSV de métricas
    save_grid(clean, noisy, rec_hebb, rec_pinv, out_path="hopfield_2x2_grid.png")
    with open("hopfield_metrics.csv","w",newline="",encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["Modelo","Iteraciones","Hamming_vs_limpio","Centroide_u","Centroide_v"])
        w.writerow(["Hebb", it_hebb, hamming(rec_hebb, clean), f"{u_h:.2f}", f"{v_h:.2f}"])
        w.writerow(["Pseudoinversa", it_pinv, hamming(rec_pinv, clean), f"{u_p:.2f}", f"{v_p:.2f}"])

    # 6) CSV de energía por iteración (ambos métodos)
    with open("hopfield_energy.csv","w",newline="",encoding="utf-8") as ef:
        w = csv.writer(ef)
        w.writerow(["Metodo","Iter","Energia"])
        for t in trace_hebb:
            w.writerow(["Hebb", t['iter'], f"{t['energy']:.4f}"])
        for t in trace_pinv:
            w.writerow(["Pseudoinversa", t['iter'], f"{t['energy']:.4f}"])

    # 7) TXT con frames por iteración (enfocado en Hebb para replicar la figura del TP)
    with open("hopfield_frames.txt","w",encoding="utf-8") as tf:
        tf.write("== Prototipo Hopfield 10x10 — Cuadrado 45° (rombo) ==\n")
        tf.write("Figura con escuadra fija en esquina inferior izquierda.\n\n")
        tf.write("=== IMAGEN LIMPIA (target) ===\n")
        tf.write(ascii_img(clean)+"\n\n")
        tf.write("=== ENTRADA RUIDOSA ===\n")
        tf.write(ascii_img(noisy)+"\n\n")
        tf.write("=== TRAZA DE RECUPERACIÓN (HEBB) ===\n")
        for t in trace_hebb:
            tf.write(f"[iter={t['iter']}] Energia={t['energy']:.4f}\n")
            tf.write(ascii_img(t['state'])+"\n\n")
        tf.write("=== ESTADO FINAL (PSEUDOINVERSA) ===\n")
        tf.write(f"(iters={it_pinv}, E_final={trace_pinv[-1]['energy']:.4f})\n")
        tf.write(ascii_img(rec_pinv)+"\n\n")
        tf.write(f"Centroide Hebb ≈ ({u_h:.2f},{v_h:.2f})  |  Centroide PInv ≈ ({u_p:.2f},{v_p:.2f})\n")

    # 8) Consola
    print("== Resumen ==")
    print(f"Hebb: iters={it_hebb}, Hamming={hamming(rec_hebb, clean)}, centroide≈({u_h:.2f},{v_h:.2f})")
    print(f"PInv: iters={it_pinv}, Hamming={hamming(rec_pinv, clean)}, centroide≈({u_p:.2f},{v_p:.2f})")
    print("Archivos: hopfield_frames.txt, hopfield_energy.csv, hopfield_2x2_grid.png, hopfield_metrics.csv")

if __name__ == "__main__":
    main()
