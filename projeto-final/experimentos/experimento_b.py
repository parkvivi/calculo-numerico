'''
Experimento B: Condicionamento do MMQ com tons de ruído próximos.
'''

import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src.mmq import montar_matriz, eq_normais, qr


FS = 8000                           # frequência de amostragem
DURACAO = 1.0                       # duração do áudio
F0 = 60.0                           # frequência de ruído simulada
DELTAS = np.logspace(1, -3, 17)     # 10 Hz até 0,001 Hz

METODOS = {"Equações normais": eq_normais, "QR": qr}
PRECISOES = {"float32": np.float32, "float64": np.float64}


def experimento_b():
    t = np.arange(int(round(FS * DURACAO))) / FS
    x_verdadeiro = np.ones(4)
    linhas = []

    for df in DELTAS:
        A = montar_matriz(t, [F0, F0 + df])
        y = A @ x_verdadeiro
        linha = {
            "df": df,
            "cond_A": np.linalg.cond(A),
            "cond_AtA": np.linalg.cond(A.T @ A),
        }
        for nome_m, fn in METODOS.items():
            for nome_p, dtype in PRECISOES.items():
                with np.errstate(all="ignore"):
                    x = fn(A, y, dtype).astype(np.float64)
                erro = np.linalg.norm(x - x_verdadeiro) / np.linalg.norm(x_verdadeiro)
                linha[f"{nome_m} {nome_p}"] = erro
        linhas.append(linha)
    return linhas


def main():
    pasta = RAIZ / "relatorio"
    pasta.mkdir(exist_ok=True)

    linhas = experimento_b()

    with open(pasta / "exp_tons_proximos.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)

    df = np.array([l["df"] for l in linhas])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    ax1.loglog(df, [l["cond_A"] for l in linhas], "o-", label="cond(A)")
    ax1.loglog(df, [l["cond_AtA"] for l in linhas], "s--", label="cond(AᵀA) = cond(A)²")
    ax1.set_title("(a) Condicionamento")
    ax1.set_ylabel("número de condição")

    estilos = {
        ("Equações normais", "float32"): ("tab:red", "o", "-"),
        ("Equações normais", "float64"): ("tab:red", "s", "--"),
        ("QR", "float32"): ("tab:blue", "o", "-"),
        ("QR", "float64"): ("tab:blue", "s", "--"),
    }
    for (nome_m, nome_p), (cor, marc, ls) in estilos.items():
        erros = [max(l[f"{nome_m} {nome_p}"], 1e-18) for l in linhas]
        ax2.loglog(df, erros, color=cor, marker=marc, linestyle=ls, label=f"{nome_m} ({nome_p})")
    ax2.axhline(np.finfo(np.float32).eps, color="gray", ls=":", lw=1)
    ax2.axhline(np.finfo(np.float64).eps, color="gray", ls=":", lw=1)
    ax2.text(df.min(), np.finfo(np.float32).eps * 1.5, "ε float32", color="gray", fontsize=8)
    ax2.text(df.min(), np.finfo(np.float64).eps * 1.5, "ε float64", color="gray", fontsize=8)
    ax2.set_title("(b) Erro relativo dos coeficientes")
    ax2.set_ylabel("||x - x_verdadeiro|| / ||x_verdadeiro||")

    for ax in (ax1, ax2):
        ax.axvline(1 / DURACAO, color="k", ls=":", lw=1)
        ax.set_xlabel("Δf entre os dois tons (Hz)  → mais difícil")
        ax.invert_xaxis()
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
    ax1.text(1 / DURACAO * 0.9, ax1.get_ylim()[1] * 0.3, "Δf = 1/T", fontsize=8, ha="left")

    fig.suptitle(f"Tons em {F0:.0f} Hz e {F0:.0f}+Δf Hz, T = {DURACAO:g} s, fs = {FS} Hz")
    fig.tight_layout()
    fig.savefig(pasta / "exp_tons_proximos.png", dpi=150)


if __name__ == "__main__":
    main()
