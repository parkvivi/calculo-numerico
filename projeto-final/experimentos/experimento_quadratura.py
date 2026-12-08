'''
Experimento de quadratura: integração numérica (Trapézios e Simpson).

1. Convergência: erro × número de subintervalos n, em escala log-log,
   (a) numa função de teste com integral conhecida e
   (b) no ruído reconstruído r_total(t) do cenário tom2_nao_inteiro.
2. Validação: energia calculada x energia analítica em todos os cenários.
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
from src.quadratura import (integrar_funcao, energia, energia_analitica_senoides,
                            energia_analitica_limpo)
from src.mmq import montar_matriz, mmq
from src.raizes import refinar_frequencias


NS = 2 ** np.arange(3, 17)          # n = 8, 16, ..., 65536 subintervalos
METODOS = {"trapezio": "Trapézios", "simpson": "Simpson"}

# Função de teste: x(t) = A sen(2π f t), energia em [0, T]
A_TESTE, F_TESTE = 2.0, 5.0


def energia_teste_exata(T):
    """∫_0^T (A sen(2π f t))² dt = A² [T/2 - sen(4π f T) / (8π f)]."""
    return A_TESTE ** 2 * (T / 2 - np.sin(4 * np.pi * F_TESTE * T) / (8 * np.pi * F_TESTE))


def x2_teste(t):
    return (A_TESTE * np.sin(2 * np.pi * F_TESTE * t)) ** 2


def carregar_r_total(nome):
    """Frequências (Pessoa 1) + coeficientes do ajuste (Pessoa 2) de um cenário."""
    d = np.load(RAIZ / "dados" / f"{nome}.npz")
    t, ruidoso, fs = d["t"], d["ruidoso"], float(d["fs"])
    freqs, _ = refinar_frequencias(t, ruidoso, fs, num_picos=len(d["freqs_ruido"]), metodo="bisseccao")
    _, coef, r_total = mmq(montar_matriz(t, freqs), ruidoso, "qr", np.float64)
    return d, freqs, coef, r_total


def convergencia():
    """Erro absoluto × n para os três casos do gráfico."""
    linhas = []

    # (a) função de teste: intervalo não periódico (1,03 s) e periódico (1 s)
    for caso, T in (("teste_nao_periodico", 1.03), ("teste_periodico", 1.0)):
        exata = energia_teste_exata(T)
        for n in NS:
            for metodo in METODOS:
                I = integrar_funcao(x2_teste, 0.0, T, int(n), metodo)
                linhas.append({"caso": caso, "metodo": metodo, "n": int(n),
                               "valor": I, "exato": exata, "erro_abs": abs(I - exata)})

    # (b) ruído reconstruído do tom2_nao_inteiro, avaliado em n+1 pontos de [0, L]
    d, freqs, coef, _ = carregar_r_total("tom2_nao_inteiro")
    L = float(d["t"][-1])
    a, b = coef[0::2], coef[1::2]
    exata = energia_analitica_senoides(freqs, a, b, L)
    r2 = lambda t: (montar_matriz(t, freqs) @ coef) ** 2
    for n in NS:
        for metodo in METODOS:
            I = integrar_funcao(r2, 0.0, L, int(n), metodo)
            linhas.append({"caso": "r_total_tom2_nao_inteiro", "metodo": metodo, "n": int(n),
                           "valor": I, "exato": exata, "erro_abs": abs(I - exata)})
    return linhas


def validacao():
    """
    Energia numérica (amostras do cenário) x energia analítica, por cenário.

    Sempre: ruído reconstruído r_total(t), soma exata de senoides com os
    coeficientes da Pessoa 2. Se o .npz tiver a constante C, também o sinal limpo.
    """
    with open(RAIZ / "dados" / "indice.csv", newline="", encoding="utf-8") as f:
        cenarios = [c for c in csv.DictReader(f) if c.get("tipo", "sintetico") == "sintetico"]

    linhas = []
    for c in cenarios:
        d, freqs, coef, r_total = carregar_r_total(c["nome"])
        t, limpo, fs = d["t"], d["limpo"], float(d["fs"])
        dt, T = 1.0 / fs, len(t) / fs

        # Ruído reconstruído: soma exata de senoides, intervalo [0, t_(N-1)]
        E_r = energia_analitica_senoides(freqs, coef[0::2], coef[1::2], float(t[-1]))
        linha = {"cenario": c["nome"], "E_rtotal_analitica": E_r}
        for metodo in METODOS:
            linha[f"erro_rel_rtotal_{metodo}"] = abs(energia(r_total, dt, metodo) - E_r) / E_r

        # Sinal limpo (só se o gerar_dados salvar C): período = duração, fecha o período
        if "C" in d.files:
            E_limpo = energia_analitica_limpo(float(d["C"]), T)
            linha["E_limpo_analitica"] = E_limpo
            for metodo in METODOS:
                linha[f"erro_rel_limpo_{metodo}"] = abs(energia(limpo, dt, metodo, periodico=True) - E_limpo) / E_limpo
        linhas.append(linha)
    return linhas


def gerar_grafico(linhas, caminho):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    cores = {"trapezio": "tab:blue", "simpson": "tab:red"}
    piso = 1e-17                                   # erro 0 não aparece em log

    def curva(ax, caso, metodo, **kw):
        sel = [l for l in linhas if l["caso"] == caso and l["metodo"] == metodo]
        ax.loglog([l["n"] for l in sel], [max(l["erro_abs"], piso) for l in sel], **kw)

    for ax, caso, titulo in (
        (ax1, "teste_nao_periodico", r"(a) Função de teste: $\int_0^{1{,}03} (2\,\mathrm{sen}\,2\pi 5t)^2\,dt$"),
        (ax2, "r_total_tom2_nao_inteiro", "(b) Ruído reconstruído r_total(t), tom2_nao_inteiro"),
    ):
        for metodo, nome in METODOS.items():
            curva(ax, caso, metodo, color=cores[metodo], marker="o", ms=4, label=nome)

        # Retas de referência ancoradas em n = 4096 (já no regime assintótico)
        ns = np.array([n for n in NS if n >= 64], dtype=float)
        for metodo, p, ls in (("trapezio", 2, "--"), ("simpson", 4, ":")):
            ref = [l for l in linhas if l["caso"] == caso and l["metodo"] == metodo and l["n"] == 4096][0]
            ax.loglog(ns, ref["erro_abs"] * (ref["n"] / ns) ** p, color="gray", ls=ls, lw=1,
                      label=rf"$\propto n^{{-{p}}}$")
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("número de subintervalos n")
        ax.set_ylabel("erro absoluto")
        ax.set_ylim(1e-17, 10)
        ax.grid(True, which="both", alpha=0.25)

    # Curiosidade: no intervalo periódico os dois métodos ficam exatos muito cedo
    curva(ax1, "teste_periodico", "trapezio", color="tab:blue", ls="-.", lw=1, marker="x", ms=4,
          label="Trapézios, intervalo de 1 s (periódico)")
    ax1.legend(fontsize=8)

    # Onde os dados do projeto estão: fs = 8000 Hz em 1 s -> n = 7999 subintervalos
    ax2.axvline(7999, color="k", ls=":", lw=1)
    ax2.text(7999 * 1.1, 1e-2, "amostras do\ncenário (n = 7999)", fontsize=8)
    ax2.legend(fontsize=8, loc="lower left")

    fig.suptitle("Convergência da integração numérica da energia E = ∫ x(t)² dt")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)


def salvar_csv(linhas, caminho):
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)


def main():
    pasta = RAIZ / "relatorio"
    pasta.mkdir(exist_ok=True)

    print("1/2 Convergência...")
    linhas_conv = convergencia()
    salvar_csv(linhas_conv, pasta / "exp_quadratura_convergencia.csv")
    gerar_grafico(linhas_conv, pasta / "exp_quadratura.png")

    print("2/2 Validação contra energia analítica...")
    linhas_val = validacao()
    salvar_csv(linhas_val, pasta / "exp_quadratura_validacao.csv")
    for l in linhas_val:
        texto = (f"  {l['cenario']:18s} r_total: trap {l['erro_rel_rtotal_trapezio']:.1e}, "
                 f"simp {l['erro_rel_rtotal_simpson']:.1e}")
        if "erro_rel_limpo_trapezio" in l:
            texto += (f" | limpo: trap {l['erro_rel_limpo_trapezio']:.1e}, "
                      f"simp {l['erro_rel_limpo_simpson']:.1e}")
        print(texto)

    print("\nConcluído! Arquivos em relatorio/: exp_quadratura.png, "
          "exp_quadratura_convergencia.csv, exp_quadratura_validacao.csv")


if __name__ == "__main__":
    main()