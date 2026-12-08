"""Compara FFT, Bissecção, Newton e Secante nos cenários de dados/indice.csv,
"""

import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from src.raizes import (
    bisseccao,
    newton,
    secante,
    periodograma_continuo,
    dP_df,
    d2P_df2,
    estimar_chutes_fft,
    refinar_frequencias,
)


def comparar_todos_cenarios():
    """Roda FFT, Bissecção, Newton e Secante para cada cenário em dados/indice.csv."""
    with open(RAIZ / "dados" / "indice.csv", newline="", encoding="utf-8") as f:
        audios = list(csv.DictReader(f))

    linhas = []
    for audio in audios:
        d = np.load(RAIZ / audio["arquivo_npz"])
        t, ruidoso, fs = d["t"], d["ruidoso"], float(d["fs"])
        freqs_reais = sorted(float(x) for x in audio["freqs_ruido"].split(";"))
        n_tons = int(audio["n_tons"])

        chutes = estimar_chutes_fft(t, ruidoso, fs, num_picos=n_tons)

        for metodo in ("bisseccao", "newton", "secante"):
            freqs_est, relatorios = refinar_frequencias(
                t, ruidoso, fs, num_picos=n_tons, metodo=metodo
            )
            chaves = list(relatorios.keys())

            for f_real, f_fft, f_est, chave in zip(freqs_reais, chutes, freqs_est, chaves):
                hist = relatorios[chave]
                if isinstance(hist, list):
                    n_iter = len(hist)
                    status = "ok"
                else:
                    n_iter = -1
                    status = str(hist)

                linhas.append({
                    "cenario": audio["nome"],
                    "snr_db": audio["snr_db"],
                    "metodo": metodo,
                    "f_real_hz": f_real,
                    "chute_fft_hz": f_fft,
                    "f_refinada_hz": round(f_est, 6),
                    "erro_fft_hz": round(abs(f_fft - f_real), 6),
                    "erro_final_hz": round(abs(f_est - f_real), 6),
                    "iteracoes": n_iter,
                    "status": status,
                })

    return linhas


def testar_robustez_newton():
    """Testa Newton com chutes deslocados em torno do pico de 59.7 Hz (tom2_nao_inteiro)."""
    d = np.load(RAIZ / "dados" / "tom2_nao_inteiro.npz")
    t, ruidoso = d["t"], d["ruidoso"]
    f_alvo = 59.7

    f_obj = lambda f: dP_df(f, t, ruidoso)
    df_obj = lambda f: d2P_df2(f, t, ruidoso)

    deslocamentos = [0.05, 0.2, 0.4, 0.6, 0.8, 1.2, 2.0]
    linhas = []

    for delta in deslocamentos:
        x0 = f_alvo + delta
        try:
            raiz, hist = newton(f_obj, df_obj, x0=x0, eps=1e-6, max_iter=50)
            erro = abs(raiz - f_alvo)
            if erro < 0.05:
                diagnostico = "Convergiu para o pico"
            else:
                diagnostico = "Convergiu para outro extremo (mínimo ou lóbulo)"
            linhas.append({
                "f_alvo_hz": f_alvo,
                "deslocamento_hz": delta,
                "chute_inicial_hz": round(x0, 3),
                "raiz_encontrada_hz": round(raiz, 6),
                "erro_hz": round(erro, 6),
                "iteracoes": len(hist),
                "diagnostico": diagnostico,
            })
        except Exception as e:
            linhas.append({
                "f_alvo_hz": f_alvo,
                "deslocamento_hz": delta,
                "chute_inicial_hz": round(x0, 3),
                "raiz_encontrada_hz": "-",
                "erro_hz": "-",
                "iteracoes": "-",
                "diagnostico": f"Falha: {e}",
            })

    return linhas


def gerar_grafico(pasta_relatorio):
    """Gera figura com (a) periodograma contínuo vs FFT e (b) convergência dos 3 métodos."""
    d = np.load(RAIZ / "dados" / "tom2_nao_inteiro.npz")
    t, ruidoso, fs = d["t"], d["ruidoso"], float(d["fs"])
    f_alvo = 59.7
    f0 = 60.0  # chute inteiro fornecido pela FFT

    f_obj = lambda f: dP_df(f, t, ruidoso)
    df_obj = lambda f: d2P_df2(f, t, ruidoso)

    raiz_b, hist_b = bisseccao(f_obj, a=f0 - 0.5, b=f0 + 0.5, eps=1e-6)
    raiz_n, hist_n = newton(f_obj, df_obj, x0=f0, eps=1e-6)
    raiz_s, hist_s = secante(f_obj, x0=f0 - 0.2, x1=f0 + 0.2, eps=1e-6)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    # Painel (a): Periodograma contínuo ao redor de 59.7 Hz
    grade_f = np.linspace(53.0, 62.0, 450)
    P_cont = [periodograma_continuo(f, t, ruidoso) for f in grade_f]
    P_chute = periodograma_continuo(f0, t, ruidoso)
    P_newton = periodograma_continuo(raiz_n, t, ruidoso)

    ax1.plot(grade_f, P_cont, color="tab:blue", lw=1.8, label="Periodograma contínuo P(f)")
    ax1.axvline(f_alvo, color="k", ls=":", lw=1.2, label=f"Frequência real ({f_alvo} Hz)")
    ax1.scatter([f0], [P_chute], color="tab:orange", zorder=5, s=55, label=f"Chute ruim ({f0:.1f} Hz)")
    ax1.scatter([raiz_n], [P_newton], color="tab:red", marker="*", zorder=6, s=110, label=f"Newton foi para um mínimo ({raiz_n:.2f} Hz)")
    ax1.set_title("(a) Chute ruim: o Newton cai num mínimo de P(f)")
    ax1.set_xlabel("Frequência f (Hz)")
    ax1.set_ylabel("Energia P(f)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8)

    # Painel (b): Convergência (distância até a frequência real por iteração)
    for nome, hist, cor, marc in (
        ("Bissecção", hist_b, "tab:green", "o"),
        ("Secante", hist_s, "tab:orange", "s"),
        ("Newton", hist_n, "tab:red", "^"),
    ):
        ks = [h["k"] for h in hist]
        erros = [max(abs(h["x"] - f_alvo), 1e-12) for h in hist]
        ax2.semilogy(ks, erros, color=cor, marker=marc, label=f"{nome} ({len(hist)} it.)")

    ax2.set_title("(b) Convergência em tom2_nao_inteiro (59.7 Hz)")
    ax2.set_xlabel("Iteração k")
    ax2.set_ylabel("|f_k - f_real| (Hz)")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=8)

    fig.suptitle("Detecção e Refinamento de Frequências de Ruído — P'(f) = 0")
    fig.tight_layout()
    fig.savefig(pasta_relatorio / "exp_raizes.png", dpi=150)


def salvar_csv(linhas, caminho):
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)


def main():
    pasta = RAIZ / "relatorio"
    pasta.mkdir(exist_ok=True)

    print("1/3 Comparando métodos em todos os cenários...")
    linhas_comp = comparar_todos_cenarios()
    salvar_csv(linhas_comp, pasta / "exp_raizes_comparacao.csv")

    print("2/3 Testando robustez do método de Newton...")
    linhas_rob = testar_robustez_newton()
    salvar_csv(linhas_rob, pasta / "exp_raizes_robustez.csv")

    print("3/3 Gerando gráfico...")
    gerar_grafico(pasta)

    print("\nConcluído! Arquivos salvos em relatorio/:")
    print(" - exp_raizes_comparacao.csv")
    print(" - exp_raizes_robustez.csv")
    print(" - exp_raizes.png")


if __name__ == "__main__":
    main()