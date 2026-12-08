'''
Experimento A: Abordagem numérica da remoção de ruídos de um áudio.

Pipeline completo, para cada cenário de dados/indice.csv:
    sinal ruidoso -> frequências (Pessoa 1) -> ajuste MMQ (Pessoa 2)
    -> sinal filtrado -> energia removida e SNR (Pessoa 3)

O ajuste é feito duas vezes: com as frequências DETECTADAS (o pipeline real)
e com as frequências VERDADEIRAS (referência), para medir quanto do resultado
depende da precisão da busca de frequências.
'''
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src.mmq import montar_matriz, mmq
from src.raizes import refinar_frequencias
from src.metricas import calcular_metricas

METODOS = ("eqnormais", "qr")
PRECISOES = {"float32": np.float32, "float64": np.float64}
METODO_RAIZES = "bisseccao"   # funciona com o raizes.py atual e com o corrigido
METODO_INTEGRACAO = "simpson"
CENARIOS_GRAFICO = ("tom2_nao_inteiro", "real_snr0")


def salvar_wav(caminho, x, fs, pico_ref=None):
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float64)
    pico = pico_ref if pico_ref is not None else np.max(np.abs(x))
    y = np.clip(x / pico * 0.9, -1.0, 1.0)
    wavfile.write(caminho, int(fs), (y * 32767).astype(np.int16))


def experimento_a():
    with open(RAIZ / "dados" / "indice.csv", newline="", encoding="utf-8") as a:
        audios = list(csv.DictReader(a))

    linhas, sinais = [], {}
    for audio in audios:
        d = np.load(RAIZ / audio["arquivo_npz"])
        t, ruidoso, limpo, fs = d["t"], d["ruidoso"], d["limpo"], int(d["fs"])
        n_tons = int(audio["n_tons"])

        freqs_detectadas, _ = refinar_frequencias(t, ruidoso, fs, num_picos=n_tons, metodo=METODO_RAIZES)
        freqs_verdadeiras = sorted(float(x) for x in audio["freqs_ruido"].split(";"))
        erro_freq = max(abs(a - b) for a, b in zip(sorted(freqs_detectadas), freqs_verdadeiras))
        if erro_freq > 0.1:
            print(f"  AVISO {audio['nome']}: uma frequência detectada está a {erro_freq:.2f} Hz da verdadeira. "
                  "Provavelmente a busca pegou um pico do próprio áudio (veja o LEIAME).")

        for origem, freqs in (("detectadas", freqs_detectadas), ("verdadeiras", freqs_verdadeiras)):
            A = montar_matriz(t, freqs)
            for metodo in METODOS:
                for precisao, dtype in PRECISOES.items():
                    filtrado, coef, r = mmq(A, ruidoso, metodo, dtype)

                    # Parte da Pessoa 3: métricas (SNR, RMSE e energias por integração)
                    m = calcular_metricas(t, limpo, ruidoso, filtrado, r, METODO_INTEGRACAO)
                    linhas.append({
                        "cenario": audio["nome"],
                        "tipo": audio.get("tipo", "sintetico"),
                        "origem_freqs": origem,
                        "metodo": metodo,
                        "precisao": precisao,
                        "freqs_hz": ";".join(f"{f:.5f}" for f in freqs),
                        "erro_freq_max_hz": erro_freq if origem == "detectadas" else 0.0,
                        **m,
                    })

                    if origem == "detectadas":
                        nome_arquivo = f"{audio['nome']}_{metodo}_{precisao}.wav"
                        salvar_wav(RAIZ / "resultados" / "audios" / nome_arquivo, filtrado, fs,
                                   pico_ref=np.max(np.abs(limpo)))
                        if metodo == "qr" and precisao == "float64":
                            sinais[audio["nome"]] = (t, limpo, ruidoso, filtrado.astype(np.float64), fs)
    return linhas, sinais


def grafico_snr(linhas, caminho):
    """SNR antes e depois (QR float64), com frequências detectadas e verdadeiras."""
    sel = lambda origem: [l for l in linhas if l["origem_freqs"] == origem
                          and l["metodo"] == "qr" and l["precisao"] == "float64"]
    det, ver = sel("detectadas"), sel("verdadeiras")
    nomes = [l["cenario"] for l in det]
    y = np.arange(len(nomes))
    h = 0.27

    fig, ax = plt.subplots(figsize=(10, 0.55 * len(nomes) + 1.6))
    series = (
        ("SNR antes", [l["snr_antes_db"] for l in det], "tab:gray"),
        ("SNR depois, frequências detectadas", [l["snr_depois_db"] for l in det], "tab:blue"),
        ("SNR depois, frequências verdadeiras", [l["snr_depois_db"] for l in ver], "tab:green"),
    )
    for k, (rotulo, vals, cor) in enumerate(series):
        ax.barh(y + (k - 1) * h, vals, height=h, color=cor, label=rotulo)
        for yi, v in zip(y + (k - 1) * h, vals):
            ax.text(max(v, 0) + 2, yi, f"{v:.1f}", va="center", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(nomes)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("SNR (dB)")
    ax.set_title("SNR antes e depois da filtragem (QR, float64)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_snr_metodos(linhas, caminho):
    """SNR depois por método e precisão: (a) frequências detectadas; (b) frequências verdadeiras."""
    combos = (
        ("eqnormais", "float32", "Eq. normais, float32", "tab:red", 0.45, "//"),
        ("eqnormais", "float64", "Eq. normais, float64", "tab:red", 1.0, ""),
        ("qr", "float32", "QR, float32", "tab:blue", 0.45, "//"),
        ("qr", "float64", "QR, float64", "tab:blue", 1.0, ""),
    )
    nomes = list(dict.fromkeys(l["cenario"] for l in linhas))
    x = np.arange(len(nomes))
    w = 0.2

    def valor(cenario, origem, metodo, precisao):
        return next(l["snr_depois_db"] for l in linhas if l["cenario"] == cenario and l["origem_freqs"] == origem
                    and l["metodo"] == metodo and l["precisao"] == precisao)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, origem, titulo in ((ax1, "detectadas", "(a) Frequências detectadas (pipeline real)"),
                               (ax2, "verdadeiras", "(b) Frequências verdadeiras (referência)")):
        for k, (metodo, precisao, rotulo, cor, alfa, hachura) in enumerate(combos):
            vals = [valor(n, origem, metodo, precisao) for n in nomes]
            ax.bar(x + (k - 1.5) * w, vals, width=w, color=cor, alpha=alfa, hatch=hachura,
                   edgecolor=cor, linewidth=0.6, label=rotulo)
        ax.set_xticks(x)
        ax.set_xticklabels(nomes, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("SNR depois (dB)")
        ax.set_title(titulo, fontsize=10)
        ax.grid(True, axis="y", alpha=0.25)

    # (a) os quatro valores coincidem: um rótulo por cenário
    for xi, n in zip(x, nomes):
        v = valor(n, "detectadas", "qr", "float64")
        ax1.text(xi, v + 2, f"{v:.1f}", ha="center", fontsize=7)
    ax1.set_ylim(0, 95)
    ax1.legend(fontsize=7, loc="upper right")

    # (b) tetos da precisão de máquina: 20·log10(1/ε)
    for dtype, cor in ((np.float32, "tab:gray"), (np.float64, "k")):
        teto = 20 * np.log10(1 / np.finfo(dtype).eps)
        ax2.axhline(teto, color=cor, ls="--", lw=1)
        ax2.text(len(nomes) - 0.5, teto + 4, f"teto {np.dtype(dtype).name} ≈ {teto:.0f} dB",
                 ha="right", fontsize=7, color=cor, zorder=5,
                 bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax2.set_ylim(0, 340)

    fig.suptitle("SNR depois da filtragem por método e precisão")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_cenario(nome, t, limpo, ruidoso, filtrado, fs, caminho):
    """(a) trecho no tempo e (b) espectro antes/depois de um cenário."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))

    janela = (t >= 0.20) & (t < 0.25)
    ax1.plot(t[janela] * 1e3, ruidoso[janela], color="tab:orange", lw=1, alpha=0.7, label="ruidoso")
    ax1.plot(t[janela] * 1e3, limpo[janela], color="k", lw=2, label="limpo (referência)")
    ax1.plot(t[janela] * 1e3, filtrado[janela], color="tab:blue", lw=1, ls="--", label="filtrado")
    ax1.set_xlabel("tempo (ms)")
    ax1.set_ylabel("amplitude")
    ax1.set_title("(a) Trecho de 50 ms")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.25)

    freqs = np.fft.rfftfreq(len(t), d=1.0 / fs)
    ref = np.max(np.abs(np.fft.rfft(limpo)))
    topo = -np.inf
    for x, rot, cor, lw in ((ruidoso, "ruidoso", "tab:orange", 1.2), (filtrado, "filtrado", "tab:blue", 1.0)):
        X = 20 * np.log10(np.abs(np.fft.rfft(x)) / ref + 1e-12)
        ax2.plot(freqs, X, color=cor, lw=lw, label=rot)
        topo = max(topo, np.max(X[freqs <= 1000]))
    ax2.set_xlim(0, 1000)
    ax2.set_ylim(-120, topo + 10)
    ax2.set_xlabel("frequência (Hz)")
    ax2.set_ylabel("magnitude (dB, relativa ao pico do limpo)")
    ax2.set_title("(b) Espectro: os picos do ruído somem")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.25)

    fig.suptitle(f"Remoção de ruído — {nome} (QR, float64, frequências detectadas)")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def salvar_csv(linhas, caminho):
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)


def main():
    pasta = RAIZ / "relatorio"
    pasta.mkdir(exist_ok=True)

    print("1/3 Rodando o pipeline em todos os cenários...")
    linhas, sinais = experimento_a()
    salvar_csv(linhas, pasta / "exp_metricas.csv")

    print("2/3 Gerando gráficos...")
    grafico_snr(linhas, pasta / "exp_snr.png")
    grafico_snr_metodos(linhas, pasta / "exp_snr_metodos.png")
    for nome in CENARIOS_GRAFICO:
        if nome in sinais:
            grafico_cenario(nome, *sinais[nome], pasta / f"exp_remocao_{nome}.png")

    print("3/3 Resumo (QR, float64):")
    print(f"  {'cenário':18s} {'antes':>7s} {'depois(det)':>12s} {'depois(verd)':>13s} {'erro freq':>10s} {'ruído removido':>15s}")
    for l in linhas:
        if l["metodo"] == "qr" and l["precisao"] == "float64" and l["origem_freqs"] == "detectadas":
            v = next(x for x in linhas if x["cenario"] == l["cenario"] and x["origem_freqs"] == "verdadeiras"
                     and x["metodo"] == "qr" and x["precisao"] == "float64")
            print(f"  {l['cenario']:18s} {l['snr_antes_db']:7.2f} {l['snr_depois_db']:12.2f} "
                  f"{v['snr_depois_db']:13.2f} {l['erro_freq_max_hz']:10.1e} {l['pct_ruido_removido']:14.4f}%")

    print("\nConcluído! Arquivos em relatorio/: exp_metricas.csv, exp_snr.png, exp_snr_metodos.png, exp_remocao_<cenário>.png")
    print("Áudios filtrados em resultados/audios/")


if __name__ == "__main__":
    main()