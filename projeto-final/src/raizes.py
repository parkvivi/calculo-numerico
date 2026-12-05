'''
Implementação da FFT e dos métodos de Newton, da Bisseção e da Secante.
'''

from pathlib import Path
import numpy as np  


# ========================================
# 1. MÉTODOS DE BUSCA DE RAÍZES
# ========================================

def bisseccao(f, a, b, eps=1e-6, max_iter=100):

    """Determina a raiz de f(x) = 0 pelo Método da Bissecção."""
    
    fa, fb = f(a), f(b)
    if (fa > 0) == (fb > 0):
        raise ValueError("f(a) e f(b) devem ter sinais opostos.")

    historico = []
    for k in range(1, max_iter + 1):
        x = (a + b) / 2.0
        fx = f(x)
        erro = abs(b - a) / 2.0
        convergiu = (erro < eps) or (abs(fx) < eps)

        historico.append({"k": k, "x": float(x), "fx": float(fx), "erro": float(erro)})
        if convergiu:
            return x, historico

        if (fa > 0) != (fx > 0):
            b = x
            fb = fx
        else:
            a = x
            fa = fx

    return x, historico


def newton(f, df, x0, eps=1e-6, max_iter=100):
    """Determina a raiz de f(x) = 0 pelo Método de Newton-Raphson."""
    historico = []
    x = float(x0)

    for k in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)

        if abs(dfx) < 1e-12:
            raise ValueError(f"Iteração {k}: derivada muito próxima de zero.")

        x_novo = x - fx / dfx
        erro = abs(x_novo - x)
        convergiu = (erro < eps) or (abs(fx) < eps)

        historico.append({"k": k, "x": float(x_novo), "fx": float(fx), "erro": float(erro)})
        if convergiu:
            return x_novo, historico

        x = x_novo

    return x, historico


def secante(f, x0, x1, eps=1e-6, max_iter=100):
    """Determina a raiz de f(x) = 0 pelo Método da Secante."""
    historico = []
    fx0 = f(x0)
    fx1 = f(x1)

    for k in range(1, max_iter + 1):
        den = fx1 - fx0
        if abs(den) < 1e-12:
            raise ValueError(f"Iteração {k}: denominador nulo ou quase nulo.")

        x2 = x1 - fx1 * (x1 - x0) / den
        fx2 = f(x2)
        erro = abs(x2 - x1)
        convergiu = (erro < eps) or (abs(fx2) < eps)

        historico.append({"k": k, "x": float(x2), "fx": float(fx2), "erro": float(erro)})
        if convergiu:
            return x2, historico

        x0, x1 = x1, x2
        fx0, fx1 = fx1, fx2

    return x1, historico


# ===========================================================
# 2. PERIODOGRAMA CONTÍNUO E DERIVADAS NUMÉRICAS
# ===========================================================

def periodograma_continuo(f, t, sinal):
    """
    Calcula P(f) = |X(f)|^2 para uma frequência real arbitrária f.
    X(f) = sum(sinal * exp(-2j * pi * f * t)) * dt
    """
    dt = t[1] - t[0]
    exponencial = np.exp(-2j * np.pi * f * t)
    X_f = np.sum(sinal * exponencial) * dt
    return float(np.abs(X_f) ** 2)


def dP_df(f, t, sinal, h=1e-4):
    """Aproxima P'(f) por diferenças finitas centrais de segunda ordem."""
    p_mais = periodograma_continuo(f + h, t, sinal)
    p_menos = periodograma_continuo(f - h, t, sinal)
    return (p_mais - p_menos) / (2.0 * h)


def d2P_df2(f, t, sinal, h=1e-4):
    """Aproxima P''(f) para uso no método de Newton."""
    p_mais = periodograma_continuo(f + h, t, sinal)
    p_centro = periodograma_continuo(f, t, sinal)
    p_menos = periodograma_continuo(f - h, t, sinal)
    return (p_mais - 2.0 * p_centro + p_menos) / (h ** 2)


# =====================================================================
# 3. IDENTIFICAÇÃO DE CHUTES (FFT) E REFINAMENTO DOS PICOS
# =====================================================================

def estimar_chutes_fft(t, sinal, fs, num_picos=3, f_min=10.0, f_max=1000.0):
    """Usa a FFT discreta para encontrar os picos de maior energia."""
    N = len(sinal)
    freqs_fft = np.fft.rfftfreq(N, d=1.0 / fs)
    espectro = np.abs(np.fft.rfft(sinal)) ** 2

    # Restringe à faixa de frequências relevante
    mascara = (freqs_fft >= f_min) & (freqs_fft <= f_max)
    freqs_uteis = freqs_fft[mascara]
    espectro_util = espectro[mascara]

    # Ordena as frequências com maior potência
    indices_ordenados = np.argsort(espectro_util)[::-1]
    chutes = []

    for idx in indices_ordenados:
        f_candidata = freqs_uteis[idx]
        # Evita selecionar múltiplos pontos vizinhos do mesmo pico
        if all(abs(f_candidata - c) > 5.0 for c in chutes):
            chutes.append(float(f_candidata))
        if len(chutes) >= num_picos:
            break

    return sorted(chutes)


def refinar_frequencias(t, sinal, fs, num_picos=3, metodo="newton"):
    """
    Localiza os picos do ruído refinando P'(f) = 0 a partir dos chutes da FFT.
    Retorna a lista de frequências refinadas e os históricos de iterações.
    """
    chutes = estimar_chutes_fft(t, sinal, fs, num_picos=num_picos)
    freqs_refinadas = []
    relatorios = {}

    for f0 in chutes:
        f_obj = lambda f: dP_df(f, t, sinal)
        df_obj = lambda f: d2P_df2(f, t, sinal)

        try:
            if metodo == "newton":
                f_raiz, hist = newton(f_obj, df_obj, x0=f0, eps=1e-5)
            elif metodo == "bisseccao":
                # Isola a raiz em uma janela de +/- 2 Hz em torno do chute da FFT
                f_raiz, hist = bisseccao(f_obj, a=f0 - 2.0, b=f0 + 2.0, eps=1e-5)
            elif metodo == "secante":
                f_raiz, hist = secante(f_obj, x0=f0 - 0.5, x1=f0 + 0.5, eps=1e-5)
            else:
                raise ValueError(f"Método '{metodo}' não reconhecido.")

            freqs_refinadas.append(round(f_raiz, 4))
            relatorios[f"{f0:.1f}Hz"] = hist
        except Exception as e:
            # Em caso de falha de convergência, preserva o chute inicial da FFT
            freqs_refinadas.append(round(f0, 4))
            relatorios[f"{f0:.1f}Hz"] = f"Falha: {e}"

    return sorted(freqs_refinadas), relatorios


# =========================
# BLOCO DE TESTE DIRETO
# ==========================
if __name__ == "__main__":
    caminho_dados = Path(__file__).resolve().parent.parent / "dados" / "tom3_snr10.npz"
    if caminho_dados.exists():
        dados = np.load(caminho_dados)
        t = dados["t"]
        ruidoso = dados["ruidoso"]
        fs = float(dados["fs"])
        freqs_reais = dados["freqs_ruido"]

        print(f"--- TESTANDO COM: {caminho_dados.name} ---")
        print(f"Frequências reais do ruído: {freqs_reais} Hz")

        chutes = estimar_chutes_fft(t, ruidoso, fs, num_picos=len(freqs_reais))
        print(f"Chutes iniciais da FFT:     {chutes} Hz")

        freqs_newton, _ = refinar_frequencias(t, ruidoso, fs, num_picos=len(freqs_reais), metodo="newton")
        print(f"Frequências com Newton:     {freqs_newton} Hz")
    else:
        print("Arquivo de teste não encontrado. Execute experimentos/gerar_dados.py primeiro.")
