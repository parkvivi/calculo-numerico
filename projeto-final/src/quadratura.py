'''
Integração numérica: regra dos Trapézios e regra de Simpson (compostas).
Usada para calcular a energia de um sinal, E = ∫ x(t)² dt, e para validar
os métodos contra valores analíticos.
'''
import numpy as np

# ========================================
# 1. MÉTODOS DE INTEGRAÇÃO (AMOSTRAS)
# ========================================

def trapezio(y, h):
    """
    Regra dos Trapézios composta para amostras igualmente espaçadas.

    y : n+1 amostras f(x_0), ..., f(x_n)
    h : espaçamento entre as amostras

    I ≈ h * [y_0/2 + y_1 + ... + y_(n-1) + y_n/2]
    Exata para retas; erro O(h²).
    """
    y = np.asarray(y, dtype=np.float64)
    if len(y) < 2:
        raise ValueError("Trapézios precisa de pelo menos 2 amostras.")
    return h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1])


def _simpson_1_3(y, h):
    """Simpson 1/3 composto (número PAR de subintervalos)."""
    return h / 3.0 * (y[0] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-1:2]) + y[-1])


def _simpson_3_8(y, h):
    """Simpson 3/8 simples (exatamente 3 subintervalos, 4 amostras)."""
    return 3.0 * h / 8.0 * (y[0] + 3.0 * y[1] + 3.0 * y[2] + y[3])


def simpson(y, h):
    """
    Regra de Simpson composta para amostras igualmente espaçadas.

    - n par: Simpson 1/3 em todo o intervalo;
    - n ímpar: Simpson 1/3 nos primeiros n-3 subintervalos e
      Simpson 3/8 nos 3 últimos (os dois têm erro O(h⁴)).

    Exata para polinômios de grau ≤ 3; erro O(h⁴).
    """
    y = np.asarray(y, dtype=np.float64)
    n = len(y) - 1                      # número de subintervalos
    if n < 2:
        raise ValueError("Simpson precisa de pelo menos 2 subintervalos.")
    if n % 2 == 0:
        return _simpson_1_3(y, h)
    if n == 3:
        return _simpson_3_8(y, h)
    return _simpson_1_3(y[:n - 2], h) + _simpson_3_8(y[n - 3:], h)


METODOS = {"trapezio": trapezio, "simpson": simpson}


def integrar(y, h, metodo="simpson"):
    """Integra amostras y (espaçamento h) com o método escolhido."""
    if metodo not in METODOS:
        raise ValueError(f"Método '{metodo}' não reconhecido. Use {list(METODOS)}.")
    return METODOS[metodo](y, h)


def integrar_funcao(f, a, b, n, metodo="simpson"):
    """Amostra f em n+1 pontos de [a, b] e integra (usado no estudo de convergência)."""
    x = np.linspace(a, b, n + 1)
    return integrar(f(x), (b - a) / n, metodo)


# ========================================
# 2. ENERGIA DE UM SINAL
# ========================================

def energia(x, dt, metodo="simpson", periodico=False):
    """
    Energia do sinal amostrado: E = ∫ x(t)² dt.

    periodico=False: integra de t_0 até t_(N-1) (só as amostras que existem).
    periodico=True : acrescenta x(T) = x(0) no fim e integra de 0 até T = N·dt.
                     Use só quando o sinal tem período igual à duração
                     (ex.: sinal limpo dos cenários sintéticos).
    """
    x2 = np.asarray(x, dtype=np.float64) ** 2
    if periodico:
        x2 = np.append(x2, x2[0])
    return integrar(x2, dt, metodo)


# ========================================
# 3. VALORES ANALÍTICOS (PARA VALIDAÇÃO)
# ========================================

def _int_cos(omega, fase, L):
    """∫_0^L cos(omega·t + fase) dt (com o caso omega = 0)."""
    if abs(omega) < 1e-12:
        return L * np.cos(fase)
    return (np.sin(omega * L + fase) - np.sin(fase)) / omega


def energia_analitica_senoides(freqs, coef_sen, coef_cos, L):
    """
    Energia exata de r(t) = Σ_k [a_k sen(2π f_k t) + b_k cos(2π f_k t)] em [0, L].

    Vale para QUALQUER conjunto de frequências (inclusive não inteiras), pois
    inclui os termos cruzados. Usada para validar a integral de r_total(t),
    o ruído reconstruído pela Pessoa 2 (coef = [a1, b1, a2, b2, ...]).
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    a = np.asarray(coef_sen, dtype=np.float64)
    b = np.asarray(coef_cos, dtype=np.float64)

    # Escreve cada termo como R_k sen(ω_k t + φ_k)
    R = np.hypot(a, b)
    phi = np.arctan2(b, a)
    w = 2 * np.pi * freqs

    E = 0.0
    for i in range(len(freqs)):
        for j in range(len(freqs)):
            # sen(A)sen(B) = [cos(A - B) - cos(A + B)] / 2
            E += 0.5 * R[i] * R[j] * (_int_cos(w[i] - w[j], phi[i] - phi[j], L)
                                      - _int_cos(w[i] + w[j], phi[i] + phi[j], L))
    return E


def energia_analitica_limpo(C, T, freqs_sinal=(220.0, 440.0, 660.0, 880.0)):
    """
    Energia exata do sinal limpo de src/sinais.py em [0, T]:
        limpo(t) = C · [0.7 + 0.3 sen(2π·3t)] · Σ_k (1/(k+1)) sen(2π f_k t + φ_k)

    O envelope transforma cada seno em três (f_k e f_k ± 3 Hz). Se todas essas
    frequências completam um número inteiro de períodos em T (ex.: T = 1 s),
    os termos cruzados se anulam e as fases não importam:
        E = (T/2) · C² · (0.7² + 2·0.15²) · Σ_k 1/(k+1)²
    """
    soma = sum(1.0 / (k + 1) ** 2 for k in range(len(freqs_sinal)))
    return 0.5 * T * C ** 2 * (0.7 ** 2 + 2 * 0.15 ** 2) * soma


if __name__ == "__main__":
    # teste: energia de x(t) = 2 sen(2π·5t) em [0; 1,03], cujo valor exato é conhecido
    A, f, T = 2.0, 5.0, 1.03
    exato = A ** 2 * (T / 2 - np.sin(4 * np.pi * f * T) / (8 * np.pi * f))
    x2 = lambda t: (A * np.sin(2 * np.pi * f * t)) ** 2

    print(f"valor exato: {exato:.12f}")
    for n in (64, 128, 256, 129):
        et = abs(integrar_funcao(x2, 0, T, n, "trapezio") - exato)
        es = abs(integrar_funcao(x2, 0, T, n, "simpson") - exato)
        print(f"n = {n:4d}   erro Trapézios = {et:.3e}   erro Simpson = {es:.3e}")
    print("Esperado: ao dobrar n, o erro cai ~4x nos Trapézios e ~16x no Simpson.")