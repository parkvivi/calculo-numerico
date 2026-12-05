'''
Implementação do Método dos Mínimos Quadrados utilizando:
    - Equações normais e QR;
    - Precisão simples (float32) e precisão dupla (float64).
'''

import numpy as np


freqs_simuladas = [60, 120, 180]


def substituicao_regressiva(R, c, dtype):
    '''Substituição regressiva.'''
    n = len(c)
    x = np.zeros(n, dtype=dtype)

    for i in range(n - 1, -1, -1):
        x[i] = (c[i] - R[i, i+1:] @ x[i+1:]) / R[i, i]
    
    return x


def gauss_pivoteamento(A, b, dtype=np.float64):
    """Eliminação de Gauss com pivotamento parcial."""
    M = np.array(A, dtype=dtype)
    rhs = np.array(b, dtype=dtype)
    n = len(rhs)

    for k in range(n - 1):
        p = k + np.argmax(np.abs(M[k:, k]))
        
        if p != k:
            M[[k, p]] = M[[p, k]]
            rhs[[k, p]] = rhs[[p, k]]

        for i in range(k + 1, n):
            fator = M[i, k] / M[k, k]
            M[i, k:] = M[i, k:] - fator * M[k, k:]
            rhs[i] = rhs[i] - fator * rhs[k]

    x = substituicao_regressiva(M, rhs, dtype)

    return x


def eq_normais(A, y, dtype):
    '''Resolução do MMQ com Equações Normais.'''

    A = np.asarray(A, dtype=dtype)
    y = np.asarray(y, dtype=dtype)

    return gauss_pivoteamento(A.T @ A, A.T @ y, dtype)


def qr(A, y, dtype=np.float64):
    '''Resolução do MMQ por decomposição QR: R x = Q^T y.'''
    R = np.array(A, dtype=dtype)
    c = np.array(y, dtype=dtype)
    m, n = R.shape

    for k in range(n):
        x = R[k:, k].copy()
        s = 1 if x[0] >= 0 else -1
        v = x.copy()
        v[0] += s * np.linalg.norm(x)
        nv = np.linalg.norm(v)

        if nv == 0:
            continue

        v /= nv
        R[k:, k:] -= 2 * np.outer(v, v @ R[k:, k:])
        c[k:] -= 2 * v * (v @ c[k:])
    
    return substituicao_regressiva(R[:n, :n], c[:n], dtype)


def mmq(A, s_ruidoso, metodo="eqnormais", dtype=np.float64):
    '''Modelagem do Método dos Mínimos Quadrados.'''
    if metodo == "qr":
        coef = qr(A, s_ruidoso, dtype)
    elif metodo == "eqnormais":
        coef = eq_normais(A, s_ruidoso, dtype)
    else:
        raise TypeError("O método de resolução do MMQ deve ser 'eqnormais' ou 'qr'.")

    r_reconstruido = A.astype(dtype) @ coef
    s_filtrado = np.asarray(s_ruidoso, dtype=dtype) - r_reconstruido

    return s_filtrado, coef, r_reconstruido


def montar_matriz(t, freqs):
    A = []
    for f in freqs:
        A.append(np.sin(2 * np.pi * f * t))
        A.append(np.cos(2 * np.pi * f * t))

    return np.column_stack(A) 


if __name__ == "__main__":
    # teste
    d = np.load("dados/tom3_snr0.npz")
    t, ruidoso, limpo = d["t"], d["ruidoso"], d["limpo"]

    A = montar_matriz(t, freqs_simuladas)

    for metodo in ("eqnormais", "qr"):
        for precisao in (np.float64, np.float32):
            filtrado, coef, r = mmq(A, ruidoso, metodo, precisao)
            erro = filtrado.astype(np.float64) - limpo
            snr = 10 * np.log10(np.mean(limpo ** 2) / np.mean(erro ** 2))
            print(f"{metodo:10s} {np.dtype(precisao).name:8s} SNR = {snr:6.1f} dB")