'''
Métricas de qualidade da filtragem: SNR, RMSE e energias.
Todas comparam com o sinal limpo de referência, guardado em cada cenário.
'''
import numpy as np

from src.quadratura import energia


def snr_db(limpo, x):
    """
    Relação sinal-ruído (dB) de x em relação ao sinal limpo:
        SNR = 10·log10( média(limpo²) / média((x - limpo)²) )
    Mesma definição usada em src/sinais.py para gerar os cenários.
    """
    limpo = np.asarray(limpo, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    p_sinal = np.mean(limpo ** 2)
    p_erro = np.mean((x - limpo) ** 2)
    if p_erro == 0.0:
        return np.inf                    # remoção perfeita
    return 10.0 * np.log10(p_sinal / p_erro)


def rmse(limpo, x):
    """Raiz do erro quadrático médio entre x e o sinal limpo."""
    limpo = np.asarray(limpo, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean((x - limpo) ** 2)))


def calcular_metricas(t, limpo, ruidoso, filtrado, r_total, metodo_int="simpson"):
    """
    Métricas de um cenário filtrado.

    SNR e RMSE: antes (ruidoso) e depois (filtrado) da filtragem.
    Energias (∫ x² dt, pelo método de integração escolhido):
        E_ruido_real : energia do ruído que foi somado  (ruidoso - limpo)
        E_removida   : energia do que o filtro tirou    (r_total)
        E_residual   : energia do erro que sobrou        (filtrado - limpo)
        pct_ruido_removido = 100·(1 - E_residual / E_ruido_real)
    """
    limpo, ruidoso, filtrado, r_total = (np.asarray(v, dtype=np.float64)
                                         for v in (limpo, ruidoso, filtrado, r_total))
    dt = float(t[1] - t[0])

    def E(sinal):
        return energia(sinal, dt, metodo_int)

    E_ruido_real = E(ruidoso - limpo)
    E_residual = E(filtrado - limpo)
    snr_antes, snr_depois = snr_db(limpo, ruidoso), snr_db(limpo, filtrado)

    return {
        "snr_antes_db": snr_antes,
        "snr_depois_db": snr_depois,
        "ganho_snr_db": snr_depois - snr_antes,
        "rmse_antes": rmse(limpo, ruidoso),
        "rmse_depois": rmse(limpo, filtrado),
        "E_limpo": E(limpo),
        "E_ruidoso": E(ruidoso),
        "E_filtrado": E(filtrado),
        "E_ruido_real": E_ruido_real,
        "E_removida": E(r_total),
        "E_residual": E_residual,
        "pct_ruido_removido": 100.0 * (1.0 - E_residual / E_ruido_real),
    }