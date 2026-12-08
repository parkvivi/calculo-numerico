'''
Preparação de áudio real para o pipeline:
carregar o .wav, cortar um trecho, normalizar e somar ruído tonal com SNR conhecida.
'''
import numpy as np
from scipy.io import wavfile

def carregar_wav(caminho):
    """
    Lê um .wav e devolve (fs, x) com x em float64, mono e na faixa [-1, 1].
    Aceita int16, int32, uint8 e float; estéreo vira mono pela média dos canais.
    """
    fs, dados = wavfile.read(caminho)
    x = dados.astype(np.float64)

    if dados.dtype == np.int16:
        x /= 32768.0
    elif dados.dtype == np.int32:
        x /= 2.0 ** 31
    elif dados.dtype == np.uint8:
        x = (x - 128.0) / 128.0
    # float32/float64: já vem em [-1, 1]

    if x.ndim == 2:
        x = x.mean(axis=1)
    return int(fs), x


def cortar(x, fs, inicio_s, duracao_s):
    """Recorta o trecho [inicio_s, inicio_s + duracao_s) do sinal."""
    i0 = int(round(inicio_s * fs))
    n = int(round(duracao_s * fs))
    if i0 < 0 or i0 + n > len(x):
        raise ValueError(f"Trecho fora do áudio: o arquivo tem {len(x) / fs:.2f} s.")
    return x[i0:i0 + n]


def normalizar(x):
    """
    Tira o nível DC (média) e escala para pico 1.
    O DC sai porque o modelo de ruído (senos e cossenos) não tem termo constante.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    pico = np.max(np.abs(x))
    if pico == 0.0:
        raise ValueError("Trecho de áudio em silêncio.")
    return x / pico


def adicionar_ruido_tonal(limpo, t, freqs_ruido, snr_db, rng):
    """
    Soma tons de ruído a um sinal limpo com a SNR pedida.

    Mesma receita do gerar_sinal (src/sinais.py): amplitude sorteada em [0,5; 1,5],
    fase em [0; 2π) e escala para SNR = 10*log10(potência_limpo / potência_ruído).
    Retorna (ruidoso, info) com as amplitudes finais e as fases de cada tom.
    """
    ruido = np.zeros_like(limpo)
    amps, fases = [], []
    for f in freqs_ruido:
        amp = rng.uniform(0.5, 1.5)
        fase = rng.uniform(0, 2 * np.pi)
        ruido += amp * np.sin(2 * np.pi * f * t + fase)
        amps.append(amp)
        fases.append(fase)

    pot_limpo = np.mean(limpo ** 2)
    pot_ruido = np.mean(ruido ** 2)
    escala = np.sqrt(pot_limpo / (pot_ruido * 10 ** (snr_db / 10)))

    info = {"amp_ruido": escala * np.array(amps), "fase_ruido": np.array(fases)}
    return limpo + escala * ruido, info


def preparar_audio_real(caminho_wav, inicio_s, duracao_s, freqs_ruido, snr_db, seed=42):
    """
    Monta um cenário a partir de um áudio real.

    Retorna t, limpo, ruidoso, fs e info (amplitudes e fases do ruído somado).
    O ruído segue a mesma receita dos cenários sintéticos (adicionar_ruido_tonal),
    então a definição de SNR é idêntica.
    """
    fs, x = carregar_wav(caminho_wav)
    limpo = normalizar(cortar(x, fs, inicio_s, duracao_s))
    t = np.arange(len(limpo)) / fs

    rng = np.random.default_rng(seed)
    ruidoso, info = adicionar_ruido_tonal(limpo, t, np.asarray(freqs_ruido, dtype=float), snr_db, rng)
    return t, limpo, ruidoso, fs, info