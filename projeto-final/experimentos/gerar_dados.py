"""
Gera os sinais sintéticos de base do projeto e salva em dados/.

Cada cenário gera:
    dados/<nome>.npz  -> t, limpo, ruidoso, ruido, fs, freqs_ruido, snr_db
    dados/<nome>_limpo.wav e dados/<nome>_ruidoso.wav (para ouvir)

Relatório dos áudios/arquivos criados salvo em dados/indice.csv
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src.sinais import gerar_sinal

FS = 8000
DURACAO = 1.0
SEED = 42

CENARIOS = {
    "tom1_snr20": ([60], 20),
    "tom1_snr10": ([60], 10),
    "tom1_snr0": ([60], 0),
    "tom3_snr10": ([60, 120, 180], 10),
    "tom3_snr0": ([60, 120, 180], 0),
    "tom3_snr_neg5": ([60, 120, 180], -5),
    "tom2_nao_inteiro": ([59.7, 143.3], 5),
}

CAMPOS_INDICE = [
    "nome", "tipo", "arquivo_npz", "arquivo_wav_limpo", "arquivo_wav_ruidoso",
    "fs", "duracao", "n_amostras", "n_tons", "freqs_ruido", "snr_db", "seed",
]


def salvar_wav(caminho, x, fs):
    x = x / np.max(np.abs(x))
    wavfile.write(caminho, fs, (x * 32767 * 0.9).astype(np.int16))


def relativo(caminho):
    """Caminho relativo à raiz do projeto, com '/' (funciona em qualquer SO)."""
    return caminho.relative_to(RAIZ).as_posix()


def salvar_indice(registros, caminho):
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=CAMPOS_INDICE)
        escritor.writeheader()
        escritor.writerows(registros)


def main():
    pasta = RAIZ / "dados"
    pasta.mkdir(exist_ok=True)
    registros = []

    for nome, (freqs, snr_db) in CENARIOS.items():
        t, limpo, ruidoso = gerar_sinal(FS, DURACAO, freqs, snr_db, seed=SEED)
        npz = pasta / f"{nome}.npz"
        wav_limpo = pasta / f"{nome}_limpo.wav"
        wav_ruidoso = pasta / f"{nome}_ruidoso.wav"

        np.savez(
            npz,
            t=t, limpo=limpo, ruidoso=ruidoso, ruido=ruidoso - limpo,
            fs=FS, freqs_ruido=np.array(freqs, dtype=float), snr_db=snr_db,
        )
        salvar_wav(wav_limpo, limpo, FS)
        salvar_wav(wav_ruidoso, ruidoso, FS)

        registros.append({
            "nome": nome,
            "tipo": "sintetico",
            "arquivo_npz": relativo(npz),
            "arquivo_wav_limpo": relativo(wav_limpo),
            "arquivo_wav_ruidoso": relativo(wav_ruidoso),
            "fs": FS,
            "duracao": DURACAO,
            "n_amostras": len(t),
            "n_tons": len(freqs),
            "freqs_ruido": ";".join(str(f) for f in freqs),
            "snr_db": snr_db,
            "seed": SEED,
        })
        print(f"{nome:18s} ruído={freqs} Hz  SNR={snr_db} dB")

    salvar_indice(registros, pasta / "indice.csv")
    print(f"\nÍndice salvo em {relativo(pasta / 'indice.csv')} ({len(registros)} cenários)")


if __name__ == "__main__":
    main()