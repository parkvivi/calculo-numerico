'''
Cria o(s) cenário(s) de áudio real e acrescenta no dados/indice.csv.

Rode DEPOIS do gerar_dados.py, porque ele reescreve o indice.csv do zero.
Cada cenário gera, no mesmo formato dos sintéticos:
    dados/<nome>.npz  -> t, limpo, ruidoso, ruido, fs, freqs_ruido, snr_db, amp_ruido, fase_ruido
    dados/<nome>_limpo.wav e dados/<nome>_ruidoso.wav (para ouvir)
'''

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src.audio import preparar_audio_real

SEED = 42

# Coloque o .wav em dados/ e ajuste o trecho.
# Os tons de ruído ficam entre 10 e 200 Hz (faixa de busca da Pessoa 1).
# Com o raizes.py antigo, use duracao_s = 1.0 (os intervalos da bissecção são fixos em Hz);
# com o raizes.py corrigido, 3 s ou mais funciona melhor.
CENARIOS_REAIS = {
    "real_snr0": {
        "wav": "dados/audio_real.wav",
        "inicio_s": 0.0,
        "duracao_s": 1.0,
        "freqs_ruido": [59.7, 120.3, 180.45],
        "snr_db": 0,
    },
}


def salvar_wav(caminho, x, fs):
    x = x / np.max(np.abs(x))
    wavfile.write(caminho, fs, (x * 32767 * 0.9).astype(np.int16))


def relativo(caminho):
    return caminho.relative_to(RAIZ).as_posix()


def main():
    pasta = RAIZ / "dados"
    caminho_indice = pasta / "indice.csv"
    if not caminho_indice.exists():
        sys.exit("dados/indice.csv não existe: rode primeiro experimentos/gerar_dados.py")

    with open(caminho_indice, newline="", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        campos = leitor.fieldnames
        # mantém os sintéticos e tira cenários reais antigos (para não duplicar)
        registros = [linha for linha in leitor if linha.get("tipo") != "real"]

    for nome, c in CENARIOS_REAIS.items():
        caminho = RAIZ / c["wav"]
        if not caminho.exists():
            print(f"{nome:18s} PULADO: {c['wav']} não encontrado")
            continue

        t, limpo, ruidoso, fs, info = preparar_audio_real(
            caminho, c["inicio_s"], c["duracao_s"], c["freqs_ruido"], c["snr_db"], seed=SEED)
        npz = pasta / f"{nome}.npz"
        wav_limpo = pasta / f"{nome}_limpo.wav"
        wav_ruidoso = pasta / f"{nome}_ruidoso.wav"

        np.savez(
            npz,
            t=t, limpo=limpo, ruidoso=ruidoso, ruido=ruidoso - limpo,
            fs=fs, freqs_ruido=np.array(c["freqs_ruido"], dtype=float), snr_db=c["snr_db"],
            amp_ruido=info["amp_ruido"], fase_ruido=info["fase_ruido"],
        )
        salvar_wav(wav_limpo, limpo, fs)
        salvar_wav(wav_ruidoso, ruidoso, fs)

        registros.append({
            "nome": nome,
            "tipo": "real",
            "arquivo_npz": relativo(npz),
            "arquivo_wav_limpo": relativo(wav_limpo),
            "arquivo_wav_ruidoso": relativo(wav_ruidoso),
            "fs": fs,
            "duracao": c["duracao_s"],
            "n_amostras": len(t),
            "n_tons": len(c["freqs_ruido"]),
            "freqs_ruido": ";".join(str(f) for f in c["freqs_ruido"]),
            "snr_db": c["snr_db"],
            "seed": SEED,
        })
        print(f"{nome:18s} ruído={c['freqs_ruido']} Hz  SNR={c['snr_db']} dB  "
              f"(áudio real, fs={fs} Hz, {len(t) / fs:.2f} s)")

    with open(caminho_indice, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(registros)
    print(f"\nÍndice atualizado: {relativo(caminho_indice)} ({len(registros)} cenários)")


if __name__ == "__main__":
    main()