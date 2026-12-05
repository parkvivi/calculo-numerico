'''
Experimento A: Abordagem numérica da remoção de ruídos de um áudio.
'''

import csv
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src.mmq import montar_matriz, mmq
from src.raizes import refinar_frequencias

from scipy.io import wavfile

METODOS = ("eqnormais", "qr")
PRECISOES = {"float32": np.float32, "float64": np.float64}


def salvar_wav(caminho, x, fs, pico_ref=None):
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float64)
    pico = pico_ref if pico_ref is not None else np.max(np.abs(x))
    y = np.clip(x / pico * 0.9, -1.0, 1.0)
    wavfile.write(caminho, int(fs), (y * 32767).astype(np.int16))

    
def experimento_a():
    with open(RAIZ / "dados" / "indice.csv", newline="", encoding="utf-8") as a:
        audios = list(csv.DictReader(a))

    for audio in audios:
        d = np.load(RAIZ / audio["arquivo_npz"])
        t, ruidoso, limpo, fs = d["t"], d["ruidoso"], d["limpo"], int(d["fs"])

        freqs, _ = refinar_frequencias(t, ruidoso, fs, num_picos=int(audio["n_tons"]), metodo="newton")
        #freqs = [float(x) for x in audio["freqs_ruido"].split(";")]

        A = montar_matriz(t, freqs)
        for metodo in METODOS:
            for precisao, dtype in PRECISOES.items():
                filtrado, coef, r = mmq(A, ruidoso, metodo, dtype)

                # TODO: acrescentar parte do Matheus!!!

                nome_arquivo = f"{audio['nome']}_{metodo}_{precisao}.wav"
                salvar_wav(RAIZ / "resultados" / "audios" / nome_arquivo, filtrado, fs, pico_ref=np.max(np.abs(limpo)))


if __name__ == "__main__":
    experimento_a()