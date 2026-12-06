"""Dibuixa l'espectrograma d'un àudio i els seus pics locals.

Ús:
    python dibuixar_pics.py audio.wav

Genera tres imatges:
    espectrograma.png  només l'espectrograma, sense eixos
    pics.png          només els pics, amb el fons transparent
    superposat.png    espectrograma i pics junts, amb eixos i títols

espectrograma.png i pics.png tenen exactament la mateixa mida i escala.
Per això, es poden superposar a PowerPoint (primer l'espectrograma i després
els pics) i encaixaran perfectament.
"""

import sys

import matplotlib
matplotlib.use("Agg")  # Desa les imatges sense obrir finestres.
import matplotlib.pyplot as plt
import numpy
from scipy.io import wavfile
from scipy.ndimage import maximum_filter
from scipy.signal import resample_poly, spectrogram


FREQUENCIA_MOSTREIG = 11025


def carregar_audio(cami):
    """Llegeix un WAV, el converteix a mono i el deixa a 11025 Hz."""
    frequencia, audio = wavfile.read(cami)
    audio = audio.astype(float)

    # Si l'àudio és estèreo, fem la mitjana dels dos canals.
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Tots els àudios han de tenir la mateixa freqüència de mostreig.
    if frequencia != FREQUENCIA_MOSTREIG:
        audio = resample_poly(audio, FREQUENCIA_MOSTREIG, frequencia)

    return audio


def calcular_espectrograma(audio):
    """Calcula l'espectrograma amb la mateixa configuració que huellas.py."""
    frequencies, instants, taula = spectrogram(
        audio,
        fs=FREQUENCIA_MOSTREIG,
        window="hann",
        nperseg=2048,
        noverlap=1024,
        mode="magnitude",
    )

    # Passem el volum a decibels. El valor petit evita calcular logaritmes de 0.
    taula = 20 * numpy.log10(taula + 1e-10)

    return frequencies, instants, taula


def cercar_pics(taula):
    """Troba els pics locals que superen el llindar de volum."""
    # Per cada cel·la, calculem el màxim de la zona de 20 x 20 que l'envolta.
    maxims_locals = maximum_filter(taula, 20)

    # Descartem els sons que estan més de 40 dB per sota del màxim.
    llindar = taula.max() - 40

    pics = []
    nombre_files, nombre_columnes = taula.shape

    for columna in range(nombre_columnes):
        for fila in range(nombre_files):
            volum = taula[fila, columna]

            if volum == maxims_locals[fila, columna] and volum > llindar:
                # Cada pic es representa com [instant, freqüència].
                pics.append([columna, fila])

    return pics


def dibuixar_espectrograma(eixos, frequencies, instants, taula):
    """Dibuixa l'espectrograma als eixos indicats."""
    # extent indica els valors reals que corresponen als marges de la imatge.
    limits_grafica = [instants[0], instants[-1], frequencies[0], frequencies[-1]]
    eixos.imshow(
        taula,
        origin="lower",
        aspect="auto",
        extent=limits_grafica,
        cmap="magma",
    )


def dibuixar_pics(eixos, frequencies, instants, pics):
    """Dibuixa els pics en segons i hertzs."""
    segons = []
    hertzs = []

    for columna, fila in pics:
        segons.append(instants[columna])
        hertzs.append(frequencies[fila])

    eixos.scatter(
        segons,
        hertzs,
        s=25,
        color="cyan",
        edgecolors="black",
        linewidths=0.5,
    )


def posar_limits(eixos, frequencies, instants):
    """Aplica els mateixos límits a totes les imatges perquè encaixin."""
    eixos.set_xlim(instants[0], instants[-1])
    eixos.set_ylim(frequencies[0], frequencies[-1])


def desar_sense_eixos(nom_fitxer, frequencies, instants, taula, pics, elements):
    """Desa una imatge sense marges ni eixos."""
    figura = plt.figure(figsize=(12, 6))
    eixos = figura.add_axes([0, 0, 1, 1])
    eixos.axis("off")

    if "espectrograma" in elements:
        dibuixar_espectrograma(eixos, frequencies, instants, taula)

    if "pics" in elements:
        dibuixar_pics(eixos, frequencies, instants, pics)

    posar_limits(eixos, frequencies, instants)

    # Si només dibuixem els pics, el fons és transparent.
    nomes_pics = elements == ["pics"]
    figura.savefig(nom_fitxer, dpi=150, transparent=nomes_pics)
    plt.close(figura)


def desar_amb_eixos(nom_fitxer, frequencies, instants, taula, pics):
    """Desa l'espectrograma i els pics amb títol i eixos."""
    figura, eixos = plt.subplots(figsize=(12, 6))

    dibuixar_espectrograma(eixos, frequencies, instants, taula)
    dibuixar_pics(eixos, frequencies, instants, pics)
    posar_limits(eixos, frequencies, instants)

    eixos.set_title("Espectrograma i pics locals")
    eixos.set_xlabel("Temps (s)")
    eixos.set_ylabel("Freqüència (Hz)")

    figura.tight_layout()
    figura.savefig(nom_fitxer, dpi=150)
    plt.close(figura)


def main():
    """Llegeix l'àudio, calcula els pics i desa les tres imatges."""
    if len(sys.argv) != 2:
        print("Ús: python dibuixar_pics.py audio.wav")
        return 1

    audio = carregar_audio(sys.argv[1])
    frequencies, instants, taula = calcular_espectrograma(audio)
    pics = cercar_pics(taula)

    # Es mantenen els noms de sortida perquè els gràfics existents els fan servir.
    desar_sense_eixos(
        "espectrograma.png", frequencies, instants, taula, pics, ["espectrograma"]
    )
    desar_sense_eixos("pics.png", frequencies, instants, taula, pics, ["pics"])
    desar_amb_eixos("superposat.png", frequencies, instants, taula, pics)

    print("Pics trobats:", len(pics))
    print("Imatges desades: espectrograma.png, pics.png, superposat.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
