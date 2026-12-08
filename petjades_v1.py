"""Cercador de cançons per àudio.
Calcula les empremtes i fa la cerca cada vegada que executem el codi.
No utilitza Elasticsearch.

Ús:
    python petjades_v1.py carpeta_cancons fragment.wav
"""

import os
import sys

import numpy
from scipy.io import wavfile
from scipy.ndimage import maximum_filter
from scipy.signal import resample_poly, spectrogram


def carregar_audio(cami):
    # Llegim el fitxer WAV
    frequencia, audio = wavfile.read(cami)
    audio = audio.astype(float)

    # Si l'àudio és estèreo (2 canals), en fem la mitjana per obtenir-ne un de mono
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Tots els àudios han de tenir 11.025 mostres per segon
    if frequencia != 11025:
        audio = resample_poly(audio, 11025, frequencia)

    return audio


def cercar_pics(audio):
    # L'espectrograma és una taula: files = freqüències, columnes = temps
    frequencies, temps, taula = spectrogram(
        audio,
        fs=11025,
        window="hann",
        nperseg=2048,
        noverlap=1024,
        mode="magnitude",
    )

    # Passem el volum a decibels. El valor petit evita calcular el logaritme de zero
    taula = 20 * numpy.log10(taula + 1e-10)

    # Per a cada casella, calculem el màxim de la zona de 20 × 20 del seu voltant
    maxims = maximum_filter(taula, 20)

    # Descartem els sons que queden per sota d'aquest nivell
    minim = taula.max() - 40

    pics = []
    nombre_files, nombre_columnes = taula.shape

    for columna in range(nombre_columnes):
        for fila in range(nombre_files):
            valor = taula[fila, columna]
            if valor == maxims[fila, columna] and valor > minim:
                pics.append([columna, fila])  # [temps, freqüència]

    return pics


def crear_petjades(audio):
    pics = cercar_pics(audio)
    petjades = []

    # Cada pic es combina amb fins a deu pics posteriors
    for i in range(len(pics)):
        temps1 = pics[i][0]
        frequencia1 = pics[i][1]
        nombre_parelles = 0

        for j in range(i + 1, len(pics)):
            temps2 = pics[j][0]
            frequencia2 = pics[j][1]
            distancia = temps2 - temps1

            if distancia > 0 and distancia <= 100 and nombre_parelles < 10:
                petjada = (frequencia1, frequencia2, distancia)
                petjades.append([petjada, temps1])
                nombre_parelles += 1

            # Ja no cal mirar més pics
            if distancia > 100 or nombre_parelles == 10:
                break

    return petjades


def crear_index(carpeta):
    # Diccionari: per a cada petjada, indica en quines cançons i moments apareix
    index = {}

    for fitxer in os.listdir(carpeta):
        if fitxer.endswith(".wav"):
            audio = carregar_audio(os.path.join(carpeta, fitxer))

            for petjada, temps in crear_petjades(audio):
                if petjada not in index:
                    index[petjada] = []
                index[petjada].append([fitxer, temps])

    return index


def identificar(index, fragment):
    vots = {}

    for petjada, temps_fragment in crear_petjades(fragment):
        if petjada in index:
            for canco, temps_canco in index[petjada]:
                # Calculem en quin moment de la cançó començaria el fragment
                inici = temps_canco - temps_fragment
                clau = (canco, inici)

                if clau not in vots:
                    vots[clau] = 0
                vots[clau] += 1

    # La puntuació de cada cançó és el nombre de vots del seu millor inici
    punts = {}

    for clau in vots:
        canco = clau[0]
        if canco not in punts or vots[clau] > punts[canco]:
            punts[canco] = vots[clau]

    return punts


def obtenir_punts(resultat):
    # resultat és una parella (cançó, puntuació)
    return resultat[1]


def mostrar_resultats(punts):
    if len(punts) == 0:
        print("No s'ha trobat cap coincidència")
        return

    # Ordenem de més a menys puntuació i mostrem els cinc primers resultats
    ordenats = sorted(punts.items(), key=obtenir_punts, reverse=True)

    for canco, total in ordenats[:5]:
        print(canco, "->", total, "vots")


# Aquí comença el programa
if len(sys.argv) != 3:
    print("Ús: python petjades_v1.py carpeta_cancons fragment.wav")
    sys.exit(1)

index = crear_index(sys.argv[1])
fragment = carregar_audio(sys.argv[2])
mostrar_resultats(identificar(index, fragment))
