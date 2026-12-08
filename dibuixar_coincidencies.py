"""Dibuixa les coincidències entre una cançó i un fragment.

Ús:
    python dibuixar_coincidencies.py canco.wav fragment.wav [imatge.png]

Cada punt del gràfic és una tripleta (freqüència1, freqüència2, distància)
que apareix tant a la cançó com al fragment.
    Eix horitzontal: moment de la cançó on apareix la tripleta.
    Eix vertical:    moment del fragment on apareix la tripleta.

Si el fragment és d'aquesta cançó, els punts formen una recta ascendent.
Si no ho és, els punts queden dispersos.
"""
import sys

import matplotlib
matplotlib.use("Agg")  # per guardar imatges sense obrir finestres
import matplotlib.pyplot as plt
import numpy
from scipy.io import wavfile
from scipy.ndimage import maximum_filter
from scipy.signal import resample_poly, spectrogram

# Cada columna de l'espectrograma avança 2048 - 1024 = 1024 mostres,
# que són 1024 / 11025 segons. Ho fem servir per passar columnes a segons.
SEGONS_PER_COLUMNA = 1024 / 11025


def carregar_audio(ruta):
    # Llegim l'arxiu WAV
    frequencia, audio = wavfile.read(ruta)
    audio = audio.astype(float)

    # Si és estèreo (2 canals), fem la mitjana per tenir-ne només 1
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Tots els àudios han de tenir 11025 mostres per segon
    if frequencia != 11025:
        audio = resample_poly(audio, 11025, frequencia)

    return audio


def buscar_pics(audio):
    # L'espectrograma és una taula: files = freqüències, columnes = temps
    frequencies, temps, taula = spectrogram(
        audio, fs=11025, window="hann", nperseg=2048, noverlap=1024,
        mode="magnitude")

    # Passem el volum a decibels (sumem 1e-10 per no fer el log de 0)
    taula = 20 * numpy.log10(taula + 1e-10)

    # Per a cada casella, el valor màxim de la zona 20x20 que l'envolta
    maxims = maximum_filter(taula, 20)

    # Els sons per sota d'aquest volum no ens interessen
    minim = taula.max() - 40

    pics = []
    nombre_files, nombre_columnes = taula.shape

    for columna in range(nombre_columnes):
        for fila in range(nombre_files):
            valor = taula[fila, columna]
            if valor == maxims[fila, columna] and valor > minim:
                pics.append([columna, fila])  # [temps, freqüència]

    return pics


def crear_empremtes(audio):
    pics = buscar_pics(audio)
    empremtes = []

    # Cada pic s'ajunta amb els 10 pics següents
    for i in range(len(pics)):
        temps1 = pics[i][0]
        frequencia1 = pics[i][1]
        parelles = 0

        for j in range(i + 1, len(pics)):
            temps2 = pics[j][0]
            frequencia2 = pics[j][1]
            distancia = temps2 - temps1

            if distancia > 0 and distancia <= 100 and parelles < 10:
                empremta = (frequencia1, frequencia2, distancia)
                empremtes.append([empremta, temps1])
                parelles = parelles + 1

            # Ja no cal mirar més pics
            if distancia > 100 or parelles == 10:
                break

    return empremtes


def trobar_coincidencies(empremtes_canco, empremtes_fragment):
    # Diccionari: per a cada empremta, en quins moments apareix a la cançó
    moments_canco = {}

    for empremta, temps in empremtes_canco:
        if empremta not in moments_canco:
            moments_canco[empremta] = []
        moments_canco[empremta].append(temps)

    # Per a cada empremta del fragment que també és a la cançó,
    # guardem el parell (moment a la cançó, moment al fragment)
    temps_canco = []
    temps_fragment = []

    for empremta, temps_f in empremtes_fragment:
        if empremta in moments_canco:
            for temps_c in moments_canco[empremta]:
                temps_canco.append(temps_c * SEGONS_PER_COLUMNA)
                temps_fragment.append(temps_f * SEGONS_PER_COLUMNA)

    return temps_canco, temps_fragment


def comptar_vots_millor_inici(temps_canco, temps_fragment):
    # Cada coincidència vota per un inici: moment cançó - moment fragment.
    # Arrodonim a dècimes de segon perquè els vots propers s'ajuntin.
    vots = {}

    for i in range(len(temps_canco)):
        inici = round(temps_canco[i] - temps_fragment[i], 1)
        if inici not in vots:
            vots[inici] = 0
        vots[inici] = vots[inici] + 1

    if len(vots) == 0:
        return 0, 0

    millor_inici = max(vots, key=vots.get)
    return millor_inici, vots[millor_inici]


def dibuixar(temps_canco, temps_fragment, durada_canco, durada_fragment,
             nom_imatge):
    figura, eixos = plt.subplots(figsize=(10, 6))

    eixos.scatter(temps_canco, temps_fragment, s=6, color="tab:blue")

    # Mostrem tota la durada de la cançó i del fragment
    eixos.set_xlim(0, durada_canco)
    eixos.set_ylim(0, durada_fragment)

    eixos.set_title("Coincidències entre la cançó i el fragment")
    eixos.set_xlabel("Temps de la cançó (s)")
    eixos.set_ylabel("Temps del fragment (s)")
    eixos.grid(alpha=0.3)

    figura.tight_layout()
    figura.savefig(nom_imatge, dpi=150)
    plt.close(figura)


# Aquí comença el programa
if len(sys.argv) != 3 and len(sys.argv) != 4:
    print("Ús: python dibuixar_coincidencies.py canco.wav fragment.wav "
          "[imatge.png]")
    sys.exit(1)

nom_imatge = "coincidencies.png"
if len(sys.argv) == 4:
    nom_imatge = sys.argv[3]

canco = carregar_audio(sys.argv[1])
fragment = carregar_audio(sys.argv[2])

empremtes_canco = crear_empremtes(canco)
empremtes_fragment = crear_empremtes(fragment)

temps_canco, temps_fragment = trobar_coincidencies(
    empremtes_canco, empremtes_fragment)

durada_canco = len(canco) / 11025
durada_fragment = len(fragment) / 11025

dibuixar(temps_canco, temps_fragment, durada_canco, durada_fragment,
         nom_imatge)

inici, vots = comptar_vots_millor_inici(temps_canco, temps_fragment)

print("Empremtes del fragment:", len(empremtes_fragment))
print("Coincidències trobades:", len(temps_canco))
print("Inici més votat:", inici, "s, amb", vots, "vots")
print("Imatge guardada:", nom_imatge)