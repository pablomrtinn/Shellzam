"""Funcions compartides per indexar cançons i cercar-hi fragments."""

import hashlib
import os

import numpy
from scipy.io import wavfile
from scipy.ndimage import maximum_filter
from scipy.signal import resample_poly, spectrogram


FREQUENCIA_MOSTREIG = 11025
MIDA_LOT_CONSULTA = 1000


def carregar_audio(cami):
    """Llegeix un WAV, el converteix a mono i el deixa a 11025 Hz."""
    frequencia, audio = wavfile.read(cami)
    audio = audio.astype(float)

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if frequencia != FREQUENCIA_MOSTREIG:
        audio = resample_poly(audio, FREQUENCIA_MOSTREIG, frequencia)

    return audio


def cercar_pics(audio):
    """Troba els màxims locals de volum al llarg del temps i les freqüències."""
    _, _, espectre = spectrogram(
        audio,
        fs=FREQUENCIA_MOSTREIG,
        window="hann",
        nperseg=2048,
        noverlap=1024,
        mode="magnitude",
    )

    # Passem els valors a decibels; el nombre petit evita el logaritme de zero.
    espectre = 20 * numpy.log10(espectre + 1e-10)
    maxims_locals = maximum_filter(espectre, 20)
    llindar = espectre.max() - 40

    pics = []
    nombre_frequencies, nombre_instants = espectre.shape

    for instant in range(nombre_instants):
        for frequencia in range(nombre_frequencies):
            volum = espectre[frequencia, instant]

            if volum == maxims_locals[frequencia, instant] and volum > llindar:
                # Cada pic es representa com [instant, freqüència].
                pics.append([instant, frequencia])

    return pics


def crear_petjades(audio):
    """Combina pics pròxims en petjades i n'indica l'instant inicial."""
    pics = cercar_pics(audio)
    petjades = []

    for posicio_pic, (instant1, frequencia1) in enumerate(pics):
        nombre_parelles = 0
        pics_posterior = pics[posicio_pic + 1:]

        # Cada pic es combina amb fins a 10 pics posteriors, a 100 columnes
        # com a màxim. Això manté la mateixa lògica que el programa original.
        for instant2, frequencia2 in pics_posterior:
            distancia = instant2 - instant1

            if distancia > 0 and distancia <= 100 and nombre_parelles < 10:
                petjada = (frequencia1, frequencia2, distancia)
                petjades.append((petjada, instant1))
                nombre_parelles += 1

            if distancia > 100 or nombre_parelles == 10:
                break

    return petjades


def convertir_petjada_a_text(petjada):
    """Converteix les dues freqüències i la distància en una clau de text."""
    return "{}:{}:{}".format(*petjada)


def connectar_elasticsearch(url):
    """Connecta amb Elasticsearch i comprova que respongui."""
    try:
        from elasticsearch import Elasticsearch
    except ImportError as error:
        raise RuntimeError(
            "No hi ha instal·lat el client d'Elasticsearch. "
            "Instal·la'l amb: python -m pip install elasticsearch"
        ) from error

    client = Elasticsearch(url)
    if not client.ping():
        raise RuntimeError(
            "No es pot connectar amb Elasticsearch a {}. "
            "Comprova que el servei estigui iniciat i que la URL sigui correcta.".format(url)
        )

    return client


def assegurar_index(client, nom_index):
    """Crea l'índex, si cal, amb els camps que necessita el cercador."""
    if client.indices.exists(index=nom_index):
        return

    # Es conserven els noms dels camps per continuar fent servir l'índex existent.
    client.indices.create(
        index=nom_index,
        mappings={
            "properties": {
                "huella": {"type": "keyword"},
                "cancion": {"type": "keyword"},
                "tiempo": {"type": "integer"},
            }
        },
    )


def crear_documents(nom_index, nom_fitxer, petjades):
    """Converteix les petjades en documents que Elasticsearch pot desar."""
    for posicio, (petjada, instant) in enumerate(petjades):
        # Cada aparició té un identificador propi, encara que la petjada es repeteixi.
        identificador = hashlib.sha256(
            "{}:{}".format(nom_fitxer, posicio).encode("utf-8")
        ).hexdigest()

        yield {
            "_index": nom_index,
            "_id": identificador,
            "_source": {
                "huella": convertir_petjada_a_text(petjada),
                "cancion": nom_fitxer,
                "tiempo": int(instant),
            },
        }


def indexar_cancons(client, nom_index, carpeta):
    """Calcula i desa a Elasticsearch les petjades dels WAV d'una carpeta."""
    from elasticsearch import helpers

    if not os.path.isdir(carpeta):
        raise RuntimeError("No existeix la carpeta de cançons: {}".format(carpeta))

    assegurar_index(client, nom_index)

    fitxers_wav = sorted(
        nom_fitxer
        for nom_fitxer in os.listdir(carpeta)
        if nom_fitxer.lower().endswith(".wav")
    )

    if not fitxers_wav:
        print("No s'han trobat fitxers WAV a {}".format(carpeta))
        return

    for nom_fitxer in fitxers_wav:
        cami_fitxer = os.path.join(carpeta, nom_fitxer)
        print("Indexant {}...".format(nom_fitxer))

        # En actualitzar una cançó, esborrem primer les seves petjades anteriors.
        client.delete_by_query(
            index=nom_index,
            query={"term": {"cancion": nom_fitxer}},
            refresh=False,
            conflicts="proceed",
        )

        audio = carregar_audio(cami_fitxer)
        petjades = crear_petjades(audio)

        if petjades:
            documents = crear_documents(nom_index, nom_fitxer, petjades)
            helpers.bulk(client, documents, refresh=False)

        print("  S'han desat {} petjades".format(len(petjades)))

    client.indices.refresh(index=nom_index)
    print("Índex preparat: {}".format(nom_index))


def cercar_fragment(client, nom_index, cami_fragment):
    """Cerca les petjades del fragment i compta els vots per cançó i posició."""
    from elasticsearch import helpers

    if not client.indices.exists(index=nom_index):
        raise RuntimeError(
            "L'índex '{}' no existeix. Executa primer l'ordre indexar.".format(nom_index)
        )

    audio = carregar_audio(cami_fragment)
    petjades_fragment = crear_petjades(audio)
    vots = {}
    petjades_uniques = set()
    instants_fragment = {}

    # Cerquem cada petjada una vegada, però guardem tots els instants perquè
    # cada aparició del fragment continuï comptant com un vot.
    for petjada, instant in petjades_fragment:
        clau_petjada = convertir_petjada_a_text(petjada)
        petjades_uniques.add(clau_petjada)
        instants_fragment.setdefault(clau_petjada, []).append(instant)

    petjades_uniques = sorted(petjades_uniques)

    # Consultem Elasticsearch en grups per no enviar una consulta massa gran.
    for inici_lot in range(0, len(petjades_uniques), MIDA_LOT_CONSULTA):
        final_lot = inici_lot + MIDA_LOT_CONSULTA
        lot = petjades_uniques[inici_lot:final_lot]
        consulta = {"query": {"terms": {"huella": lot}}}

        documents_trobats = helpers.scan(
            client,
            index=nom_index,
            query=consulta,
            _source=["huella", "cancion", "tiempo"],
        )

        for resultat in documents_trobats:
            document = resultat["_source"]
            clau_petjada = document["huella"]

            # La diferència entre els instants estima on comença el fragment
            # dins de la cançó. Les coincidències al mateix lloc sumen vots.
            for instant_fragment in instants_fragment[clau_petjada]:
                inici_fragment = document["tiempo"] - instant_fragment
                clau_vot = (document["cancion"], inici_fragment)
                vots[clau_vot] = vots.get(clau_vot, 0) + 1

    # De cada cançó, ens quedem amb el resultat del punt d'inici més votat.
    punts = {}
    for (nom_canco, _), total_vots in vots.items():
        if nom_canco not in punts or total_vots > punts[nom_canco]:
            punts[nom_canco] = total_vots

    mostrar_resultats(punts)


def mostrar_resultats(punts):
    """Mostra les cinc cançons que han obtingut més vots."""
    if not punts:
        print("No s'ha trobat cap coincidència")
        return

    resultats_ordenats = sorted(
        punts.items(),
        key=lambda resultat: resultat[1],
        reverse=True,
    )

    for nom_canco, total_vots in resultats_ordenats[:5]:
        print(nom_canco, "->", total_vots, "vots")
