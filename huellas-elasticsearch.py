"""Reconeix cançons a partir d'un fragment d'àudio amb Elasticsearch.

Primer, indexa les cançons de la carpeta:
    python huellas-elasticsearch.py indexar cançons

Després, cerca-hi un fragment:
    python huellas-elasticsearch.py cercar fragment.wav

També es manté l'ordre antic "buscar" per compatibilitat.
Elasticsearch ha d'estar disponible a http://localhost:9200. Es pot canviar
amb l'opció --url o la variable d'entorn ELASTICSEARCH_URL.
"""

import argparse
import hashlib
import os
import sys

import numpy
from scipy.io import wavfile
from scipy.ndimage import maximum_filter
from scipy.signal import resample_poly, spectrogram


FREQUENCIA_MOSTREIG = 11025
INDEX_PER_DEFECTE = "huellas-canciones"
MIDA_LOT_CONSULTA = 1000


def carregar_audio(path):
    """Llegeix un WAV, el converteix a mono i el deixa a 11025 Hz."""
    frequencia, audio = wavfile.read(path)
    audio = audio.astype(float)

    # Si el so té dos canals, en fem la mitjana per treballar-ne només un.
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Tots els fitxers han de tenir la mateixa freqüència de mostreig.
    if frequencia != FREQUENCIA_MOSTREIG:
        audio = resample_poly(audio, FREQUENCIA_MOSTREIG, frequencia)

    return audio


def cercar_pics(audio):
    """Troba els pics de volum del so al llarg del temps i de les freqüències."""
    _, _, espectre = spectrogram(
        audio,
        fs=FREQUENCIA_MOSTREIG,
        window="hann",
        nperseg=2048,
        noverlap=1024,
        mode="magnitude",
    )

    # Passem els valors a decibels. El valor petit evita fer logaritmes de zero.
    espectre = 20 * numpy.log10(espectre + 1e-10)

    # Per a cada punt, calculem el màxim de la zona de 20 x 20 que l'envolta.
    maxims_locals = maximum_filter(espectre, 20)

    # Descartem els punts que són més de 40 dB per sota del màxim de l'àudio.
    llindar = espectre.max() - 40

    pics = []
    nombre_frequencies, nombre_instants = espectre.shape

    for instant in range(nombre_instants):
        for frequencia in range(nombre_frequencies):
            volum = espectre[frequencia, instant]

            if volum == maxims_locals[frequencia, instant] and volum > llindar:
                # Cada pic és [instant, freqüència].
                pics.append([instant, frequencia])

    return pics


def crear_petjades(audio):
    """Crea parelles de pics i conserva l'instant inicial de cada parella.

    La petjada identifica dos pics mitjançant les seves freqüències i la
    distància temporal entre ells. L'instant es desa en columnes de l'espectre,
    com feia el programa original.
    """
    pics = cercar_pics(audio)
    petjades = []

    for posicio_pic, (instant1, frequencia1) in enumerate(pics):
        nombre_parelles = 0
        pics_posterior = pics[posicio_pic + 1:]

        # Fem parelles amb els 10 pics posteriors més propers, fins a 100
        # columnes de distància. Els límits conserven l'algorisme original.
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
    """Converteix (freqüència1, freqüència2, distància) en una clau de text."""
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
    """Crea l'índex amb els camps necessaris si encara no existeix."""
    if client.indices.exists(index=nom_index):
        return

    # Aquests noms de camp es mantenen per poder reutilitzar l'índex existent.
    # "keyword" desa la petjada com una clau exacta, sense dividir-la en paraules.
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
    """Prepara els documents que s'enviaran a Elasticsearch."""
    for posicio, (petjada, instant) in enumerate(petjades):
        # Cada aparició és un document diferent, encara que la petjada es repeteixi.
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
    """Calcula i desa les petjades de tots els WAV d'una carpeta."""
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

        # Si ja s'havia indexat aquesta cançó, n'esborrem primer les petjades
        # antigues per no barrejar-les amb les noves.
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
    """Compara les petjades del fragment amb les cançons indexades."""
    from elasticsearch import helpers

    if not client.indices.exists(index=nom_index):
        raise RuntimeError(
            "L'índex '{}' no existeix. Executa primer l'ordre indexar.".format(nom_index)
        )

    audio = carregar_audio(cami_fragment)
    petjades_fragment = crear_petjades(audio)
    vots = {}

    # Cerquem cada petjada única una sola vegada, però mantenim totes les seves
    # posicions perquè cada aparició del fragment continuï comptant com un vot.
    petjades_uniques = set()
    instants_fragment = {}

    for petjada, instant in petjades_fragment:
        clau_petjada = convertir_petjada_a_text(petjada)
        petjades_uniques.add(clau_petjada)
        instants_fragment.setdefault(clau_petjada, []).append(instant)

    petjades_uniques = sorted(petjades_uniques)

    # Dividim la consulta en lots perquè no sigui massa gran.
    for inici_lot in range(0, len(petjades_uniques), MIDA_LOT_CONSULTA):
        final_lot = inici_lot + MIDA_LOT_CONSULTA
        lot = petjades_uniques[inici_lot:final_lot]
        consulta = {"query": {"terms": {"huella": lot}}}

        # scan llegeix tots els resultats, també els que passen de la mida
        # habitual d'una pàgina de cerca.
        documents_trobats = helpers.scan(
            client,
            index=nom_index,
            query=consulta,
            _source=["huella", "cancion", "tiempo"],
        )

        for resultat in documents_trobats:
            document = resultat["_source"]
            clau_petjada = document["huella"]

            # La diferència entre els instants diu on començaria el fragment
            # dins de la cançó. Els vots amb el mateix inici se sumen.
            for instant_fragment in instants_fragment[clau_petjada]:
                inici_fragment = document["tiempo"] - instant_fragment
                clau_vot = (document["cancion"], inici_fragment)
                vots[clau_vot] = vots.get(clau_vot, 0) + 1

    # De cada cançó, conservem els vots del seu millor punt d'inici.
    punts = {}
    for (nom_canco, _), total_vots in vots.items():
        if nom_canco not in punts or total_vots > punts[nom_canco]:
            punts[nom_canco] = total_vots

    mostrar_resultats(punts)


def mostrar_resultats(punts):
    """Mostra les cinc cançons amb més vots."""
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


def crear_argument_parser():
    """Defineix les ordres i opcions de línia d'ordres."""
    parser = argparse.ArgumentParser(
        description="Indexa cançons i cerca fragments amb Elasticsearch."
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("ELASTICSEARCH_URL", "http://localhost:9200"),
        help="Adreça d'Elasticsearch; també es pot definir amb ELASTICSEARCH_URL.",
    )
    parser.add_argument(
        "--index",
        "--indice",
        dest="nom_index",
        default=INDEX_PER_DEFECTE,
        help="Nom de l'índex (per defecte: {}).".format(INDEX_PER_DEFECTE),
    )

    ordres = parser.add_subparsers(dest="ordre", required=True)

    ordre_indexar = ordres.add_parser(
        "indexar",
        help="Calcula i desa les petjades dels fitxers WAV d'una carpeta.",
    )
    ordre_indexar.add_argument("carpeta", help="Carpeta amb les cançons WAV.")

    ordre_cercar = ordres.add_parser(
        "cercar",
        aliases=["buscar"],
        help="Cerca un fragment WAV entre les cançons indexades.",
    )
    ordre_cercar.add_argument("fragment", help="Fitxer WAV amb el fragment.")

    return parser


def main():
    """Llegeix l'ordre triada i crida la funció corresponent."""
    parser = crear_argument_parser()
    arguments = parser.parse_args()

    try:
        client = connectar_elasticsearch(arguments.url)

        if arguments.ordre == "indexar":
            indexar_cancons(client, arguments.nom_index, arguments.carpeta)
        else:
            cercar_fragment(client, arguments.nom_index, arguments.fragment)

    except (OSError, RuntimeError) as error:
        print("Error: {}".format(error), file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
