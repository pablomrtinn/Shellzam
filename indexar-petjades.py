"""Indexa en Elasticsearch les cançons WAV d'una carpeta.

Ús:
    python indexar-petjades.py canciones
"""

import argparse
import os
import sys

from huellas_elasticsearch import connectar_elasticsearch, indexar_cancons


INDEX_PER_DEFECTE = "huellas-canciones"


def main():
    parser = argparse.ArgumentParser(
        description="Calcula i desa les petjades de les cançons a Elasticsearch."
    )
    parser.add_argument("carpeta", help="Carpeta amb els fitxers WAV de les cançons.")
    parser.add_argument(
        "--url",
        default=os.environ.get("ELASTICSEARCH_URL", "http://localhost:9200"),
        help="Adreça d'Elasticsearch.",
    )
    parser.add_argument(
        "--index",
        "--indice",
        dest="nom_index",
        default=INDEX_PER_DEFECTE,
        help="Nom de l'índex (per defecte: {}).".format(INDEX_PER_DEFECTE),
    )
    arguments = parser.parse_args()

    try:
        client = connectar_elasticsearch(arguments.url)
        indexar_cancons(client, arguments.nom_index, arguments.carpeta)
    except (OSError, RuntimeError) as error:
        print("Error: {}".format(error), file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
