"""Entrada compatible amb la versió que tenia indexació i cerca juntes.

Per executar-les per separat, també es poden fer servir:
    python indexar-petjades.py canciones
    python cercar-petjades.py fragment.wav
"""

import argparse
import os
import sys

from huellas_elasticsearch import (
    cercar_fragment,
    connectar_elasticsearch,
    indexar_cancons,
)


INDEX_PER_DEFECTE = "huellas-canciones"


def main():
    parser = argparse.ArgumentParser(
        description="Indexa cançons o cerca-hi un fragment amb Elasticsearch."
    )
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

    ordres = parser.add_subparsers(dest="ordre", required=True)

    ordre_indexar = ordres.add_parser(
        "indexar",
        help="Calcula i desa les petjades de les cançons d'una carpeta.",
    )
    ordre_indexar.add_argument("carpeta", help="Carpeta amb els fitxers WAV.")

    ordre_cercar = ordres.add_parser(
        "cercar",
        aliases=["buscar"],
        help="Cerca un fragment WAV entre les cançons indexades.",
    )
    ordre_cercar.add_argument("fragment", help="Fitxer WAV amb el fragment.")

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
