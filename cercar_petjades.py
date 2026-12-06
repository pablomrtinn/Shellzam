"""Cerca un fragment WAV entre les cançons desades a Elasticsearch.

Ús:
    python cercar-petjades.py fragment.wav
"""

import argparse
import os
import sys

from petjades_elasticsearch import cercar_fragment, connectar_elasticsearch


INDEX_PER_DEFECTE = "petjades-cancons"


def main():
    parser = argparse.ArgumentParser(
        description="Cerca a Elasticsearch quina cançó conté el fragment WAV."
    )
    parser.add_argument("fragment", help="Fitxer WAV amb el fragment que vols cercar.")
    parser.add_argument(
        "--url",
        default=os.environ.get("REIN_ES_URL", "REIN_ES_URL"),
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
        cercar_fragment(client, arguments.nom_index, arguments.fragment)
    except (OSError, RuntimeError) as error:
        print("Error: {}".format(error), file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
