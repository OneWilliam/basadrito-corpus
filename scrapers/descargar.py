#!/usr/bin/env python3
"""Descarga reproducible del corpus UNJBG según fuentes/inventario.yaml (OUT-68).

Uso:  python scrapers/descargar.py
Guarda cada documento en corpus/raw/<id>.pdf y verifica el SHA-256 contra el
inventario. Si el hash cambia, avisa: la fuente cambió de versión y el
inventario hay que revisarlo (procedencia, fecha de consulta, texto).
"""

import hashlib
import sys
from pathlib import Path

import requests
import yaml

RAIZ = Path(__file__).resolve().parent.parent
INVENTARIO = RAIZ / "fuentes" / "inventario.yaml"
RAW = RAIZ / "corpus" / "raw"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) BasadritoCorpus/0.1"}


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def main() -> int:
    entradas = yaml.safe_load(INVENTARIO.read_text(encoding="utf-8"))["corpus"]
    RAW.mkdir(parents=True, exist_ok=True)
    fallos = 0
    for doc in entradas:
        destino = RAW / f"{doc['id']}.pdf"
        url = doc.get("url")
        print(f"[{doc['id']}] {url}")
        try:
            if destino.exists() and sha256(destino) == doc.get("sha256"):
                print("  ya está (hash coincide)")
                continue
            respuesta = requests.get(url, headers=UA, timeout=120)
            respuesta.raise_for_status()
            destino.write_bytes(respuesta.content)
        except Exception as error:  # noqa: BLE001
            print(f"  FALLO: {error}")
            fallos += 1
            continue
        actual = sha256(destino)
        if doc.get("sha256") and actual != doc["sha256"]:
            print(f"  ATENCIÓN: hash cambió ({actual}). Revisar versión en el inventario.")
        else:
            print(f"  descargado ({destino.stat().st_size} bytes)")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
