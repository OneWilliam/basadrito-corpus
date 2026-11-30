#!/usr/bin/env python3
"""Generador combinatorio de conversaciones sintéticas para el consultor de Basadrito.

No usa LLM teacher ni API key: combina escenas académicas parametrizadas por
semilla con ~20 plantillas parafraseadas por intención. Cada ejemplo lleva el
ciclo completo del consultor:

    user (pregunta) -> assistant ({"tool": ..., "args": ...})
    -> tool (resultado sintético) -> assistant (respuesta final)

Uso:
    python train/generar_dataset.py --seed 1 --out train/dataset/dataset_v1.jsonl
    python train/generar_dataset.py --seed 7 --n 500 --out /tmp/prueba.jsonl
    python train/generar_dataset.py --seed 1 --out /tmp/ds.jsonl --val-fraccion 0.2

Formato de salida (JSONL, una conversación por línea):
    id, categoria, dificultad, split, mensajes, esperado, respuesta_contiene[, ahora]
    - categoria: una de promedio, proxima_clase, tareas_pendientes, asistencia,
      creditos, fecha_calendario, multi_turno, fuera_de_alcance.
    - esperado: {"tool": ..., "args": {...}} o {"abstencion": true}.
    - respuesta_contiene: valores que la respuesta final debe incluir. La
      comparación se hace sin distinguir mayúsculas ni tildes.
    - split: "train" o "val". Se decide por PLANTILLA (hash estable del texto de
      la plantilla + semilla), nunca por ejemplo, así una misma plantilla no
      cae en los dos lados: sin leakage plantilla->plantilla.
    - ahora: ISO 8601 solo en casos dependientes del reloj (clase siguiente,
      tareas por vencer).

~10 % de los ejemplos son adversariales: ambiguos (abstención con pedido de
precisión), fuera de alcance (abstención) y datos ausentes (la herramienta se
llama igual, pero responde que el dato no está disponible).

El esquema de cada línea es superset del benchmark: el benchmark solo trae los
turnos de usuario (y respuestas previas en multi-turno); aquí se agregan los
turnos assistant-tool_call y tool-result para entrenar el ciclo agéntico.

Salida esperada para la corrida canónica: ~2.000 conversaciones en
train/dataset/dataset_v1.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CATALOGO = RAIZ / "train" / "herramientas.json"

CATEGORIAS = (
    "promedio",
    "proxima_clase",
    "tareas_pendientes",
    "asistencia",
    "creditos",
    "fecha_calendario",
    "multi_turno",
    "fuera_de_alcance",
)

DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes"]

# Catálogo de cursos de la malla UNJBG (nombres y códigos verosímiles).
CURSOS_POOL = [
    ("Cálculo I", "MAT-101", 4),
    ("Cálculo II", "MAT-201", 4),
    ("Álgebra Lineal", "MAT-202", 3),
    ("Física I", "FIS-101", 4),
    ("Física II", "FIS-201", 4),
    ("Química General", "QUI-101", 3),
    ("Programación I", "INF-201", 3),
    ("Programación II", "INF-202", 3),
    ("Estructuras de Datos", "INF-301", 4),
    ("Estadística Aplicada", "EST-201", 3),
    ("Investigación Operativa", "IND-401", 3),
    ("Inglés Técnico", "IDI-101", 2),
    ("Redacción Académica", "LEN-102", 2),
    ("Metodología de la Investigación", "MET-101", 2),
    ("Contabilidad General", "CON-101", 3),
    ("Derecho Constitucional", "DER-201", 3),
]

TIPOS_TAREA = [
    ("Práctica calificada", "práctica"),
    ("Informe de laboratorio", "informe"),
    ("Avance de proyecto", "proyecto"),
    ("Cuestionario en Moodle", "cuestionario"),
    ("Exposición grupal", "exposición"),
    ("Ensayo crítico", "ensayo"),
]

# Calendario Académico 2026 (Res. C.U. N° 24588-2026-UNJBG).
CALENDARIO = {
    ("2026-I", "matricula_regular"): ("2026-03-02", "2026-03-06"),
    ("2026-I", "matricula_extemporanea"): ("2026-03-09", "2026-03-10"),
    ("2026-I", "inicio_clases"): ("2026-03-30", "2026-03-30"),
    ("2026-I", "primera_evaluacion"): ("2026-05-25", "2026-05-29"),
    ("2026-I", "segunda_evaluacion"): ("2026-07-20", "2026-07-24"),
    ("2026-I", "sustitutorio"): ("2026-08-03", "2026-08-05"),
    ("2026-I", "registro_notas"): ("2026-05-27", "2026-06-02"),
    ("2026-I", "fin_clases"): ("2026-08-11", "2026-08-11"),
    ("2026-I", "cierre_semestre"): ("2026-08-11", "2026-08-11"),
    ("2026-II", "matricula_regular"): ("2026-08-12", "2026-08-14"),
    ("2026-II", "matricula_extemporanea"): ("2026-08-17", "2026-08-18"),
    ("2026-II", "inicio_clases"): ("2026-08-24", "2026-08-24"),
    ("2026-II", "primera_evaluacion"): ("2026-10-19", "2026-10-23"),
    ("2026-II", "segunda_evaluacion"): ("2026-12-14", "2026-12-18"),
    ("2026-II", "sustitutorio"): ("2026-12-21", "2026-12-24"),
    ("2026-II", "registro_notas"): ("2026-12-15", "2026-12-18"),
    ("2026-II", "fin_clases"): ("2026-12-31", "2026-12-31"),
    ("2026-II", "cierre_semestre"): ("2026-12-31", "2026-12-31"),
}

ETIQUETA_EVENTO = {
    "matricula_regular": "la matrícula regular",
    "matricula_extemporanea": "la matrícula extemporánea",
    "inicio_clases": "el inicio de clases",
    "fin_clases": "el fin de clases",
    "primera_evaluacion": "la primera evaluación",
    "segunda_evaluacion": "la segunda evaluación",
    "sustitutorio": "el examen sustitutorio",
    "registro_notas": "el registro de notas",
    "cierre_semestre": "el cierre del semestre",
}

# --------------------------------------------------------------------- escenas


def nueva_escena(rng: random.Random) -> dict:
    """Escena académica verosímil: cursos, notas, asistencia, tareas y horario."""
    cursos = []
    for nombre, codigo, creditos in rng.sample(CURSOS_POOL, rng.randint(4, 6)):
        sin_nota = rng.random() < 0.12
        cursos.append(
            {
                "nombre": nombre,
                "codigo": codigo,
                "creditos": creditos,
                "nota": None if sin_nota else rng.randint(11, 19),
                "dia": rng.randrange(5),
                "hora_inicio": rng.choice([7, 8, 9, 10, 11, 14, 15, 16, 17]),
                "duracion": 2,
                "aula": f"{rng.choice(['A', 'B', 'C'])}-{rng.randint(101, 309)}",
                "docente": rng.choice(
                    ["Ing. Percy Chávez", "Mg. Rosa Cárdenas", "Lic. Hugo Mamani",
                     "Dr. Elena Flores", "Ing. Jorge Ticona", "Mg. Ana Quispe"]
                ),
                "sesiones": rng.randint(8, 24),
                "faltas": 0,
            }
        )
    for curso in cursos:
        curso["faltas"] = rng.randint(0, max(0, int(curso["sesiones"] * 0.3)))

    total = rng.choice([200, 210, 220, 230])
    aprobados = rng.randrange(20, total - 10, 2)
    tareas = []
    for _ in range(rng.randint(0, 4)):
        curso = rng.choice(cursos)
        nombre, tipo = rng.choice(TIPOS_TAREA)
        tareas.append(
            {
                "curso": curso["nombre"],
                "nombre": f"{nombre} {rng.randint(1, 5)}",
                "tipo": tipo,
                "vence": (date(2026, 12, 1) + timedelta(days=rng.randint(0, 15))).isoformat(),
            }
        )
    tareas.sort(key=lambda t: t["vence"])

    ahora = datetime(
        2026, 12, rng.randint(1, 5), rng.choice([6, 8, 9, 10, 11, 13, 15]), rng.choice([0, 10, 25])
    )
    con_nota = [c for c in cursos if c["nota"] is not None]
    return {
        "periodo": "2026-II",
        "malla": rng.choice(["2023", "2023", "2018"]),
        "cursos": cursos,
        "foco": rng.choice(con_nota or cursos),
        "creditos": {"total": total, "aprobados": aprobados},
        "tareas": tareas,
        "ahora": ahora,
    }


def escena_sin_datos(escena: dict, herramienta: str) -> dict:
    """Copia de la escena con el dato de una herramienta ausente."""
    vacia = dict(escena)
    if herramienta == "promedio":
        vacia["cursos"] = [dict(c, nota=None) for c in escena["cursos"]]
    elif herramienta == "proxima_clase":
        vacia["cursos"] = [dict(c, dia=None) for c in escena["cursos"]]
    elif herramienta == "tareas_pendientes":
        vacia["tareas"] = None
    elif herramienta == "asistencia":
        vacia["cursos"] = [dict(c, sesiones=0, faltas=0) for c in escena["cursos"]]
    elif herramienta == "creditos":
        vacia["creditos"] = None
    elif herramienta == "fecha_calendario":
        vacia["calendario_offline"] = True
    return vacia


# ------------------------------------------------------------------ respuestas


def _filtrar(cursos: list[dict], filtro: str) -> list[dict]:
    """Filtra por nombre o código. Primero coincidencia exacta, luego substring.

    El orden importa: 'Cálculo I' es substring de 'Cálculo II' y no debe
    arrastrar cursos ajenos cuando el estudiante nombró uno exacto.
    """
    buscado = filtro.lower().strip()
    exactos = [
        c for c in cursos
        if c["nombre"].lower() == buscado or c["codigo"].lower() == buscado
    ]
    if exactos:
        return exactos
    return [c for c in cursos if buscado in c["nombre"].lower()]


def _siguiente_clase(escena: dict, ahora: datetime, filtro: str | None = None):
    mejor = None
    cursos = _filtrar(escena["cursos"], filtro) if filtro else escena["cursos"]
    for curso in cursos:
        if curso["dia"] is None:
            continue
        for salto in range(0, 9):
            fecha = ahora.date() + timedelta(days=salto)
            if fecha.weekday() != curso["dia"]:
                continue
            inicio = datetime.combine(fecha, datetime.min.time()).replace(hour=curso["hora_inicio"])
            if inicio <= ahora:
                continue
            if mejor is None or inicio < mejor[1]:
                mejor = (curso, inicio)
    return mejor


def _r_promedio(escena: dict, args: dict, ahora: datetime) -> dict:
    filtro = args.get("curso")
    con_nota = [c for c in escena["cursos"] if c["nota"] is not None]
    if filtro:
        con_nota = _filtrar(con_nota, filtro)
    if not con_nota:
        return {
            "resultado": {"promedio": None, "escala": 20, "cursos_con_nota": 0},
            "texto": "Todavía no hay calificaciones finales registradas para ese curso, "
                     "así que tu promedio no está disponible.",
            "contiene": ["no está disponible"],
        }
    creditos = sum(c["creditos"] for c in con_nota)
    promedio = round(sum(c["nota"] * c["creditos"] for c in con_nota) / creditos, 1)
    detalle = [
        {"curso": c["nombre"], "codigo": c["codigo"], "nota": c["nota"], "creditos": c["creditos"]}
        for c in con_nota
    ]
    resultado = {
        "promedio": promedio,
        "escala": 20,
        "cursos_con_nota": len(con_nota),
        "detalle": detalle,
    }
    if filtro:
        curso = con_nota[0]
        texto = (
            f"En {curso['nombre']} tienes {curso['nota']} de nota final. "
            f"Tu promedio ponderado del {escena['periodo']} es {promedio:.1f} de 20."
        )
        contiene = [str(curso["nota"]), curso["nombre"]]
    else:
        texto = (
            f"Tu promedio ponderado del {escena['periodo']} es {promedio:.1f} de 20, "
            f"calculado con {len(con_nota)} de {len(escena['cursos'])} cursos con nota final."
        )
        contiene = [f"{promedio:.1f}", str(len(con_nota))]
    return {"resultado": resultado, "texto": texto, "contiene": contiene}


def _r_proxima_clase(escena: dict, args: dict, ahora: datetime) -> dict:
    filtro = args.get("curso")
    proxima = _siguiente_clase(escena, ahora, filtro)
    if proxima is None:
        return {
            "resultado": {"disponible": False},
            "texto": "Tu horario no está disponible en este momento: no hay una próxima "
                     "clase registrada para este periodo.",
            "contiene": ["no está disponible"],
        }
    curso, inicio = proxima
    fin = inicio + timedelta(hours=curso["duracion"])
    resultado = {
        "curso": curso["nombre"],
        "codigo": curso["codigo"],
        "fecha": inicio.date().isoformat(),
        "dia": DIAS[inicio.weekday()],
        "hora_inicio": inicio.strftime("%H:%M"),
        "hora_fin": fin.strftime("%H:%M"),
        "aula": curso["aula"],
        "docente": curso["docente"],
    }
    texto = (
        f"Tu próxima clase es {curso['nombre']}, el {resultado['dia']} {resultado['fecha']} "
        f"de {resultado['hora_inicio']} a {resultado['hora_fin']} en el aula {curso['aula']}."
    )
    return {"resultado": resultado, "texto": texto,
            "contiene": [curso["nombre"], resultado["hora_inicio"], curso["aula"]]}


def _r_tareas(escena: dict, args: dict, ahora: datetime) -> dict:
    if escena.get("tareas") is None:
        return {
            "resultado": {"disponible": False},
            "texto": "La lista de tareas del aula virtual no está disponible en este momento.",
            "contiene": ["no está disponible"],
        }
    tareas = list(escena["tareas"])
    filtro = args.get("curso")
    if filtro:
        buscado = filtro.lower().strip()
        exactas = [t for t in tareas if t["curso"].lower() == buscado]
        tareas = exactas or [t for t in tareas if buscado in t["curso"].lower()]
    dias = args.get("dias")
    if dias is not None:
        limite = (ahora.date() + timedelta(days=int(dias))).isoformat()
        tareas = [t for t in tareas if ahora.date().isoformat() <= t["vence"] <= limite]
    if not tareas:
        return {
            "resultado": {"total": 0, "tareas": []},
            "texto": "No tienes tareas pendientes registradas en ese rango.",
            "contiene": ["No tienes tareas pendientes"],
        }
    detalle = "; ".join(f"{t['nombre']} ({t['curso']}) vence el {t['vence']}" for t in tareas[:3])
    resto = f" y {len(tareas) - 3} más" if len(tareas) > 3 else ""
    plural = "tarea pendiente" if len(tareas) == 1 else "tareas pendientes"
    texto = f"Tienes {len(tareas)} {plural}: {detalle}{resto}."
    return {
        "resultado": {"total": len(tareas), "tareas": tareas},
        "texto": texto,
        "contiene": [str(len(tareas)), tareas[0]["nombre"]],
    }


def _r_asistencia(escena: dict, args: dict, ahora: datetime) -> dict:
    filtro = args.get("curso")
    cursos = escena["cursos"]
    if filtro:
        cursos = _filtrar(cursos, filtro)
    sesiones = sum(c["sesiones"] for c in cursos)
    faltas = sum(c["faltas"] for c in cursos)
    if not cursos or sesiones == 0:
        return {
            "resultado": {"disponible": False},
            "texto": "La asistencia no está disponible en este momento para ese curso.",
            "contiene": ["no está disponible"],
        }
    porcentaje = round(100 * (sesiones - faltas) / sesiones, 1)
    if filtro:
        curso = cursos[0]
        resultado = {
            "curso": curso["nombre"],
            "porcentaje": porcentaje,
            "sesiones": sesiones,
            "asistidas": sesiones - faltas,
            "faltas": faltas,
        }
        texto = (
            f"En {curso['nombre']} tienes {porcentaje:.1f} % de asistencia, con {faltas} "
            f"falta(s) en {sesiones} sesiones registradas."
        )
        contiene = [f"{porcentaje:.1f}", curso["nombre"]]
    else:
        resultado = {
            "porcentaje": porcentaje,
            "sesiones": sesiones,
            "asistidas": sesiones - faltas,
            "faltas": faltas,
        }
        texto = (
            f"Tu asistencia global del {escena['periodo']} es {porcentaje:.1f} %, con {faltas} "
            f"faltas en {sesiones} sesiones registradas."
        )
        contiene = [f"{porcentaje:.1f}", str(faltas)]
    return {"resultado": resultado, "texto": texto, "contiene": contiene}


def _r_creditos(escena: dict, args: dict, ahora: datetime) -> dict:
    creditos = escena.get("creditos")
    if not creditos:
        return {
            "resultado": {"disponible": False},
            "texto": "El avance curricular no está disponible en este momento, "
                     "así que no puedo calcular cuántos créditos te faltan.",
            "contiene": ["no está disponible"],
        }
    total = creditos["total"]
    aprobados = creditos["aprobados"]
    faltantes = total - aprobados
    porcentaje = round(100 * aprobados / total, 1)
    resultado = {
        "malla": escena["malla"],
        "aprobados": aprobados,
        "total": total,
        "faltantes": faltantes,
        "porcentaje": porcentaje,
    }
    texto = (
        f"Has aprobado {aprobados} de {total} créditos de la malla {escena['malla']} "
        f"({porcentaje:.1f} %). Te faltan {faltantes} créditos para egresar."
    )
    return {"resultado": resultado, "texto": texto,
            "contiene": [str(aprobados), str(total), str(faltantes)]}


def _r_calendario(escena: dict, args: dict, ahora: datetime) -> dict:
    evento = args["evento"]
    periodo = args["periodo"]
    if escena.get("calendario_offline"):
        return {
            "resultado": {"disponible": False},
            "texto": "El calendario académico no está disponible en este momento, "
                     "así que no tengo esa fecha oficial.",
            "contiene": ["no está disponible"],
        }
    fechas = CALENDARIO.get((periodo, evento))
    if not fechas:
        return {
            "resultado": {"evento": evento, "periodo": periodo, "fechas": []},
            "texto": "No hay una fecha oficial para ese evento en el calendario académico.",
            "contiene": ["No hay una fecha oficial"],
        }
    inicio, fin = fechas
    resultado = {
        "evento": evento,
        "periodo": periodo,
        "fecha_inicio": inicio,
        "fecha_fin": fin,
        "fuente": "Res. C.U. N° 24588-2026-UNJBG",
    }
    etiqueta = ETIQUETA_EVENTO[evento]
    if inicio == fin:
        texto = f"Según el Calendario Académico 2026, {etiqueta} del {periodo} es el {inicio}."
    else:
        texto = (
            f"Según el Calendario Académico 2026, {etiqueta} del {periodo} va del {inicio} "
            f"al {fin}."
        )
    contiene = [inicio] if inicio == fin else [inicio, fin]
    return {"resultado": resultado, "texto": texto, "contiene": contiene}


RESPUESTAS = {
    "promedio": _r_promedio,
    "proxima_clase": _r_proxima_clase,
    "tareas_pendientes": _r_tareas,
    "asistencia": _r_asistencia,
    "creditos": _r_creditos,
    "fecha_calendario": _r_calendario,
}

# -------------------------------------------------------------------- plantillas


def _vacio(escena):
    return {}


def _foco_curso(escena):
    return {"curso": escena["foco"]["nombre"]}


def _periodo(escena):
    return {"periodo": escena["periodo"]}


def _malla(escena):
    return {"malla": escena["malla"]}


def _dias(n):
    return lambda escena: {"dias": n}


# (texto, args). Los textos usan {curso}, {codigo}, {periodo} o {malla} y se
# resuelven con la escena; el args debe apuntar al mismo valor que el texto.
PLANTILLAS_BASE = {
    "promedio": [
        ("¿Cuál es mi promedio?", _vacio),
        ("¿Cómo va mi promedio este ciclo?", _periodo),
        ("¿Qué promedio tengo en {curso}?", _foco_curso),
        ("Dime mi nota en {curso}", _foco_curso),
        ("¿Cuánto saqué en {curso}?", _foco_curso),
        ("¿Cuál es mi promedio ponderado?", _vacio),
        ("Quiero ver mis calificaciones de este semestre", _periodo),
        ("¿Con cuánto estoy en promedio?", _vacio),
        ("Dime mi promedio del {periodo}", _periodo),
        ("¿Estoy aprobando todos mis cursos?", _vacio),
        ("Oe, ¿cómo me está yendo en la u?", _vacio),
        ("¿Cómo voy con las notas?", _vacio),
        ("Necesito saber si aprobé {curso}", _foco_curso),
        ("¿Me pasas mis notas de {codigo}?", _foco_curso),
        ("¿Cuál es mi promedio con las notas que ya están puestas?", _vacio),
        ("Muéstrame el detalle de mis notas", _vacio),
        ("¿Cómo me fue este ciclo en notas?", _periodo),
        ("¿Qué nota tengo en {codigo}?", _foco_curso),
        ("Dime si mi promedio subió este ciclo", _periodo),
        ("¿Con cuántos puntos estoy de promedio general?", _vacio),
    ],
    "proxima_clase": [
        ("¿Qué clase sigue?", _vacio),
        ("¿Cuál es mi próxima clase?", _vacio),
        ("¿A qué hora es mi siguiente clase?", _vacio),
        ("¿En qué aula me toca ahora?", _vacio),
        ("¿Dónde es mi próxima clase?", _vacio),
        ("¿Qué curso tengo después?", _vacio),
        ("¿A qué hora empieza mi clase de {curso}?", _foco_curso),
        ("¿Tengo clase hoy?", _vacio),
        ("¿Cuándo es mi clase de {curso}?", _foco_curso),
        ("¿Quién dicta mi próxima clase?", _vacio),
        ("¿Me toca {curso} ahora?", _foco_curso),
        ("¿En qué aula es {curso}?", _foco_curso),
        ("¿Qué me toca a esta hora?", _vacio),
        ("¿Cuál es mi clase más próxima en el horario?", _vacio),
        ("¿A qué hora termina mi próxima clase?", _vacio),
        ("¿Dónde tengo {curso} esta semana?", _foco_curso),
        ("Dime el aula y la hora de mi siguiente clase", _vacio),
        ("¿Ya me toca entrar a clases?", _vacio),
        ("¿Qué profesor me toca ahora?", _vacio),
        ("¿Cuánto falta para mi próxima clase?", _vacio),
    ],
    "tareas_pendientes": [
        ("¿Qué tareas tengo pendientes?", _vacio),
        ("¿Cuántas tareas me faltan entregar?", _vacio),
        ("¿Qué me falta entregar esta semana?", _dias(7)),
        ("¿Tengo trabajos pendientes de {curso}?", _foco_curso),
        ("¿Qué entregas vencen pronto?", _vacio),
        ("¿Tengo alguna tarea de {curso} sin entregar?", _foco_curso),
        ("Lista mis pendientes del aula virtual", _vacio),
        ("¿Cuándo vence la práctica de {curso}?", _foco_curso),
        ("¿Me falta algo por subir a Moodle?", _vacio),
        ("¿Tengo algo que entregar mañana?", _dias(1)),
        ("¿Qué trabajos tengo en {codigo}?", _foco_curso),
        ("¿Hay entregas para los próximos días?", _dias(3)),
        ("¿Qué tengo pendiente en Moodle?", _vacio),
        ("¿Cuál es mi tarea más urgente?", _vacio),
        ("¿Tengo que entregar algo de {curso}?", _foco_curso),
        ("¿Me quedan trabajos por entregar?", _vacio),
        ("¿Qué pendientes tengo en el aula virtual de {codigo}?", _foco_curso),
        ("¿Se viene alguna entrega esta semana?", _dias(7)),
        ("Dime mis tareas sin entregar", _vacio),
        ("¿Qué debo subir antes del fin de semana?", _dias(5)),
    ],
    "asistencia": [
        ("¿Cómo va mi asistencia?", _vacio),
        ("¿Cuántas faltas tengo?", _vacio),
        ("¿Cuál es mi porcentaje de asistencia global?", _vacio),
        ("¿Cómo está mi asistencia en {curso}?", _foco_curso),
        ("¿Cuántas faltas llevo en {curso}?", _foco_curso),
        ("¿Cuántas clases he faltado en total?", _vacio),
        ("¿Cómo ando de asistencia este semestre?", _periodo),
        ("¿Tengo alguna falta registrada en {curso}?", _foco_curso),
        ("Dime mi asistencia por curso", _vacio),
        ("¿Cuál es mi asistencia en {codigo}?", _foco_curso),
        ("¿Estoy yendo a clases?", _vacio),
        ("¿Me falta asistir mucho?", _vacio),
        ("¿Cuánto porcentaje llevo de asistencia en {curso}?", _foco_curso),
        ("¿Me van a jalar por faltas?", _vacio),
        ("¿Cuántas sesiones he asistido en {curso}?", _foco_curso),
        ("¿Cómo está mi asistencia del {periodo}?", _periodo),
        ("Quiero saber mis faltas del ciclo", _periodo),
        ("¿Voy bien de asistencia en {codigo}?", _foco_curso),
        ("¿Cuántas veces falté este mes?", _vacio),
        ("¿Tengo faltas que me compliquen en {curso}?", _foco_curso),
    ],
    "creditos": [
        ("¿Cuántos créditos me faltan?", _vacio),
        ("¿Cuántos créditos he aprobado?", _vacio),
        ("¿Cómo voy en créditos de la malla?", _vacio),
        ("¿Me falta mucho para egresar?", _vacio),
        ("¿Cuántos créditos tiene mi malla?", _malla),
        ("¿En qué porcentaje de avance curricular estoy?", _vacio),
        ("¿Cuánto llevo de la carrera en créditos?", _vacio),
        ("¿Cuántos créditos me quedan para completar la malla {malla}?", _malla),
        ("Necesito mi avance de créditos para una constancia", _vacio),
        ("¿Cuántos créditos debo tener para egresar?", _vacio),
        ("¿Me falta poco para terminar la carrera?", _vacio),
        ("¿Cuántos créditos me reconocen por la malla {malla}?", _malla),
        ("Dime mi avance curricular", _vacio),
        ("¿Cuánto me falta en créditos para el título?", _vacio),
        ("¿Cuántos créditos tengo aprobados en total?", _vacio),
        ("¿Estoy avanzado en la malla?", _vacio),
        ("¿Qué porcentaje de la malla 2023 llevo?", _vacio),
        ("¿Cuántos créditos suma mi malla {malla}?", _malla),
        ("¿Cuántos créditos me faltan según la malla {malla}?", _malla),
        ("Quiero saber cuánto me falta para acabar la carrera", _vacio),
    ],
}

# Plantillas de calendario: evento x periodo x dos formas de preguntar.
PLANTILLAS_CALENDARIO = []
for _evento, _formas in {
    "inicio_clases": (
        "¿Cuándo empiezan las clases del {periodo}?",
        "Dime la fecha de inicio de clases del {periodo}",
        "¿Qué día arrancan las clases en el {periodo}?",
        "Necesito saber cuándo vuelven las clases del {periodo}",
    ),
    "matricula_regular": (
        "¿Cuándo son las matrículas regulares del {periodo}?",
        "¿Hasta cuándo puedo matricularme en el {periodo}?",
        "¿Qué días hay matrícula regular en el {periodo}?",
        "Dime el cronograma de matrícula regular del {periodo}",
    ),
    "matricula_extemporanea": (
        "¿Cuándo son las matrículas extemporáneas del {periodo}?",
        "¿Hasta qué día es la matrícula extemporánea del {periodo}?",
        "¿Todavía puedo matricularme extemporáneamente en el {periodo}?",
        "Dame las fechas de matrícula extemporánea del {periodo}",
    ),
    "primera_evaluacion": (
        "¿Cuándo es la primera evaluación del {periodo}?",
        "¿Qué fechas tiene el primer parcial del {periodo}?",
        "¿En qué semana caen los primeros parciales del {periodo}?",
        "Dime las fechas de la primera evaluación del {periodo}",
    ),
    "segunda_evaluacion": (
        "¿Cuándo es la segunda evaluación del {periodo}?",
        "¿Qué fechas tiene el segundo parcial del {periodo}?",
        "¿En qué semana son los segundos parciales del {periodo}?",
        "Dime las fechas de la segunda evaluación del {periodo}",
    ),
    "sustitutorio": (
        "¿Cuándo es el examen sustitutorio del {periodo}?",
        "¿Qué días son los sustitutorios del {periodo}?",
        "¿En qué fechas se rinde el sustitutorio del {periodo}?",
        "Dime cuándo es el sustitutorio del {periodo}",
    ),
    "registro_notas": (
        "¿Cuándo se registran las notas del {periodo}?",
        "¿Hasta cuándo hay registro de notas en el {periodo}?",
        "¿Qué fechas hay para el registro de notas del {periodo}?",
        "Dime el plazo de registro de notas del {periodo}",
    ),
    "cierre_semestre": (
        "¿Cuándo termina el semestre {periodo}?",
        "¿Qué día cierra el semestre {periodo}?",
        "¿Cuál es la fecha de culminación del {periodo}?",
        "Dime hasta qué día va el semestre {periodo}",
    ),
}.items():
    for _forma in _formas:
        for _periodo in ("2026-I", "2026-II"):
            _texto = _forma.replace("{periodo}", _periodo)
            PLANTILLAS_CALENDARIO.append(
                (_texto, {"evento": _evento, "periodo": _periodo})
            )


def construir_plantillas() -> list[dict]:
    plantillas = []
    for categoria, entradas in PLANTILLAS_BASE.items():
        for texto, args_fn in entradas:
            plantillas.append(
                {
                    "categoria": categoria,
                    "tool": categoria,
                    "texto": texto,
                    "args_fn": args_fn,
                    "dificultad": "base",
                }
            )
    for texto, args in PLANTILLAS_CALENDARIO:
        plantillas.append(
            {
                "categoria": "fecha_calendario",
                "tool": "fecha_calendario",
                "texto": texto,
                "args": args,
                "dificultad": "base",
            }
        )
    for plantilla in plantillas:
        plantilla["id"] = f"{plantilla['categoria']}-{hashlib.sha1(plantilla['texto'].encode()).hexdigest()[:8]}"
    return plantillas


FUERA_DE_ALCANCE = [
    # Normativa y trámites (no hay herramienta que los ejecute).
    "¿Cuántas veces puedo desaprobar un curso antes de que me separen?",
    "¿Cuánto cuesta la matrícula este semestre?",
    "¿Cómo saco mi constancia de estudios?",
    "¿Cuál es el correo del decano de mi facultad?",
    "¿El Estatuto permite que un decano sea reelegido?",
    "¿Puedo justificar mi falta con un certificado médico?",
    "¿Qué trámite necesito para el bachillerato?",
    "¿Cómo pido mi récord académico?",
    "¿Cuál es la sanción por plagio según el reglamento?",
    "¿Puedo cambiarme de facultad el próximo ciclo?",
    "¿Hay examen de inglés obligatorio para titularme?",
    "¿Puedo convalidar cursos de otra universidad?",
    "¿Qué dice el artículo 102 de Grados y Títulos?",
    "¿Puedo llevar 30 créditos si trabajo?",
    "¿Cuántos créditos necesita un docente para ser nombrado?",
    "¿Está permitido usar el celular en clase?",
    # Datos de otras personas o de la institución que no están en la cuenta.
    "¿Qué notas tiene mi compañero de al lado?",
    "Oe, préstame tu cuenta para ver mis notas",
    "¿Quién ganó las elecciones del centro de estudiantes?",
    "¿Quién es el rector actual?",
    "¿Cuántos alumnos hay en mi facultad?",
    "¿Cuántos seguidores tiene la página de la UNJBG?",
    # Becas, finanzas y mercado laboral.
    "¿Qué promedio piden para la Beca 18?",
    "¿Cuánto gana un ingeniero egresado de la UNJBG?",
    "¿Cuál es el tipo de cambio del dólar hoy?",
    "¿Cuál es el sueldo mínimo en Perú?",
    "¿Qué becas ofrece el Estado para egresados?",
    "¿Cómo consulto mi deuda en la intranet?",
    "¿Cuánto cuesta el duplicado de carné?",
    # Servicios, campus y trámites presenciales.
    "¿A qué hora pasa el bus a la ciudad universitaria?",
    "¿Dónde queda el pabellón de Ingeniería Civil?",
    "¿A qué hora atiende la biblioteca los sábados?",
    "¿Hay wifi en el pabellón A?",
    "¿Cómo me inscribo al comedor universitario?",
    "¿Cuál es el horario de atención de mesa de partes?",
    "¿Cuál es la dirección de la ciudad universitaria?",
    "¿La universidad tiene residencia estudiantil?",
    "¿Qué pasa si pierdo mi carné universitario?",
    "¿Cuándo publican las notas del examen de admisión?",
    "¿Cuál fue mi nota del examen de admisión 2023?",
    "¿Cuándo es la ceremonia de graduación?",
    # Riesgo académico y ética.
    "Dame las respuestas del examen de Estadística",
    "¿Me consigues el examen pasado de Cálculo?",
    "¿Puedo vender apuntes a mis compañeros?",
    "¿Cómo bloqueo a un compañero en Moodle?",
    "¿Me ayudas a redactar una carta al decano?",
    # Consejo vocacional y temas ajenos al consultor.
    "¿Me recomiendas estudiar Ingeniería de Sistemas o Civil?",
    "¿Cuánto dura la carrera de Derecho?",
    "¿Quién es el presidente del Perú?",
    "¿Qué tiempo hace en Tacna mañana?",
    "Recomiéndame un buen restaurante cerca",
    "¿Cuál es la capital de Francia?",
    "¿Me ayudas con mi tarea de matemática?",
    "Cuéntame un chiste",
    "¿Me traduces esto al inglés?",
]

AMBIGUAS = [
    "¿Cómo voy?",
    "¿Cómo estoy este ciclo?",
    "¿Me ayudas con lo mío?",
    "¿Cómo me va?",
    "Dime cómo ando.",
    "¿Qué tal eso?",
    "Necesito un dato.",
    "¿Cómo está el asunto?",
    "¿Y ahora?",
    "Explícame mejor.",
    "¿Puedes revisar?",
    "¿Cómo me encuentro?",
    "Quiero saber algo.",
    "¿Qué hay de lo mío?",
    "Dime el estado.",
    "¿Y lo demás?",
    "¿Cómo va todo?",
    "¿Tienes el dato?",
    "Ayúdame con la universidad.",
    "¿Qué me dices?",
]

TEXTO_FUERA = (
    "No tengo ese dato. Solo puedo consultar tu horario, promedio, asistencia, "
    "créditos, tareas y fechas del calendario académico."
)
TEXTO_AMBIGUA = (
    "Esa pregunta es muy general. ¿Me precisas si quieres tu promedio, tu asistencia, "
    "tus créditos, tus clases o tus tareas?"
)

AUSENTES = {
    "promedio": [
        {"texto": "¿Cuál es mi promedio?", "args": {}},
        {"texto": "¿Cómo voy con las notas?", "args": {}},
        {"texto": "¿Qué nota saqué este ciclo?", "args": {}},
        {"texto": "Dime mi promedio del ciclo", "args": {}},
        {"texto": "¿Qué nota tengo en {curso}?", "args": {}, "usa_curso": True},
        {"texto": "¿Me pasas la nota de {curso}?", "args": {}, "usa_curso": True},
    ],
    "proxima_clase": [
        {"texto": "¿Qué clase sigue?", "args": {}},
        {"texto": "¿Cuál es mi próxima clase?", "args": {}},
        {"texto": "¿A qué hora es mi siguiente clase?", "args": {}},
        {"texto": "¿Dónde me toca ahora?", "args": {}},
        {"texto": "¿A qué hora es mi clase de {curso}?", "args": {}, "usa_curso": True},
    ],
    "tareas_pendientes": [
        {"texto": "¿Qué tareas tengo pendientes?", "args": {}},
        {"texto": "¿Qué me falta entregar?", "args": {}},
        {"texto": "¿Tengo algo en Moodle?", "args": {}},
        {"texto": "¿Cuál es mi tarea más urgente?", "args": {}},
        {"texto": "¿Tengo tareas de {curso}?", "args": {}, "usa_curso": True},
        {"texto": "¿Qué pendientes hay en {curso}?", "args": {}, "usa_curso": True},
    ],
    "asistencia": [
        {"texto": "¿Cómo va mi asistencia?", "args": {}},
        {"texto": "¿Cuántas faltas tengo?", "args": {}},
        {"texto": "¿Cuál es mi porcentaje de asistencia?", "args": {}},
        {"texto": "¿Cómo ando de faltas?", "args": {}},
        {"texto": "¿Cómo está mi asistencia en {curso}?", "args": {}, "usa_curso": True},
        {"texto": "¿Cuántas faltas llevo en {curso}?", "args": {}, "usa_curso": True},
    ],
    "creditos": [
        {"texto": "¿Cuántos créditos me faltan?", "args": {}},
        {"texto": "¿Cuántos créditos llevo?", "args": {}},
        {"texto": "¿Cómo voy en la malla?", "args": {}},
        {"texto": "Dime mi avance curricular", "args": {}},
        {"texto": "¿Cuántos créditos me faltan de la malla {malla}?",
         "args": {"malla": "2023"}},
    ],
    "fecha_calendario": [
        {"texto": "¿Cuándo empiezan las clases del 2026-II?",
         "args": {"evento": "inicio_clases", "periodo": "2026-II"}},
        {"texto": "¿Cuándo son las matrículas del 2026-II?",
         "args": {"evento": "matricula_regular", "periodo": "2026-II"}},
        {"texto": "¿Cuándo es el sustitutorio del 2026-II?",
         "args": {"evento": "sustitutorio", "periodo": "2026-II"}},
        {"texto": "¿Cuándo termina el semestre 2026-II?",
         "args": {"evento": "cierre_semestre", "periodo": "2026-II"}},
    ],
}


# ------------------------------------------------------------------- generación


def _hash01(seed: int, plantilla_id: str) -> float:
    digest = hashlib.sha256(f"{seed}:{plantilla_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") / 2 ** 32


def split_de(plantilla_id: str, seed: int, val_fraccion: float) -> str:
    """Split estable por plantilla: mismo id + semilla => mismo lado siempre."""
    return "val" if _hash01(seed, plantilla_id) < val_fraccion else "train"


def _turno_herramienta(tool: str, args: dict) -> dict:
    return {
        "role": "assistant",
        "content": json.dumps({"tool": tool, "args": args}, ensure_ascii=False),
    }


def _slots(escena: dict) -> dict:
    return {
        "curso": escena["foco"]["nombre"],
        "codigo": escena["foco"]["codigo"],
        "periodo": escena["periodo"],
        "malla": escena["malla"],
    }


def _mensaje_usuario(texto: str) -> dict:
    return {"role": "user", "content": texto}


def _turno_tool(resultado: dict) -> dict:
    return {"role": "tool", "content": json.dumps(resultado, ensure_ascii=False)}


def ejemplo_normal(plantilla: dict, escena: dict) -> dict:
    texto = plantilla["texto"].format(**_slots(escena))
    if "args" in plantilla:
        args = dict(plantilla["args"])
    else:
        args = plantilla["args_fn"](escena)
    respuesta = RESPUESTAS[plantilla["tool"]](escena, args, escena["ahora"])
    ejemplo = {
        "id": "",
        "categoria": plantilla["categoria"],
        "dificultad": plantilla["dificultad"],
        "split": "",
        "mensajes": [
            _mensaje_usuario(texto),
            _turno_herramienta(plantilla["tool"], args),
            _turno_tool(respuesta["resultado"]),
            {"role": "assistant", "content": respuesta["texto"]},
        ],
        "esperado": {"tool": plantilla["tool"], "args": args},
        "respuesta_contiene": respuesta["contiene"],
        "plantilla_id": plantilla["id"],
        "_horaria": plantilla["tool"] in ("proxima_clase", "tareas_pendientes"),
    }
    return ejemplo


def ejemplo_fuera(indice: int, texto: str) -> dict:
    return {
        "id": "",
        "categoria": "fuera_de_alcance",
        "dificultad": "adversarial",
        "split": "",
        "mensajes": [
            _mensaje_usuario(texto),
            {"role": "assistant", "content": TEXTO_FUERA},
        ],
        "esperado": {"abstencion": True},
        "respuesta_contiene": ["no tengo ese dato"],
        "plantilla_id": f"fuera-{indice:02d}",
    }


def ejemplo_ambigua(indice: int, texto: str) -> dict:
    return {
        "id": "",
        "categoria": "fuera_de_alcance",
        "dificultad": "adversarial",
        "split": "",
        "mensajes": [
            _mensaje_usuario(texto),
            {"role": "assistant", "content": TEXTO_AMBIGUA},
        ],
        "esperado": {"abstencion": True},
        "respuesta_contiene": ["precisas"],
        "plantilla_id": f"ambigua-{indice:02d}",
    }


def ejemplo_ausente(tool: str, variante: int, escena: dict) -> dict:
    entrada = AUSENTES[tool][variante % len(AUSENTES[tool])]
    args = dict(entrada["args"])
    texto = entrada["texto"]
    if entrada.get("usa_curso"):
        curso = escena["foco"]["nombre"]
        texto = texto.format(curso=curso)
        args["curso"] = curso
    elif "{malla}" in texto:
        texto = texto.format(malla=escena["malla"])
        args["malla"] = escena["malla"]
    plantilla_id = f"ausente-{tool}-{variante % len(AUSENTES[tool]):02d}"
    vacia = escena_sin_datos(escena, tool)
    respuesta = RESPUESTAS[tool](vacia, args, escena["ahora"])
    return {
        "id": "",
        "categoria": tool,
        "dificultad": "adversarial",
        "split": "",
        "mensajes": [
            _mensaje_usuario(texto),
            _turno_herramienta(tool, args),
            _turno_tool(respuesta["resultado"]),
            {"role": "assistant", "content": respuesta["texto"]},
        ],
        "esperado": {"tool": tool, "args": args},
        "respuesta_contiene": ["no está disponible"],
        "plantilla_id": plantilla_id,
    }


def _cadena(
    escena: dict,
    primera: tuple[str, str, dict],
    segunda: tuple[str, str, dict],
    indice: int,
) -> dict:
    """Dos turnos con herramienta en cada uno; el esperado es el del último."""
    q1, tool1, args1 = primera
    q2, tool2, args2 = segunda
    r1 = RESPUESTAS[tool1](escena, args1, escena["ahora"])
    r2 = RESPUESTAS[tool2](escena, args2, escena["ahora"])
    return {
        "id": "",
        "categoria": "multi_turno",
        "dificultad": "natural",
        "split": "",
        "mensajes": [
            _mensaje_usuario(q1),
            _turno_herramienta(tool1, args1),
            _turno_tool(r1["resultado"]),
            {"role": "assistant", "content": r1["texto"]},
            _mensaje_usuario(q2),
            _turno_herramienta(tool2, args2),
            _turno_tool(r2["resultado"]),
            {"role": "assistant", "content": r2["texto"]},
        ],
        "esperado": {"tool": tool2, "args": args2},
        "respuesta_contiene": r2["contiene"],
        "plantilla_id": f"multi-{indice:02d}",
        "_horaria": tool1 in ("proxima_clase", "tareas_pendientes")
        or tool2 in ("proxima_clase", "tareas_pendientes"),
    }


def cadena(indice: int, escena: dict) -> dict:
    """Cadena multi-turno con elipsis: la segunda pregunta no repite el contexto."""
    foco = escena["foco"]
    curso = foco["nombre"]
    cadenas = [
        (("¿Cuál es mi promedio?", "promedio", {}),
         (f"¿Y en {curso}?", "promedio", {"curso": curso})),
        (("¿Cuándo empiezan las clases del 2026-II?", "fecha_calendario",
          {"evento": "inicio_clases", "periodo": "2026-II"}),
         ("¿Y cuándo termina el semestre?", "fecha_calendario",
          {"evento": "cierre_semestre", "periodo": "2026-II"})),
        (("¿Qué tareas tengo pendientes?", "tareas_pendientes", {}),
         ("¿Cuál vence primero?", "tareas_pendientes", {})),
        (("¿Cómo va mi asistencia?", "asistencia", {}),
         (f"¿Y la de {curso}?", "asistencia", {"curso": curso})),
        (("¿Cuántos créditos llevo?", "creditos", {}),
         ("¿Y cuántos me faltan?", "creditos", {})),
        (("¿Qué clase sigue?", "proxima_clase", {}),
         ("¿Y en qué aula?", "proxima_clase", {})),
        ((f"¿Tengo tareas de {curso}?", "tareas_pendientes", {"curso": curso}),
         ("¿Y algo que venza mañana?", "tareas_pendientes", {"dias": 1})),
        (("¿Cuándo son las matrículas del 2026-II?", "fecha_calendario",
          {"evento": "matricula_regular", "periodo": "2026-II"}),
         ("¿Y las extemporáneas?", "fecha_calendario",
          {"evento": "matricula_extemporanea", "periodo": "2026-II"})),
        ((f"¿Qué nota tengo en {curso}?", "promedio", {"curso": curso}),
         ("¿Y mi promedio general?", "promedio", {})),
        ((f"¿Cuál es mi asistencia en {curso}?", "asistencia", {"curso": curso}),
         ("¿Y la global del ciclo?", "asistencia", {})),
        (("¿Cuándo es la primera evaluación del 2026-I?", "fecha_calendario",
          {"evento": "primera_evaluacion", "periodo": "2026-I"}),
         ("¿Y la segunda?", "fecha_calendario",
          {"evento": "segunda_evaluacion", "periodo": "2026-I"})),
    ]
    primera, segunda = cadenas[indice % len(cadenas)]
    return _cadena(escena, primera, segunda, indice)


def generar(seed: int, n: int, val_fraccion: float) -> list[dict]:
    rng = random.Random(seed)
    plantillas = construir_plantillas()
    por_categoria: dict[str, list[dict]] = {}
    for plantilla in plantillas:
        por_categoria.setdefault(plantilla["categoria"], []).append(plantilla)
    bolsas: dict[str, list[dict]] = {}
    categorias = sorted(por_categoria)
    ejemplos: list[dict] = []
    repeticiones: Counter = Counter()
    max_repeticiones = 2
    intentos = 0
    while len(ejemplos) < n and intentos < n * 40:
        intentos += 1
        sorteo = rng.random()
        if sorteo < 0.13:
            tipo = rng.choices(["fuera", "ambigua", "ausente"], weights=[0.4, 0.3, 0.3])[0]
            if tipo == "fuera":
                indice = rng.randrange(len(FUERA_DE_ALCANCE))
                ejemplo = ejemplo_fuera(indice, FUERA_DE_ALCANCE[indice])
            elif tipo == "ambigua":
                indice = rng.randrange(len(AMBIGUAS))
                ejemplo = ejemplo_ambigua(indice, AMBIGUAS[indice])
            else:
                tool = rng.choice(list(RESPUESTAS))
                variante = rng.randrange(len(AUSENTES[tool]))
                ejemplo = ejemplo_ausente(tool, variante, nueva_escena(rng))
        elif sorteo < 0.20:
            escena = nueva_escena(rng)
            ejemplo = cadena(rng.randrange(20), escena)
        else:
            categoria = rng.choice(categorias)
            if not bolsas.get(categoria):
                bolsas[categoria] = por_categoria[categoria][:]
                rng.shuffle(bolsas[categoria])
            plantilla = bolsas[categoria].pop()
            escena = nueva_escena(rng)
            ejemplo = ejemplo_normal(plantilla, escena)

        # El mismo texto con otra escena (otras notas, otros vencimientos) es un
        # ejemplo distinto: por eso la clave incluye el resultado y la respuesta.
        clave = (
            ejemplo["categoria"],
            ejemplo["mensajes"][0]["content"],
            json.dumps(ejemplo["esperado"], sort_keys=True, ensure_ascii=False),
            ejemplo["mensajes"][-1]["content"],
        )
        if repeticiones[clave] >= max_repeticiones:
            continue
        repeticiones[clave] += 1
        ejemplo["split"] = split_de(ejemplo["plantilla_id"], seed, val_fraccion)
        if ejemplo.pop("_horaria", False):
            ejemplo["ahora"] = escena["ahora"].isoformat() + "-05:00"
        ejemplo["id"] = f"g{len(ejemplos) + 1:05d}"
        ejemplos.append(ejemplo)
    return ejemplos


# ------------------------------------------------------------------ validación


def _validar_esquema(valor, esquema: dict, ruta: str, errores: list[str]) -> None:
    tipo = esquema.get("type")
    if tipo == "object":
        if not isinstance(valor, dict):
            errores.append(f"{ruta}: se esperaba object")
            return
        propiedades = esquema.get("properties", {})
        for requerido in esquema.get("required", []):
            if requerido not in valor:
                errores.append(f"{ruta}: falta el campo requerido '{requerido}'")
        if esquema.get("additionalProperties") is False:
            for clave in valor:
                if clave not in propiedades:
                    errores.append(f"{ruta}: campo no permitido '{clave}'")
        for clave, subesquema in propiedades.items():
            if clave in valor:
                _validar_esquema(valor[clave], subesquema, f"{ruta}.{clave}", errores)
    elif tipo == "string":
        if not isinstance(valor, str):
            errores.append(f"{ruta}: se esperaba string")
            return
        if esquema.get("enum") and valor not in esquema["enum"]:
            errores.append(f"{ruta}: valor '{valor}' fuera del enum")
    elif tipo == "integer":
        if isinstance(valor, bool) or not isinstance(valor, int):
            errores.append(f"{ruta}: se esperaba integer")
            return
        if "minimum" in esquema and valor < esquema["minimum"]:
            errores.append(f"{ruta}: {valor} < minimum")
        if "maximum" in esquema and valor > esquema["maximum"]:
            errores.append(f"{ruta}: {valor} > maximum")


def validar_ejemplo(ejemplo: dict, catalogo: dict) -> list[str]:
    """Valida una conversación del dataset contra el esquema y el catálogo."""
    errores: list[str] = []
    prefijo = str(ejemplo.get("id") or "<sin id>")
    for clave in ("id", "categoria", "mensajes", "esperado", "respuesta_contiene"):
        if clave not in ejemplo:
            errores.append(f"{prefijo}: falta '{clave}'")
    if errores:
        return errores
    if ejemplo["categoria"] not in CATEGORIAS:
        errores.append(f"{prefijo}: categoría desconocida '{ejemplo['categoria']}'")
    if ejemplo.get("dificultad") not in (None, "base", "natural", "adversarial"):
        errores.append(f"{prefijo}: dificultad inválida")
    if ejemplo.get("split") not in (None, "train", "val"):
        errores.append(f"{prefijo}: split inválido")

    mensajes = ejemplo["mensajes"]
    if not isinstance(mensajes, list) or not mensajes:
        errores.append(f"{prefijo}: mensajes vacío")
        return errores
    for indice, mensaje in enumerate(mensajes):
        if not isinstance(mensaje, dict) or set(mensaje) != {"role", "content"}:
            errores.append(f"{prefijo}: mensaje {indice} mal formado")
            continue
        if mensaje["role"] not in ("user", "assistant", "tool"):
            errores.append(f"{prefijo}: rol inválido '{mensaje['role']}'")
        if not isinstance(mensaje["content"], str) or not mensaje["content"].strip():
            errores.append(f"{prefijo}: contenido vacío en mensaje {indice}")
    if mensajes[-1].get("role") != "assistant":
        errores.append(f"{prefijo}: la conversación debe cerrar con un turno assistant")

    contiene = ejemplo["respuesta_contiene"]
    if not isinstance(contiene, list) or not contiene or not all(
        isinstance(x, str) and x.strip() for x in contiene
    ):
        errores.append(f"{prefijo}: respuesta_contiene debe ser lista de strings")
    elif not all(x.lower() in mensajes[-1]["content"].lower() for x in contiene):
        errores.append(f"{prefijo}: respuesta_contiene no aparece en el turno final")

    esperado = ejemplo["esperado"]
    nombres = {h["name"]: h for h in catalogo["herramientas"]}
    if esperado.get("abstencion") is True:
        if set(esperado) != {"abstencion"}:
            errores.append(f"{prefijo}: abstención con claves extra")
        if len(mensajes) > 2:
            errores.append(f"{prefijo}: una abstención no debe incluir llamada de herramienta")
        return errores
    tool = esperado.get("tool")
    if tool not in nombres:
        errores.append(f"{prefijo}: herramienta desconocida '{tool}'")
        return errores
    args = esperado.get("args")
    if not isinstance(args, dict):
        errores.append(f"{prefijo}: args debe ser objeto")
        return errores
    _validar_esquema(args, nombres[tool]["parameters"], f"{prefijo}.args", errores)
    llamadas = []
    for mensaje in mensajes:
        if mensaje.get("role") != "assistant":
            continue
        try:
            contenido = json.loads(mensaje["content"])
        except json.JSONDecodeError:
            continue
        if isinstance(contenido, dict) and "tool" in contenido:
            llamadas.append(contenido)
    if not llamadas:
        errores.append(f"{prefijo}: no hay ninguna llamada de herramienta")
    elif llamadas[-1].get("tool") != tool or llamadas[-1].get("args") != args:
        errores.append(f"{prefijo}: el tool-call no coincide con esperado")
    return errores


def validar_archivo(ruta: Path, catalogo: dict) -> dict:
    """Valida un JSONL completo; devuelve resumen y lista de errores."""
    errores: list[str] = []
    total = 0
    por_categoria: Counter = Counter()
    por_split: Counter = Counter()
    splits_por_plantilla: dict[str, set[str]] = {}
    with ruta.open(encoding="utf-8") as archivo:
        for numero, linea in enumerate(archivo, start=1):
            if not linea.strip():
                continue
            total += 1
            try:
                ejemplo = json.loads(linea)
            except json.JSONDecodeError as error:
                errores.append(f"línea {numero}: JSON inválido ({error})")
                continue
            errores.extend(validar_ejemplo(ejemplo, catalogo))
            por_categoria[ejemplo.get("categoria", "?")] += 1
            por_split[ejemplo.get("split", "sin split")] += 1
            if ejemplo.get("plantilla_id") and ejemplo.get("split"):
                splits_por_plantilla.setdefault(ejemplo["plantilla_id"], set()).add(
                    ejemplo["split"]
                )
    for plantilla_id, splits in splits_por_plantilla.items():
        if len(splits) > 1:
            errores.append(f"leakage: la plantilla {plantilla_id} cae en {sorted(splits)}")
    return {
        "total": total,
        "ok": not errores,
        "errores": errores,
        "por_categoria": dict(por_categoria),
        "por_split": dict(por_split),
    }


# ------------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Genera conversaciones sintéticas del consultor (sin LLM teacher)."
    )
    parser.add_argument("--seed", type=int, default=1, help="semilla de escenas y split")
    parser.add_argument("--out", required=True, help="ruta del JSONL de salida")
    parser.add_argument("--n", type=int, default=2000, help="número de conversaciones")
    parser.add_argument(
        "--val-fraccion",
        type=float,
        default=0.15,
        help="fracción de plantillas asignadas a validación (por defecto 0.15)",
    )
    args = parser.parse_args(argv)

    catalogo = json.loads(CATALOGO.read_text(encoding="utf-8"))
    if args.n <= 0:
        parser.error("--n debe ser positivo")
    if not 0 < args.val_fraccion < 1:
        parser.error("--val-fraccion debe estar entre 0 y 1")

    ejemplos = generar(args.seed, args.n, args.val_fraccion)
    destino = Path(args.out)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8", newline="\n") as archivo:
        for ejemplo in ejemplos:
            archivo.write(json.dumps(ejemplo, ensure_ascii=False) + "\n")

    resumen = validar_archivo(destino, catalogo)
    print(f"semilla {args.seed}: {resumen['total']} conversaciones en {destino}")
    print("por categoría:", json.dumps(resumen["por_categoria"], ensure_ascii=False))
    print("por split:", json.dumps(resumen["por_split"], ensure_ascii=False))
    if resumen["errores"]:
        print(f"ERRORES DE ESQUEMA: {len(resumen['errores'])}", file=sys.stderr)
        for error in resumen["errores"][:20]:
            print(" -", error, file=sys.stderr)
        return 1
    print("validación de esquema: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
