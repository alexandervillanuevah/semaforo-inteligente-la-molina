"""
MTLCS – Semáforo predictivo con red neuronal + algoritmo genético + MPC
Implementación del método de Chen, Chen y Hsiung (2016), IEEE ITSC,
adaptado a UN cruce: Av. Javier Prado Este – Av. La Molina (SUMO).

Pasos (se corren en este orden, desde la carpeta del escenario):

  py semaforo_inteligente.py preparar            -> crea demanda, detectores y configuración
  py semaforo_inteligente.py recolectar          -> simula el semáforo actual y guarda conteos cada 10 min
  py semaforo_inteligente.py entrenar            -> entrena la red neuronal (BPNN 4-6-1) y mide su error
  py semaforo_inteligente.py evaluar --semillas 10   -> compara 3 escenarios:
        A = semáforo actual (200 s)  B = Webster (160 s)  C = propuesto (MTLCS)
  py semaforo_inteligente.py evaluar --gui       -> igual, pero muestra la simulación C en SUMO

Datos: Lavarello (2026), tesis PUCP, conteo con dron del 9 de setiembre de 2025.

Requisitos: SUMO instalado (SUMO_HOME) y numpy  (py -m pip install numpy)
Opcional: scipy (py -m pip install scipy) para la prueba de Wilcoxon.

Correspondencia con el artículo
  III.A  Predicción BPNN ............ clase BPNN, comando "entrenar"
  III.B  Optimización con AG ........ funciones no_fitness() y algoritmo_genetico()
         Ajustes (ec. 7-12) ......... funcion ajustar_verdes()
  III.C  Control MPC (ec. 13-15) .... funcion predecir_horizonte() y comando "evaluar"
  IV     Experimentos ............... comandos "entrenar" y "evaluar"
"""

import argparse
import csv
import gzip
import json
import math
import os
import random
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
try:
    import sumolib
    import traci
except ImportError:
    sys.exit("No se encontró SUMO/TraCI. Revisa SUMO_HOME o instala: py -m pip install traci sumolib")
import numpy as np

# =============================================================================
# CONFIGURACIÓN (cambia solo esta parte)
# =============================================================================
CARPETA = "proyecto"            # aquí se guardan todos los archivos que crea este script
RED = os.path.join("red", "red_cruce.net.xml.gz")   # red del cruce (OSM Web Wizard)
INTERVALO = 600                 # 10 minutos, como en el artículo (t_int)
DIAS_RECOLECCION = 10           # días simulados para entrenar (1200 + 144 muestras)

# -----------------------------------------------------------------------------
# DATOS DEL CRUCE: Lavarello (2026), tesis PUCP, Anexo A.
# Conteo con dron del 9 de setiembre de 2025, 15 min críticos (7:15-7:30 a. m.).
# Acceso = de dónde VIENEN los vehículos. Todos los vehículos cuentan igual.
# -----------------------------------------------------------------------------
CONTEO_15MIN = {
    "S": {"frente": 124, "derecha": 2, "izquierda": 445},   # suben por Av. La Molina
    "N": {"frente": 142, "derecha": 5, "izquierda": 0},     # bajan por Av. La Molina
    "O": {"frente": 380, "derecha": 4, "izquierda": 42},    # Javier Prado, vienen del oeste
    "E": {"frente": 363, "derecha": 1, "izquierda": 6},     # Javier Prado, vienen del este
}
# Hacia dónde avanzan al llegar al cruce (lo detecta "preparar" con la red)
SENTIDO_DE_ACCESO = {"S": "Norte", "N": "Sur", "O": "Este", "E": "Oeste"}

# Composición por acceso, en vehículos de esos 15 min (Anexo A).
# bus = buses + Corredor Rojo; pesado = camiones + tráilers.
COMPOSICION = {
    "S": {"auto": 500, "moto": 29, "bus": 28, "pesado": 14},
    "N": {"auto": 98,  "moto": 15, "bus": 26, "pesado": 8},
    "O": {"auto": 386, "moto": 13, "bus": 10, "pesado": 17},
    "E": {"auto": 302, "moto": 38, "bus": 12, "pesado": 18},
}

# Factor de hora punta (Tabla 4 de la tesis): en la hora completa pasaron 5080
# vehículos, no 4 x 1514. Tasa en hora punta (veh/h) = conteo 15 min x 4 x FHP.
FHP = 5080 / (4 * 1514)

# SUPUESTO (declararlo en el informe): perfil del resto del día. La tesis solo
# mide la punta de la mañana; la hora 7 (= 1.0) usa sus datos y el resto es una
# fracción, según el tráfico típico de Google Maps. Dos puntas: 7 h y 18 h.
FACTOR_HORA = [0.10, 0.07, 0.05, 0.05, 0.10, 0.30, 0.70, 1.00, 0.95, 0.75, 0.65, 0.65,
               0.70, 0.70, 0.65, 0.65, 0.70, 0.85, 1.00, 0.90, 0.70, 0.50, 0.35, 0.20]

# -----------------------------------------------------------------------------
# SEMÁFOROS FIJOS (duración en s de cada fase, en orden)
# -----------------------------------------------------------------------------
# A = actual (tesis, Fig. 14): ciclo 200 s, 3 fases. Las fases 2 y 3 empiezan
#     juntas: el giro a la izquierda desde el sur choca con los que bajan del norte.
SEMAFORO_ACTUAL = [
    (100, "JP"),          # Fase 1: Javier Prado, ambos sentidos
    (3, "JP_ambar"),
    (21, "todo_rojo"),
    (42, "LM_ambos"),     # Fases 2 y 3 juntas: bajan del norte + suben del sur
    (3, "N_ambar"),
    (26, "S_solo"),       # Fase 3 sola: suben del sur + giro a la izquierda
    (3, "S_ambar"),
    (2, "todo_rojo"),
]
# B = Webster propuesto por la tesis (Fig. 73): ciclo 160 s, 3 fases sin cruces.
SEMAFORO_WEBSTER = [
    (61, "JP"), (3, "JP_ambar"), (3, "todo_rojo"),
    (48, "S_solo"), (3, "S_ambar"), (3, "todo_rojo"),
    (32, "N_solo"), (3, "Nsolo_ambar"), (4, "todo_rojo"),
]

# --- Red neuronal (artículo: 4 entradas, 6 ocultas, 1 salida, 350 muestras,
#     60 ciclos, tasa de aprendizaje 0.8) ---
N_ENTRADAS = 4
N_OCULTAS = 6
N_ENTRENAMIENTO = 1200          # artículo: 350 (con más datos la red supera a la persistencia)
N_PRUEBA = 144                  # un día completo de prueba
CICLOS = 60
TASA_APRENDIZAJE = 0.8
# Mejora propia (no está en el artículo): agregar la hora del día como entrada.
# False = réplica exacta del artículo (4 entradas). True = 4 conteos + hora (6 entradas).
USAR_HORA = True

# --- Algoritmo genético (artículo, sección III.B.1) ---
POBLACION = 100
PROB_CRUCE = 0.8
PROB_MUTACION = 0.1
GENERACIONES = 30
RETENCION = 0.30                # se conserva el 30 %, se reemplaza el 70 %
BITS = 7                        # cada verde va de 0 a 127 s (codificación binaria)

# --- Pesos de la función de costo ("no-fitness") ---
W1, W2, W3 = 1.0, 1.0, 0.3      # E1 colas, E2 vía perpendicular, E3 cambio brusco
TFP = 2.0                       # segundos que tarda un vehículo en cruzar (por carril)

# --- Límites de seguridad (ec. 11-12) ---
VERDE_MIN = 15                  # s
VERDE_MAX = 120                 # s
L_DIFF = 10                     # máximo cambio entre periodos, s

# --- Evaluación: horario simulado (la tesis solo tiene datos de la mañana) ---
EVAL_DESDE = 5                  # h: inicio de la simulación (5-6 h = calentamiento)
EVAL_HASTA = 11                 # h: fin. Los indicadores se miden de 6 a 11 h.

# --- Control predictivo (ec. 13-14) ---
HORIZONTE = 3                   # F = 3 intervalos futuros (30 min)

# Archivos que crea el script
ARCH_RUTAS = os.path.join(CARPETA, "demanda.rou.xml")
ARCH_DET = os.path.join(CARPETA, "detectores.det.xml")
ARCH_CFG = os.path.join(CARPETA, "escenario_proyecto.sumocfg")
ARCH_INFO = os.path.join(CARPETA, "cruce.json")
ARCH_CONTEOS = os.path.join(CARPETA, "conteos.csv")
ARCH_MODELO = os.path.join(CARPETA, "modelo_bpnn.npz")
ARCH_SEM_ACTUAL = os.path.join(CARPETA, "semaforo_actual_200s.add.xml")
ARCH_SEM_WEBSTER = os.path.join(CARPETA, "semaforo_webster_160s.add.xml")
ARCH_RESULTADOS = os.path.join(CARPETA, "resultados_A_B_C.csv")
CARPETA_SALIDAS = os.path.join(CARPETA, "salidas")   # salidas de SUMO (se pueden borrar)
os.makedirs(CARPETA_SALIDAS, exist_ok=True)
# =============================================================================


# ----------------------------------------------------------------------------
# Utilidades de la red
# ----------------------------------------------------------------------------
def rumbo(edge):
    """Dirección (grados) en la que avanza una vía, usando su forma."""
    forma = edge.getShape()
    (x0, y0), (x1, y1) = forma[-2], forma[-1]
    return math.degrees(math.atan2(y1 - y0, x1 - x0)) % 360


def rumbo_inicio(edge):
    """Dirección (grados) con la que sale una vía del cruce."""
    forma = edge.getShape()
    (x0, y0), (x1, y1) = forma[0], forma[1]
    return math.degrees(math.atan2(y1 - y0, x1 - x0)) % 360


def movimiento(e_in, e_out):
    """frente, derecha, izquierda o vuelta (en U), según el ángulo del giro."""
    d = (rumbo_inicio(e_out) - rumbo(e_in) + 540) % 360 - 180
    if abs(d) < 45:
        return "frente"
    if 45 <= d < 135:
        return "izquierda"
    if -135 < d <= -45:
        return "derecha"
    return "vuelta"


def misma_eje(a, b):
    """True si dos rumbos están en el mismo eje (paralelos u opuestos)."""
    d = abs(a - b) % 180
    return d < 45 or d > 135


def nombre(edge):
    return edge.getName() or f"(sin nombre) {edge.getID()}"


def caminar(edge, metros, hacia_atras, vclase="passenger"):
    """Recorre vías de frente (hacia atrás o adelante) hasta sumar 'metros'."""
    total, actual, vistos = edge.getLength(), edge, {edge.getID()}
    while total < metros:
        vecinos = actual.getIncoming() if hacia_atras else actual.getOutgoing()
        candidatos = [e for e in vecinos if e.getID() not in vistos and e.allows(vclase)
                      and not e.getID().startswith(":")]
        if not candidatos:
            break
        r = rumbo(actual)
        actual = min(candidatos, key=lambda e: min(abs(rumbo(e) - r), 360 - abs(rumbo(e) - r)))
        vistos.add(actual.getID())
        total += actual.getLength()
    return actual


def analizar_cruce(red):
    """Encuentra el semáforo principal, sus accesos y los agrupa por eje."""
    semaforos = red.getTrafficLights()
    if not semaforos:
        sys.exit("La red no tiene semáforos.")
    tls = max(semaforos, key=lambda t: len(t.getConnections()))
    accesos = {}
    for carril_in, carril_out, enlace in tls.getConnections():
        e_in, e_out = carril_in.getEdge(), carril_out.getEdge()
        # Ignorar cruces peatonales y vías internas: solo accesos vehiculares
        if (e_in.getID().startswith(":") or e_in.getFunction() in ("walkingarea", "crossing")
                or not any(carril_in.allows(v) for v in ("passenger", "bus", "motorcycle", "truck"))):
            continue
        a = accesos.setdefault(e_in.getID(), {"edge": e_in.getID(), "nombre": nombre(e_in),
                                              "carriles": set(), "salidas": set(), "enlaces": set()})
        a["carriles"].add(carril_in.getID())
        a["salidas"].add(e_out.getID())
        a["enlaces"].add(enlace)
    lista = sorted(accesos.values(), key=lambda a: -len(a["carriles"]))
    # Agrupar por eje: grupo 0 = eje del acceso con más carriles
    r0 = rumbo(red.getEdge(lista[0]["edge"]))
    for a in lista:
        a["grupo"] = 0 if misma_eje(rumbo(red.getEdge(a["edge"])), r0) else 1
        a["carriles"], a["salidas"], a["enlaces"] = (sorted(a["carriles"]), sorted(a["salidas"]),
                                                     sorted(a["enlaces"]))
    lista.sort(key=lambda a: (a["grupo"], -len(a["carriles"])))
    nombres_grupo = {}
    for g in (0, 1):
        ns = [a["nombre"] for a in lista if a["grupo"] == g]
        nombres_grupo[g] = max(set(ns), key=ns.count) if ns else f"Eje {g}"
    return tls.getID(), lista, nombres_grupo


# ----------------------------------------------------------------------------
# Programas fijos del semáforo (escenarios A y B)
# ----------------------------------------------------------------------------
def luz(fase, acceso, mov):
    """Color de un enlace en una fase. acceso: S, N, O, E o 'peaton'; mov: recto o izq."""
    jp = acceso in ("O", "E")
    if fase == "JP":
        return ("G" if mov == "recto" else "g") if jp else ("G" if acceso == "peaton" else "r")
    if fase == "JP_ambar":
        return "y" if jp else "r"
    if fase == "LM_ambos":   # suben del sur (izquierda cede el paso) + bajan del norte
        if acceso == "S":
            return "G" if mov == "recto" else "g"
        return "G" if (acceso == "N" and mov == "recto") else "r"
    if fase == "N_ambar":    # el norte pasa a ámbar; el sur sigue
        if acceso == "S":
            return "G" if mov == "recto" else "g"
        return "y" if (acceso == "N" and mov == "recto") else "r"
    if fase == "S_solo":
        return "G" if acceso == "S" else "r"
    if fase == "S_ambar":
        return "y" if acceso == "S" else "r"
    if fase == "N_solo":
        return "G" if acceso == "N" else "r"
    if fase == "Nsolo_ambar":  # fin de N_solo (Webster): solo el norte en ámbar
        return "y" if acceso == "N" else "r"
    return "r"               # todo_rojo


def escribir_programa(red, tls_id, accesos, plan, nombre_prog, archivo):
    tls = red.getTLS(tls_id)
    # Número de luces: el mayor índice de enlace del semáforo (incluye cruces peatonales)
    n = 0
    with gzip.open(RED, "rt", encoding="utf-8") if RED.endswith(".gz") else open(RED, encoding="utf-8") as f:
        for _, e in ET.iterparse(f):
            if e.tag == "connection" and e.get("tl") == tls_id:
                n = max(n, int(e.get("linkIndex", -1)) + 1, int(e.get("linkIndex2", -1)) + 1)
            elif e.tag == "tlLogic" and e.get("id") == tls_id:
                n = max([n] + [len(ph.get("state")) for ph in e.findall("phase")])
            e.clear() if e.tag in ("edge", "connection") else None
    acceso_de_edge = {a["edge"]: a["acceso"] for a in accesos}
    enlace = {}                                       # índice -> (acceso, recto/izq)
    for c_in, c_out, i in tls.getConnections():
        e_in = c_in.getEdge()
        mov = movimiento(e_in, c_out.getEdge()) if not e_in.getID().startswith(":") else "frente"
        enlace[i] = (acceso_de_edge.get(e_in.getID(), "peaton"),
                     "izq" if mov in ("izquierda", "vuelta") else "recto")
    lineas = [f'<additional>', f'  <tlLogic id="{tls_id}" type="static" programID="{nombre_prog}" offset="0">']
    for dur, fase in plan:
        estado = "".join(luz(fase, *enlace.get(i, ("peaton", "recto"))) for i in range(n))
        lineas.append(f'    <phase duration="{dur}" state="{estado}"/>  <!-- {fase} -->')
    lineas += ['  </tlLogic>', '</additional>']
    with open(archivo, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas))


# ----------------------------------------------------------------------------
# Paso 1: PREPARAR (demanda Poisson, detectores, configuración)
# ----------------------------------------------------------------------------
def preparar(dias):
    red = sumolib.net.readNet(RED, withPrograms=True)
    tls_id, accesos, nombres_grupo = analizar_cruce(red)

    # Sentido de cada acceso (hacia dónde avanzan los autos al llegar al cruce)
    codigo_de_sentido = {v: k for k, v in SENTIDO_DE_ACCESO.items()}
    for a in accesos:
        r = rumbo(red.getEdge(a["edge"]))
        a["sentido"] = ("Este" if r < 45 or r >= 315 else "Norte" if r < 135
                        else "Oeste" if r < 225 else "Sur")
        a["acceso"] = codigo_de_sentido.get(a["sentido"])
    sentidos = [a["sentido"] for a in accesos]
    if len(set(sentidos)) < len(sentidos) or None in [a["acceso"] for a in accesos]:
        print("AVISO: no se pudo asignar un acceso de la tesis a cada vía; revisa los volúmenes.")

    print(f"\nSemáforo: {tls_id}")
    print("Accesos (datos de Lavarello 2026, hora punta = conteo 15 min x 4 x FHP):")
    for a in accesos:
        c = CONTEO_15MIN.get(a["acceso"], {})
        total = sum(c.values())
        a["veh_h_punta"] = round(total * 4 * FHP)
        print(f"  Acceso {a['acceso']} ({a['nombre'][:24]:<24} hacia el {a['sentido']:<6}) | "
              f"{len(a['carriles'])} carriles | {a['veh_h_punta']:>5} veh/h | "
              f"frente {c.get('frente', 0) / max(total, 1):.0%}, derecha {c.get('derecha', 0) / max(total, 1):.0%}, "
              f"izquierda {c.get('izquierda', 0) / max(total, 1):.0%}")

    tipos = {"auto": "passenger", "moto": "motorcycle", "bus": "bus", "pesado": "truck"}
    rng = random.Random(1)
    lineas = ['<routes>',
              '  <vType id="auto" vClass="passenger" sigma="0.5"/>',
              '  <vType id="moto" vClass="motorcycle" sigma="0.6" latAlignment="arbitrary"/>',
              '  <vType id="bus" vClass="bus" length="12" sigma="0.3"/>',
              '  <vType id="pesado" vClass="truck" sigma="0.3"/>']
    flujos = []
    for i, a in enumerate(accesos):
        e_in = red.getEdge(a["edge"])
        conteo = CONTEO_15MIN.get(a["acceso"], {})
        total = sum(conteo.values())
        if total == 0:
            continue
        # Salidas del cruce agrupadas por movimiento (sin vueltas en U)
        por_mov = {}
        for s in (red.getEdge(x) for x in a["salidas"]):
            por_mov.setdefault(movimiento(e_in, s), []).append(s)
        destinos = []
        for mov, n in conteo.items():
            if n == 0:
                continue
            salidas = por_mov.get(mov) or por_mov.get("frente", [])
            if not por_mov.get(mov):
                print(f"  AVISO: el acceso {a['acceso']} no tiene salida '{mov}' en la red; va de frente.")
            destinos += [(s, n / total / len(salidas)) for s in salidas]
        comp = COMPOSICION.get(a["acceso"], {"auto": 1})
        n_comp = sum(comp.values())
        for tipo, cant in comp.items():
            frac = cant / n_comp
            vc = tipos[tipo]
            if frac == 0 or not e_in.allows(vc):
                continue
            origen = caminar(e_in, 250, hacia_atras=True, vclase=vc)
            for s, p_dest in destinos:
                if not s.allows(vc):
                    continue
                fin = caminar(s, 150, hacia_atras=False, vclase=vc)
                for d in range(dias):
                    var_dia = rng.gauss(1.0, 0.05)
                    for h in range(24):
                        tasa = a["veh_h_punta"] * FACTOR_HORA[h] * var_dia * frac * p_dest / 3600
                        if tasa <= 0:
                            continue
                        ini = d * 86400 + h * 3600
                        flujos.append((ini, f'  <flow id="f{i}_{tipo}_{s.getID()}_{d}_{h}" type="{tipo}" '
                                            f'begin="{ini}" end="{ini + 3600}" period="exp({tasa:.6f})" '
                                            f'from="{origen.getID()}" via="{e_in.getID()}" to="{fin.getID()}" '
                                            f'departLane="best" departSpeed="max"/>'))
    flujos.sort(key=lambda x: x[0])
    lineas += [f for _, f in flujos] + ['</routes>']
    with open(ARCH_RUTAS, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas))

    # Detectores: e1 (conteo) a 30 m de la línea de pare; e2 (cola) en los últimos 150 m
    det = ['<additional>']
    for a in accesos:
        for c in a["carriles"]:
            largo = red.getLane(c).getLength()
            det.append(f'  <inductionLoop id="e1_{c}" lane="{c}" pos="{max(0.5, largo - 30):.1f}" '
                       f'period="{INTERVALO}" file="salidas/conteo_e1.xml"/>')
            det.append(f'  <laneAreaDetector id="e2_{c}" lane="{c}" pos="{max(0, largo - 150):.1f}" '
                       f'endPos="{largo - 0.5:.1f}" period="{INTERVALO}" file="salidas/cola_e2.xml"/>')
    det.append('</additional>')
    with open(ARCH_DET, "w", encoding="utf-8") as f:
        f.write("\n".join(det))

    # Programas del semáforo: A (actual, 200 s) y B (Webster, 160 s)
    escribir_programa(red, tls_id, accesos, SEMAFORO_ACTUAL, "actual_200s", ARCH_SEM_ACTUAL)
    escribir_programa(red, tls_id, accesos, SEMAFORO_WEBSTER, "webster_160s", ARCH_SEM_WEBSTER)

    with open(ARCH_CFG, "w", encoding="utf-8") as f:
        f.write(f"""<configuration>
  <input>
    <net-file value="../red/red_cruce.net.xml.gz"/>
    <route-files value="demanda.rou.xml"/>
    <additional-files value="detectores.det.xml,{os.path.basename(ARCH_SEM_ACTUAL)}"/>
  </input>
  <processing>
    <time-to-teleport value="300"/>
    <ignore-route-errors value="true"/>
  </processing>
  <report><no-step-log value="true"/><no-warnings value="true"/></report>
</configuration>""")

    with open(ARCH_INFO, "w", encoding="utf-8") as f:
        json.dump({"tls": tls_id, "accesos": accesos, "grupos": nombres_grupo}, f, ensure_ascii=False, indent=1)
    print(f"\nListo: {len(flujos)} flujos Poisson para {dias} días -> {ARCH_RUTAS}, {ARCH_DET}, {ARCH_CFG}")


# ----------------------------------------------------------------------------
# Paso 2: RECOLECTAR conteos con el semáforo actual (escenario A)
# ----------------------------------------------------------------------------
def leer_conteos_e1(info, archivo=os.path.join(CARPETA_SALIDAS, "conteo_e1.xml")):
    """Suma los vehículos por acceso e intervalo a partir de los detectores e1."""
    carril_acceso = {c: a["edge"] for a in info["accesos"] for c in a["carriles"]}
    conteo = {}
    for _, elem in ET.iterparse(archivo):
        if elem.tag == "interval":
            carril = elem.get("id")[3:]
            k = int(float(elem.get("begin")) // INTERVALO)
            acc = carril_acceso[carril]
            conteo.setdefault(k, {}).setdefault(acc, 0)
            conteo[k][acc] += int(float(elem.get("nVehContrib")))
            elem.clear()
    return conteo


def recolectar(dias, semilla):
    """Simula los días EN PARALELO (un día por núcleo del procesador) y junta los conteos."""
    info = json.load(open(ARCH_INFO, encoding="utf-8"))
    nucleos = max(1, min(dias, (os.cpu_count() or 2) - 1))
    print(f"Simulando {dias} días con el semáforo actual, {nucleos} a la vez "
          f"(tu PC tiene {os.cpu_count()} núcleos)...")
    procesos, pendientes, terminados = [], list(range(dias)), 0
    while pendientes or procesos:
        while pendientes and len(procesos) < nucleos:
            d = pendientes.pop(0)
            p = subprocess.Popen([sumolib.checkBinary("sumo"), "-c", ARCH_CFG,
                                  "--begin", str(d * 86400), "--end", str((d + 1) * 86400),
                                  "--seed", str(semilla + d), "--output-prefix", f"dia{d}_",
                                  "--no-step-log", "--duration-log.disable"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            procesos.append((d, p))
        for d, p in procesos[:]:
            if p.poll() is not None:
                procesos.remove((d, p))
                terminados += 1
                print(f"  Día {d + 1} listo ({terminados}/{dias})")
        time.sleep(2)
    conteo = {}
    for d in range(dias):
        parcial = leer_conteos_e1(info, os.path.join(CARPETA_SALIDAS, f"dia{d}_conteo_e1.xml"))
        for k, v in parcial.items():
            conteo.setdefault(k, {}).update(v)
    accesos = [a["edge"] for a in info["accesos"]]
    with open(ARCH_CONTEOS, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["intervalo", "dia", "hora"] + accesos)
        for k in sorted(conteo):
            t = k * INTERVALO
            w.writerow([k, t // 86400, round((t % 86400) / 3600, 2)] + [conteo[k].get(a, 0) for a in accesos])
    print(f"Listo: {len(conteo)} intervalos de 10 min guardados en {ARCH_CONTEOS}")


# ----------------------------------------------------------------------------
# Paso 3: red neuronal BPNN (artículo III.A)
# ----------------------------------------------------------------------------
class BPNN:
    """Perceptrón multicapa 4-6-1 con retropropagación (sigmoide), como el artículo."""

    def __init__(self, n_in=N_ENTRADAS, n_oc=N_OCULTAS, semilla=0):
        r = np.random.default_rng(semilla)
        self.W1 = r.uniform(-0.5, 0.5, (n_in, n_oc))
        self.b1 = np.zeros(n_oc)
        self.W2 = r.uniform(-0.5, 0.5, (n_oc, 1))
        self.b2 = np.zeros(1)

    @staticmethod
    def _sig(z):
        return 1 / (1 + np.exp(-z))

    def predecir(self, X):
        h = self._sig(X @ self.W1 + self.b1)
        return self._sig(h @ self.W2 + self.b2).ravel()

    def entrenar(self, X, y, ciclos=CICLOS, lr=TASA_APRENDIZAJE, semilla=0):
        """Un ciclo = todas las muestras una vez, en orden aleatorio (artículo IV.B.1.c)."""
        r = np.random.default_rng(semilla)
        errores = []
        for _ in range(ciclos):
            for i in r.permutation(len(X)):
                x, t = X[i], y[i]
                h = self._sig(x @ self.W1 + self.b1)
                o = self._sig(h @ self.W2 + self.b2)
                d_o = (o - t) * o * (1 - o)
                d_h = (d_o @ self.W2.T) * h * (1 - h)
                self.W2 -= lr * np.outer(h, d_o)
                self.b2 -= lr * d_o
                self.W1 -= lr * np.outer(x, d_h)
                self.b1 -= lr * d_h
            errores.append(float(np.mean((self.predecir(X) - y) ** 2)))   # ec. 16
        return errores


def ventanas(serie, n=N_ENTRADAS):
    X = np.array([serie[i - n:i] for i in range(n, len(serie))], dtype=float)
    y = np.array(serie[n:], dtype=float)
    return X, y


def entradas(x_escalado, horas):
    """Arma la matriz de entrada: 4 conteos escalados (+ hora del día si USAR_HORA)."""
    x_escalado = np.atleast_2d(x_escalado)
    if not USAR_HORA:
        return x_escalado
    h = np.atleast_1d(horas)
    return np.c_[x_escalado, (np.sin(2 * np.pi * h / 24) + 1) / 2, (np.cos(2 * np.pi * h / 24) + 1) / 2]


def n_entradas():
    return N_ENTRADAS + (2 if USAR_HORA else 0)


def mape(real, pred):
    real, pred = np.asarray(real, float), np.asarray(pred, float)
    m = real > 0
    return float(np.mean(np.abs(real[m] - pred[m]) / real[m]) * 100)   # ec. 17


def entrenar():
    info = json.load(open(ARCH_INFO, encoding="utf-8"))
    filas = list(csv.DictReader(open(ARCH_CONTEOS, encoding="utf-8")))
    horas = np.array([float(f["hora"]) for f in filas])[N_ENTRADAS:]
    modelo = {}
    fin = N_ENTRENAMIENTO + N_PRUEBA
    print(f"\nPrueba con {N_PRUEBA} intervalos no usados en el entrenamiento "
          f"({'4 conteos + hora' if USAR_HORA else '4 conteos, como el artículo'})")
    print(f"{'Acceso':<26} {'MAPE 6-22h':>11} {'MAPE 24h':>9} {'MAE':>6} | "
          f"{'Persistencia: MAPE 6-22h':>24} {'MAE':>6} | ¿Mejor?")
    for a in info["accesos"]:
        serie = [float(f[a["edge"]]) for f in filas]
        X, y = ventanas(serie)
        if len(X) < fin:
            sys.exit(f"Muy pocos datos ({len(X)} muestras; se necesitan {fin}). Recolecta más días.")
        lo, hi = float(min(serie)), float(max(serie))
        esc = lambda v: (np.asarray(v) - lo) / (hi - lo + 1e-9)
        Xall = entradas(esc(X), horas)
        red = BPNN(n_in=n_entradas())
        errores = red.entrenar(Xall[:N_ENTRENAMIENTO], esc(y[:N_ENTRENAMIENTO]))
        yte, per = y[N_ENTRENAMIENTO:fin], X[N_ENTRENAMIENTO:fin, -1]
        pred = red.predecir(Xall[N_ENTRENAMIENTO:fin]) * (hi - lo + 1e-9) + lo
        dia = (horas[N_ENTRENAMIENTO:fin] >= 6) & (horas[N_ENTRENAMIENTO:fin] < 22)
        m_dia, m_24 = mape(yte[dia], pred[dia]), mape(yte, pred)
        mae_red, mae_per = float(np.mean(abs(yte - pred))), float(np.mean(abs(yte - per)))
        p_dia = mape(yte[dia], per[dia])
        print(f"{a['nombre'][:25]:<26} {m_dia:>10.1f}% {m_24:>8.1f}% {mae_red:>6.1f} | "
              f"{p_dia:>23.1f}% {mae_per:>6.1f} | {'sí' if mae_red < mae_per else 'no'}")
        modelo[a["edge"]] = (red, lo, hi)
    print(f"\nError de entrenamiento final (ec. 16): {errores[-1]:.5f}")
    print("Nota: el MAPE 24 h sube por la noche, cuando pasan pocos autos y un error de 3 "
          "vehículos ya es 30 %. El artículo evalúa de 6:00 a 22:00.")
    np.savez(ARCH_MODELO, **{f"{k}|{p}": getattr(r, p) for k, (r, _, _) in modelo.items()
                             for p in ("W1", "b1", "W2", "b2")},
             **{f"{k}|esc": np.array([lo, hi]) for k, (_, lo, hi) in modelo.items()})
    print(f"\nModelo guardado en {ARCH_MODELO} ({n_entradas()}-{N_OCULTAS}-1, {CICLOS} ciclos, "
          f"{N_ENTRENAMIENTO} muestras de entrenamiento, {N_PRUEBA} de prueba)")


def cargar_modelo(info):
    if not os.path.exists(ARCH_MODELO):
        return None
    z = np.load(ARCH_MODELO)
    modelo = {}
    for a in info["accesos"]:
        k = a["edge"]
        r = BPNN(n_in=n_entradas())
        for p in ("W1", "b1", "W2", "b2"):
            setattr(r, p, z[f"{k}|{p}"])
        lo, hi = z[f"{k}|esc"]
        modelo[k] = (r, float(lo), float(hi))
    return modelo


def predecir_horizonte(modelo, historia, acceso, hora_siguiente=0.0):
    """Ec. 13-14: predicción recursiva F intervalos y promedio ponderado w_f = F - f."""
    hist = list(historia[-N_ENTRADAS:])
    if modelo is None or len(hist) < N_ENTRADAS:
        return float(hist[-1]) if hist else 0.0          # sin modelo: persistencia
    red, lo, hi = modelo[acceso]
    preds = []
    for f in range(HORIZONTE):
        x = (np.array(hist[-N_ENTRADAS:]) - lo) / (hi - lo + 1e-9)
        h = (hora_siguiente + f * INTERVALO / 3600) % 24
        p = float(red.predecir(entradas(x, h))[0] * (hi - lo + 1e-9) + lo)
        preds.append(max(p, 0.0))
        hist.append(p)
    pesos = [HORIZONTE - f for f in range(HORIZONTE)]
    return sum(w * p for w, p in zip(pesos, preds)) / sum(pesos)


# ----------------------------------------------------------------------------
# Paso 4: algoritmo genético (artículo III.B)
# ----------------------------------------------------------------------------
def decodificar(crom, k):
    """Cromosoma binario -> verde (s) de cada una de las k fases principales."""
    return [int("".join(map(str, crom[i * BITS:(i + 1) * BITS])), 2) for i in range(k)]


def no_fitness(verdes, datos, previo, ciclo):
    """
    Adaptación de las ec. 2-6 a un solo cruce (menor = mejor).
    datos[j] = [(cola, llegadas previstas en 10 min), ...] de los accesos que
    tienen verde en la fase j.
      E1: el verde de cada fase debe alcanzar para vaciar la cola + las llegadas
          previstas de cada uno de sus accesos (como Qr y Ql del artículo).
      E2: vehículos que se acumulan en los accesos en rojo mientras la fase tiene
          verde (verde x tasa de llegada de los demás, como AVGup y AVGdown).
      E3: evitar cambios bruscos respecto al verde anterior (como |GTn - GTp|).
      (E4 del artículo, intersecciones a dos cuadras, no aplica: es un solo cruce.)
    """
    k = len(verdes)
    total = sum(ll for j in range(k) for _, ll in datos[j])
    e1 = e2 = e3 = 0.0
    for j in range(k):
        for cola, ll in datos[j]:
            demanda = (cola + ll * ciclo / INTERVALO) * TFP
            e1 += abs(verdes[j] - demanda)
        tasa_otros = (total - sum(ll for _, ll in datos[j])) / INTERVALO
        e2 += verdes[j] * tasa_otros
        e3 += abs(verdes[j] - previo[j])
    return W1 * e1 + W2 * e2 + W3 * e3


def algoritmo_genetico(datos, previo, ciclo, semilla=None):
    r = random.Random(semilla)
    k = len(previo)
    L = k * BITS
    pobl = [[r.randint(0, 1) for _ in range(L)] for _ in range(POBLACION)]
    costo = lambda c: no_fitness(decodificar(c, k), datos, previo, ciclo)
    for _ in range(GENERACIONES):
        costos = [costo(c) for c in pobl]
        aptitud = [1 / (1 + c) for c in costos]                 # menor costo = más aptitud
        orden = sorted(range(POBLACION), key=lambda i: costos[i])
        n_ret = int(RETENCION * POBLACION)
        nueva = [pobl[i][:] for i in orden[:n_ret]]             # se conserva el 30 %
        hijos = []
        while len(hijos) < POBLACION - n_ret:
            p1, p2 = r.choices(pobl, weights=aptitud, k=2)      # selección por ruleta
            h1, h2 = p1[:], p2[:]
            if r.random() < PROB_CRUCE:                         # cruce de 1 punto
                c = r.randint(1, L - 1)
                h1, h2 = p1[:c] + p2[c:], p2[:c] + p1[c:]
            for h in (h1, h2):
                if r.random() < PROB_MUTACION:                  # mutación: cambia un gen al azar
                    j = r.randrange(L)
                    h[j] = 1 - h[j]
                hijos.append(h)
        # el 70 % restante: la mitad hijos y la mitad cromosomas nuevos al azar
        n_hijos = (POBLACION - n_ret) // 2
        aleatorios = [[r.randint(0, 1) for _ in range(L)] for _ in range(POBLACION - n_ret - n_hijos)]
        pobl = nueva + hijos[:n_hijos] + aleatorios
    mejor = min(pobl, key=costo)
    return decodificar(mejor, k)


def ajustar_verdes(gt_ag, previo, verde_disponible):
    """Ec. 8-12: suavizar, normalizar al ciclo, limitar el cambio y los extremos."""
    k = len(previo)
    upd = [(3 * gt_ag[j] + 1 * previo[j]) / 4 for j in range(k)]          # ec. 8
    s = sum(upd) or 1
    nor = [upd[j] / s * verde_disponible for j in range(k)]                # ec. 9-10
    final = []
    for j in range(k):
        v = nor[j]
        if abs(previo[j] - v) > L_DIFF:                                     # ec. 11
            v = previo[j] - L_DIFF if previo[j] > v else previo[j] + L_DIFF
        final.append(min(max(v, VERDE_MIN), VERDE_MAX))                    # ec. 12
    return final


# ----------------------------------------------------------------------------
# Semáforo: identificar las fases principales y cambiar sus duraciones
# ----------------------------------------------------------------------------
def fases_principales(tls, info):
    """Fases con verde (sin ámbar) y los accesos que atiende cada una.
    Con la estructura de Webster: Javier Prado (O+E), La Molina sur, La Molina norte."""
    logica = [l for l in traci.trafficlight.getAllProgramLogics(tls)
              if l.programID == traci.trafficlight.getProgram(tls)][0]
    acceso_de_enlace = {e: a["edge"] for a in info["accesos"] for e in a["enlaces"]}
    principal = {}                                   # accesos atendidos -> índice de fase
    for k, f in enumerate(logica.phases):
        if "y" in f.state:
            continue
        accesos = frozenset(acceso_de_enlace[i] for i, luz in enumerate(f.state)
                            if luz in "Gg" and i in acceso_de_enlace)
        if accesos and (accesos not in principal or
                        f.duration > logica.phases[principal[accesos]].duration):
            principal[accesos] = k
    if len(principal) < 2:
        sys.exit("No se pudo identificar las fases de verde del semáforo.")
    orden = sorted(principal.items(), key=lambda x: x[1])
    fases = [k for _, k in orden]
    accesos = [set(a) for a, _ in orden]
    ciclo = sum(f.duration for f in logica.phases)
    fijo = ciclo - sum(logica.phases[k].duration for k in fases)
    return logica, fases, accesos, ciclo, fijo


def aplicar_verdes(tls, logica, fases, verdes):
    nuevas = []
    for k, f in enumerate(logica.phases):
        d = float(round(verdes[fases.index(k)])) if k in fases else f.duration
        nuevas.append(traci.trafficlight.Phase(d, f.state, d, d))
    fase_actual = traci.trafficlight.getPhase(tls)
    traci.trafficlight.setProgramLogic(tls, traci.trafficlight.Logic("mtlcs", 0, fase_actual, nuevas))
    traci.trafficlight.setProgram(tls, "mtlcs")
    traci.trafficlight.setPhase(tls, fase_actual)


# ----------------------------------------------------------------------------
# Paso 5: EVALUAR  A (actual) vs B (Webster) vs C (propuesto)
# ----------------------------------------------------------------------------
def resumen_tripinfo(archivo, dia):
    """Indicadores de los vehículos que salen entre EVAL_DESDE+1 y EVAL_HASTA.
    'Punta' = los que salen entre 7:00 y 9:00."""
    espera, perdida, paradas, duracion, espera_punta = [], [], [], [], []
    for _, e in ET.iterparse(archivo):
        if e.tag == "tripinfo":
            hora = (float(e.get("depart")) - dia * 86400) / 3600
            if not (EVAL_DESDE + 1 <= hora < EVAL_HASTA):
                e.clear()
                continue
            espera.append(float(e.get("waitingTime")))
            perdida.append(float(e.get("timeLoss")))
            paradas.append(float(e.get("waitingCount")))
            duracion.append(float(e.get("duration")))
            if 7 <= hora < 9:
                espera_punta.append(float(e.get("waitingTime")))
            e.clear()
    return {"vehiculos": len(espera), "espera_media_s": float(np.mean(espera)),
            "espera_punta_s": float(np.mean(espera_punta)) if espera_punta else 0.0,
            "perdida_media_s": float(np.mean(perdida)), "duracion_media_s": float(np.mean(duracion)),
            "paradas_medias": float(np.mean(paradas))}


def correr_fijo(dia, semilla, escenario):
    """A = semáforo actual (200 s); B = Webster (160 s)."""
    out = os.path.join(CARPETA_SALIDAS, f"viajes_{escenario}_semilla{semilla}.xml")
    extra = []
    if escenario == "B":
        extra = ["--additional-files", f"{ARCH_DET},{ARCH_SEM_WEBSTER}"]
    subprocess.run([sumolib.checkBinary("sumo"), "-c", ARCH_CFG,
                    "--begin", str(dia * 86400 + EVAL_DESDE * 3600),
                    "--end", str(dia * 86400 + EVAL_HASTA * 3600), "--seed", str(semilla),
                    "--tripinfo-output", out, "--tripinfo-output.write-unfinished",
                    "--duration-log.disable"] + extra, check=True)
    return resumen_tripinfo(out, dia)


def correr_mtlcs(dia, semilla, gui=False, verbose=True):
    """C = propuesto. Parte de la estructura de Webster (3 fases separadas, 160 s)
    y cada 10 min la red neuronal predice y el algoritmo genético reparte el verde."""
    info = json.load(open(ARCH_INFO, encoding="utf-8"))
    modelo = cargar_modelo(info)
    if modelo is None and verbose:
        print("Aviso: no hay modelo entrenado; se predice con persistencia.")
    out = os.path.join(CARPETA_SALIDAS, f"viajes_C_semilla{semilla}.xml")
    traci.start([sumolib.checkBinary("sumo-gui" if gui else "sumo"), "-c", ARCH_CFG,
                 "--additional-files", f"{ARCH_DET},{ARCH_SEM_WEBSTER}",
                 "--begin", str(dia * 86400 + EVAL_DESDE * 3600),
                 "--end", str(dia * 86400 + EVAL_HASTA * 3600),
                 "--seed", str(semilla), "--tripinfo-output", out,
                 "--tripinfo-output.write-unfinished"] + (["--start"] if gui else []))
    tls = info["tls"]
    logica, fases, accesos_fase, ciclo, fijo = fases_principales(tls, info)
    verde_disp = ciclo - fijo
    previo = [logica.phases[k].duration for k in fases]
    codigo = {a["edge"]: a.get("acceso", a["edge"]) for a in info["accesos"]}
    nombres = ["+".join(sorted(codigo[e] for e in acc)) for acc in accesos_fase]
    historia = {a["edge"]: [] for a in info["accesos"]}
    t = dia * 86400 + EVAL_DESDE * 3600
    while t < dia * 86400 + EVAL_HASTA * 3600:
        t += INTERVALO
        traci.simulationStep(float(t))                                # avanzar 10 minutos
        por_acceso = {}
        for a in info["accesos"]:
            por_carril = [traci.inductionloop.getLastIntervalVehicleNumber(f"e1_{c}") for c in a["carriles"]]
            n = sum(por_carril)
            historia[a["edge"]].append(n)
            # hora del intervalo que se predice (columna "hora" = inicio del intervalo)
            pred = predecir_horizonte(modelo, historia[a["edge"]], a["edge"],
                                      hora_siguiente=(t % 86400) / 3600)
            # Carril crítico (como en el método de Webster): el verde debe alcanzar para el
            # carril más cargado, no para el promedio. Su parte del total se toma del último
            # intervalo medido y se aplica a la predicción de la red neuronal.
            parte = max(por_carril) / n if n else 1 / len(a["carriles"])
            cola = max(traci.lanearea.getLastStepHaltingNumber(f"e2_{c}") for c in a["carriles"])
            por_acceso[a["edge"]] = (cola, pred * parte)
        datos = [[por_acceso[e] for e in acc] for acc in accesos_fase]
        gt_ag = algoritmo_genetico(datos, previo, ciclo, semilla=int(t))
        verdes = ajustar_verdes(gt_ag, previo, verde_disp)
        aplicar_verdes(tls, logica, fases, verdes)
        if verbose and int(t) % 3600 == 0:
            h = int((t % 86400) // 3600)
            print(f"  {h:02d}:00  verdes: " + " | ".join(f"{n}: {v:.0f} s" for n, v in zip(nombres, verdes)))
        previo = verdes
    traci.close()
    return resumen_tripinfo(out, dia)


def _tarea(args):
    """Una corrida (escenario, semilla). Se ejecuta en un proceso aparte."""
    esc, dia, s_ = args
    if esc == "C":
        return esc, s_, correr_mtlcs(dia, s_, gui=False, verbose=False)
    return esc, s_, correr_fijo(dia, s_, esc)


def evaluar(dia, semillas, gui):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    print(f"\nEvaluando el día {dia}, de {EVAL_DESDE}:00 a {EVAL_HASTA}:00, con {semillas} semilla(s)...")
    R = {"A": [None] * semillas, "B": [None] * semillas, "C": [None] * semillas}
    tareas = [(esc, dia, s_) for s_ in range(1, semillas + 1) for esc in ("A", "B", "C")]
    if gui:   # la primera simulación C se muestra en SUMO; el resto corre en paralelo
        print("Mostrando en SUMO el escenario C, semilla 1...")
        R["C"][0] = correr_mtlcs(dia, 1, gui=True, verbose=True)
        tareas.remove(("C", dia, 1))
    nucleos = max(1, min(len(tareas), (os.cpu_count() or 2) - 1))
    print(f"{len(tareas)} simulaciones, {nucleos} a la vez...")
    with ProcessPoolExecutor(max_workers=nucleos) as ex:
        futuros = [ex.submit(_tarea, t) for t in tareas]
        for n, f in enumerate(as_completed(futuros), 1):
            esc, s_, res = f.result()
            R[esc][s_ - 1] = res
            print(f"  {n}/{len(tareas)} listo: escenario {esc}, semilla {s_} "
                  f"(espera media {res['espera_media_s']:.1f} s)")
    filas = [("Espera media por vehículo (s)", "espera_media_s"),
             ("Espera media en hora punta 7-9 h (s)", "espera_punta_s"),
             ("Pérdida de tiempo media (s)", "perdida_media_s"),
             ("Tiempo de viaje medio (s)", "duracion_media_s"),
             ("Paradas por vehículo", "paradas_medias"),
             ("Vehículos que completaron el viaje", "vehiculos")]
    m = lambda esc, k: float(np.mean([x[k] for x in R[esc]]))
    cambio = lambda c, ref: (c - ref) / ref * 100 if ref else 0.0
    print(f"\n{'Indicador':<40} {'A actual':>9} {'B Webster':>10} {'C propuesto':>12} {'C vs A':>8} {'C vs B':>8}")
    resultado = []
    for txt, k in filas:
        a_, b_, c_ = m("A", k), m("B", k), m("C", k)
        print(f"{txt:<40} {a_:>9.2f} {b_:>10.2f} {c_:>12.2f} {cambio(c_, a_):>7.1f}% {cambio(c_, b_):>7.1f}%")
        resultado.append([txt, round(a_, 2), round(b_, 2), round(c_, 2),
                          round(cambio(c_, a_), 1), round(cambio(c_, b_), 1)])
    if semillas >= 6:
        try:
            from scipy.stats import wilcoxon
            for ref in ("A", "B"):
                p = wilcoxon([x["espera_media_s"] for x in R["C"]],
                             [x["espera_media_s"] for x in R[ref]]).pvalue
                print(f"Wilcoxon pareado C vs {ref} (espera media, {semillas} semillas): p = {p:.4f}")
        except ImportError:
            print("\n(Instala scipy para la prueba de Wilcoxon: py -m pip install scipy)")
    else:
        print("\n(Con 6 semillas o más se calcula la prueba de Wilcoxon.)")
    with open(ARCH_RESULTADOS, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["indicador", "A_actual_200s", "B_webster_160s", "C_propuesto",
                    "cambio_C_vs_A_%", "cambio_C_vs_B_%"])
        w.writerows(resultado)
    print(f"\nResultados guardados en {ARCH_RESULTADOS}")


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MTLCS (Chen et al., 2016) en SUMO")
    ap.add_argument("paso", choices=["preparar", "recolectar", "entrenar", "evaluar"])
    ap.add_argument("--dias", type=int, default=DIAS_RECOLECCION + 1,
                    help="días de demanda a generar (preparar) o a recolectar")
    ap.add_argument("--dia", type=int, default=None, help="día a evaluar (por defecto, el último)")
    ap.add_argument("--semillas", type=int, default=1, help="repeticiones para comparar A, B y C")
    ap.add_argument("--gui", action="store_true", help="ver la simulación C en SUMO")
    ap.add_argument("--semilla", type=int, default=1)
    args = ap.parse_args()

    if args.paso == "preparar":
        preparar(args.dias)
    elif args.paso == "recolectar":
        recolectar(min(args.dias, DIAS_RECOLECCION), args.semilla)
    elif args.paso == "entrenar":
        entrenar()
    elif args.paso == "evaluar":
        # Por defecto se evalúa el día siguiente a los de entrenamiento (datos no vistos)
        dia = args.dia if args.dia is not None else DIAS_RECOLECCION
        evaluar(dia, args.semillas, args.gui)
