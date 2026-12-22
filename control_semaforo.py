"""
Control del semáforo de SUMO desde Python (TraCI)
Cruce: Av. Javier Prado Este – Av. La Molina

Qué hace este script:
  1. Abre la simulación (escenario_original.sumocfg) en SUMO con ventana.
  2. Muestra las fases actuales del semáforo (índice, duración y estado).
  3. Cambia la duración de las fases que tú indiques en NUEVAS_DURACIONES.
  4. Cada 10 minutos simulados imprime cuántos vehículos están detenidos
     y cuántos pasaron, por cada carril que llega al cruce.

Cómo usarlo:
  - Abre cmd en la carpeta principal del proyecto (la que tiene este archivo)
    y ejecuta:   py control_semaforo.py
  - La primera vez, corre con NUEVAS_DURACIONES = {} para ver las fases
    y decidir qué índice es el verde de Javier Prado y cuál el de La Molina.
"""

import os
import sys

# --- 1. Encontrar TraCI (viene dentro de SUMO, en la carpeta tools) ---
if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
try:
    import traci
except ImportError:
    sys.exit("No se encontró TraCI. Revisa que SUMO_HOME esté configurado "
             "o instala con:  py -m pip install traci")

# --- 2. Configuración (cambia solo esta parte) ---------------------------
ARCHIVO_CFG = "escenario_original/escenario_original.sumocfg"  # escenario de OSM
USAR_VENTANA = True              # True = sumo-gui (se ve); False = sumo (más rápido)
DURACION_SIM = 3600              # segundos simulados (3600 = 1 hora)
INTERVALO = 600                  # cada cuántos segundos medir (600 = 10 min)

# Nuevas duraciones por índice de fase, en segundos.
# Ejemplo: {0: 88, 2: 25} -> fase 0 dura 88 s y fase 2 dura 25 s.
# Déjalo vacío {} para usar el semáforo que generó SUMO.
NUEVAS_DURACIONES = {}

# Si el cruce tiene varios semáforos, pon aquí el ID del que quieres controlar.
# Si lo dejas en None, se usa el que controla más carriles (el cruce principal).
ID_SEMAFORO = None
# --------------------------------------------------------------------------


def elegir_semaforo():
    """Devuelve el ID del semáforo a controlar."""
    ids = traci.trafficlight.getIDList()
    if not ids:
        sys.exit("La red no tiene semáforos.")
    print(f"\nSemáforos en la red: {len(ids)}")
    for i in ids:
        n = len(set(traci.trafficlight.getControlledLanes(i)))
        print(f"  - {i}  ({n} carriles)")
    if ID_SEMAFORO:
        return ID_SEMAFORO
    return max(ids, key=lambda i: len(set(traci.trafficlight.getControlledLanes(i))))


def mostrar_fases(tls):
    """Imprime las fases del programa activo del semáforo."""
    programa = traci.trafficlight.getProgram(tls)
    logica = [l for l in traci.trafficlight.getAllProgramLogics(tls)
              if l.programID == programa][0]
    ciclo = sum(f.duration for f in logica.phases)
    print(f"\nSemáforo: {tls}")
    print(f"Programa: {programa} | Ciclo total: {ciclo:.0f} s")
    print("Índice | Duración (s) | Estado (G=verde prioridad, g=verde cede, y=ámbar, r=rojo)")
    for k, f in enumerate(logica.phases):
        print(f"  {k:>4} | {f.duration:>12.0f} | {f.state}")
    return logica


def nombre_calle(carril):
    """Nombre de la calle de un carril (o su ID si OpenStreetMap no trae nombre)."""
    if carril.startswith(":"):
        return "Peatones / cruce interno"
    borde = traci.lane.getEdgeID(carril)
    try:
        nombre = traci.edge.getStreetName(borde)
    except traci.TraCIException:
        nombre = ""
    return nombre or f"(sin nombre) {borde}"


def mostrar_quien_tiene_verde(tls, logica):
    """Para cada fase, dice qué calles tienen verde (G o g)."""
    enlaces = traci.trafficlight.getControlledLinks(tls)
    print("\nCarriles que llegan al cruce:")
    for c in sorted(set(traci.trafficlight.getControlledLanes(tls))):
        print(f"   {c:<30} -> {nombre_calle(c)}")
    print("\nQué calle tiene VERDE en cada fase:")
    for k, f in enumerate(logica.phases):
        calles = set()
        for i, luz in enumerate(f.state):
            if luz in "Gg" and i < len(enlaces) and enlaces[i]:
                calles.add(nombre_calle(enlaces[i][0][0]))
        texto = ", ".join(sorted(calles)) if calles else "(ninguna: ámbar o rojo)"
        print(f"   Fase {k} ({f.duration:.0f} s): {texto}")


def cambiar_duraciones(tls, logica, nuevas):
    """Crea un programa nuevo con las duraciones indicadas y lo activa."""
    fases = []
    for k, f in enumerate(logica.phases):
        dur = float(nuevas.get(k, f.duration))
        fases.append(traci.trafficlight.Phase(dur, f.state, dur, dur))
    nueva = traci.trafficlight.Logic("propuesto", 0, 0, fases)
    traci.trafficlight.setProgramLogic(tls, nueva)
    traci.trafficlight.setProgram(tls, "propuesto")
    print("\n>>> Nuevo programa aplicado:")
    mostrar_fases(tls)


def main():
    binario = "sumo-gui" if USAR_VENTANA else "sumo"
    traci.start([binario, "-c", ARCHIVO_CFG, "--start", "--quit-on-end"])

    tls = elegir_semaforo()
    logica = mostrar_fases(tls)
    mostrar_quien_tiene_verde(tls, logica)
    if NUEVAS_DURACIONES:
        cambiar_duraciones(tls, logica, NUEVAS_DURACIONES)

    carriles = sorted(set(traci.trafficlight.getControlledLanes(tls)))
    pasaron = {c: set() for c in carriles}   # vehículos distintos vistos por carril

    paso = 0
    while paso < DURACION_SIM and traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()
        paso += 1
        for c in carriles:
            pasaron[c].update(traci.lane.getLastStepVehicleIDs(c))

        if paso % INTERVALO == 0:
            detenidos = sum(traci.lane.getLastStepHaltingNumber(c) for c in carriles)
            total = sum(len(v) for v in pasaron.values())
            print(f"\n[{paso // 60} min] Detenidos ahora: {detenidos} | "
                  f"Vehículos que llegaron al cruce en el intervalo: {total}")
            for c in carriles:
                print(f"   {c:<30} pasaron {len(pasaron[c]):>4} | "
                      f"detenidos {traci.lane.getLastStepHaltingNumber(c):>3}")
            pasaron = {c: set() for c in carriles}

    traci.close()
    print("\nSimulación terminada.")


if __name__ == "__main__":
    main()
