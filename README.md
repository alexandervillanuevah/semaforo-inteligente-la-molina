# Semáforo inteligente: Av. Javier Prado con Av. La Molina

Un semáforo que **predice cuántos vehículos llegarán** y ajusta sus tiempos de verde cada 10 minutos. Lo probamos en simulación con SUMO y lo comparamos con el semáforo actual del cruce (Lima, Perú).

## Resultado

**La espera media por vehículo bajó 13.7 %** frente al semáforo actual: de 77.7 a 67.0 segundos.

![Espera media por vehículo](graficos/espera_media.png)

| De 6 a 11 a. m., promedio de 10 simulaciones | Actual (200 s) | Webster (160 s) | Propuesto |
|---|---|---|---|
| Espera media por vehículo (s) | 77.7 | 75.1 | **67.0** |
| Espera en hora punta, 7 a 9 a. m. (s) | 83.1 | 87.0 | **79.8** |
| Tiempo de viaje medio (s) | 151.9 | 147.9 | **137.7** |
| Paradas por vehículo | 2.32 | 2.05 | **1.82** |

- La mejora en la espera media es significativa frente a ambos planes (Wilcoxon y prueba de signos, p = 0.002).
- **En hora punta, la mejora frente al semáforo actual (4.0 %) no es significativa** (p = 0.084). El sistema ayuda más cuando la demanda cambia.

*Webster* es el método clásico para calcular un semáforo de tiempos fijos.

- En el acceso sur, el más cargado, la espera bajó de 163 a 96 segundos.
- Pasaron unos 1,800 vehículos más por mañana.

Más detalle en la [presentación](presentacion.pdf).

## Cómo funciona

1. **Medir:** detectores simulados cuentan los vehículos de cada acceso.
2. **Predecir:** una red neuronal estima las llegadas de los próximos 30 minutos.
3. **Optimizar:** un algoritmo genético busca los mejores tiempos de verde.
4. **Aplicar:** el semáforo cambia sin detener el tráfico y el ciclo se repite.

El método se basa en Chen, Chen y Hsiung (2016), adaptado a un solo cruce.

## Límites

- Es una simulación, no una prueba en la calle.
- Los conteos reales cubren la hora punta de la mañana; el resto se estimó.
- La red neuronal se entrenó con datos simulados.
- No incluye peatones, paradas de buses ni cruces vecinos.

## Cómo ejecutarlo

Necesitas [SUMO](https://eclipse.dev/sumo/) instalado y Python 3.

```bash
pip install -r requirements.txt
python semaforo_inteligente.py entrenar
python semaforo_inteligente.py evaluar --semillas 10
```

Para rehacer todo desde cero, ejecuta antes `preparar` y `recolectar`.

## Datos

- **Conteos vehiculares:** Lavarello Calderón, M. K. (2026), [tesis PUCP](https://repositorio.pucp.edu.pe/items/d1cc85c0-ab87-48f8-9a39-45f948ccb185).
- **Perfil horario:** aforo P09 de Av. La Molina, entregado por la ATU (2026) tras una solicitud de acceso a la información pública.
- **Mapa del cruce:** © colaboradores de [OpenStreetMap](https://www.openstreetmap.org/copyright), licencia ODbL.

## Equipo

Trabajo final de Máquinas de Aprendizaje (UNALM, 2026): Leonardo Frías, Arturo Ramírez, Marcell Rojas, Aarón Saavedra y Alexander Villanueva.

**Alexander Villanueva** gestionó ante la ATU la solicitud de los datos oficiales de tráfico.
