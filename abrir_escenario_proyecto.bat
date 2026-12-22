@echo off
cd /d "%~dp0"
if not exist proyecto\escenario_proyecto.sumocfg (
  echo Primero ejecuta: py semaforo_inteligente.py preparar
  pause
  exit /b
)
rem Abre el escenario A (semaforo actual, 200 s) desde las 7:00 de la manana
sumo-gui -c proyecto\escenario_proyecto.sumocfg --begin 25200 --end 36000 --delay 50
