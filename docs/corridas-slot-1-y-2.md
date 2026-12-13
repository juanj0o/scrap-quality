# Runbook de DOES para el agente que toma el relevo

El compañero trae el ZIP oficial de DOES v1.0 y activa la VPN institucional. El agente realiza el resto desde el equipo del compañero. Debe usar **la cuenta institucional, el scratch y los slots del compañero**. Los slots son asignaciones por conexión. Los hostnames que obtuvo Juanjo son evidencia de su sesión y pueden cambiar para otra cuenta.

## 1. Preparar el equipo local y la primera conexión

Trabajá en un checkout limpio de la rama de este PR. Usá Python local 3.12 o superior, Git y OpenSSH. En Mac, mantené el equipo enchufado, con la tapa abierta y `caffeinate` activo mientras se transfieren datos y se supervisan las colas. En Linux con systemd, usá `systemd-inhibit --what=sleep --mode=block` en su lugar. No instales Codex ni configures sesiones del agente en el laboratorio.

1. Leé el [manual de acceso](https://it-ing-udesa.github.io/02-acceso.html) y el [SLA](https://it-ing-udesa.github.io/07-acuerdo-de-nivel-de-servicio.html). Verificá que la VPN esté conectada. Si el servidor indica una reserva, respetá la reapertura que anuncia.
2. Determiná el usuario SSH institucional del compañero y configurá este bloque en su `~/.ssh/config`. Conservá cualquier configuración previa y completá el marcador con **su usuario**, jamás con el del autor del PR.

   ```sshconfig
   Host labo
       HostName labs004.udesa.edu.ar
       User USUARIO_INSTITUCIONAL
       ServerAliveInterval 10
       ServerAliveCountMax 2
   ```

3. Primera conexión, desde una terminal local:

   ```bash
   ssh -o SetEnv=LAB_SLOT=1 labo 'hostname'
   ```

   El titular ingresa personalmente su autenticación si hace falta. Verificá una huella nueva con la universidad antes de aceptarla. Para habilitar automatización, usá una clave existente autorizada o generá una Ed25519 dedicada con `ssh-keygen` y registrá **solo la clave pública** por el procedimiento que acepte el laboratorio. Si se admite `ssh-copy-id`, ejecutalo con el alias y la ruta de esa clave pública. Cargá la clave en el agente SSH local si tiene frase de paso. No copies claves privadas ni configures contraseñas en scripts. Si el ingreso inicial o el registro de la clave necesita intervención, ese paso corresponde al titular.
4. Probá ambos slots **uno después del otro**:

   ```bash
   ssh -o BatchMode=yes -o SetEnv=LAB_SLOT=1 labo 'hostname'
   ssh -o BatchMode=yes -o SetEnv=LAB_SLOT=2 labo 'hostname'
   ```

   Deben responder dos hostnames distintos. Si falla `BatchMode`, resolvé la autenticación antes de automatizar. Si ambos devuelven el mismo hostname, verificá la asignación con soporte. El límite es de dos conexiones activas por usuario contando SSH, SCP, SFTP y rsync. Las herramientas de este PR serializan sus conexiones. No sumes sesiones manuales durante una transferencia.

## 2. Identificar el dataset y transferirlo desde el equipo local

En el equipo local, desde la raíz del repo, configurá `DOES_ZIP` con la ruta absoluta de la copia del compañero y `UNTIL` con el día y la hora de fin de su sesión supervisada en Argentina. Sustituí los marcadores antes de ejecutar.

```bash
export DOES_ZIP='/ruta/real/DOES.zip'
export UNTIL='AAAA-MM-DD HH:MM'
python3 scripts/does_lab_queues.py --data "$DOES_ZIP" --until "$UNTIL" --preflight
```

El preflight muestra hostname, GPU, memoria, procesos de cómputo, CPU, RAM, scratch y cuota. Confirmá que los recursos estén disponibles y que cada corrida quepa en la ventana. El ZIP debe pesar **17.480.359.463 bytes** y tener MD5 **`6dcaf015ec78b47e58d382bbd57a49e6`**. No descargar DOES desde el laboratorio.

Desde el equipo local, usá este orden. En Mac, anteponé `caffeinate -is` a ambos comandos:

```bash
python3 scripts/stage_does_from_mac.py --slot 2 --data "$DOES_ZIP"
python3 scripts/stage_does_from_mac.py --slot 1 --data "$DOES_ZIP"
```

El script verifica el original, envía tramos al scratch de cada máquina y verifica el MD5 remoto antes de promover `.incoming` a `DOES.zip`. Si se corta, repetí el mismo comando para continuar el parcial. El ZIP remoto queda en `$HOME/scratch/downloads/does-v1/DOES.zip`. Podés empezar la cola 2 una vez listo su entorno y, con el monitor activo, continuar la copia del slot 1 desde el equipo local. Los dos scripts comparten un bloqueo de SSH. Como referencia, el enlace anterior subió a alrededor de 1,5 MB/s, unas tres horas **por copia completa**. Scratches de slots distintos no comparten archivos.

## 3. Aprovisionar PyTorch CUDA y pesos sin depender de Internet en el laboratorio

Usá **Linux x86-64, CPython 3.12, PyTorch 2.15.0+cu132, Torchvision 0.29.2+cu132, NumPy 2.5.5 y Pillow 13.0.0**. El archivo de requisitos fija el entorno documentado en el slot 2, incluidas sus dependencias. En el slot 1 validamos offline esa misma pareja Torch/Torchvision y Pillow con un forward CUDA, reutilizando Torch ya instalado en un entorno propio. Tu compañero puede aprovisionar ambos desde cero con el mismo conjunto de versiones. El propósito es igualar software y recetas. El equipo físico y el orden numérico de la GPU pueden variar.

1. En el **equipo local con Internet**, descargá las ruedas para **la plataforma remota**, aunque el equipo local sea un Mac ARM. Usá Bash. Verificá primero en cada slot `uname -m`, `python3.12 --version`, `ldd --version` y `nvidia-smi`. Este ejemplo corresponde a los slots observados, Linux x86-64 con glibc 2.39.

   ```bash
   mkdir -p .lab-assets/wheels .lab-assets/weights
   platforms=()
   for version in {17..39}; do platforms+=(--platform "manylinux_2_${version}_x86_64"); done
   python3 -m pip download --only-binary=:all: --no-deps --implementation cp --python-version 3.12 --abi cp312 "${platforms[@]}" --platform manylinux2014_x86_64 --extra-index-url https://download.pytorch.org/whl/cu132 --dest .lab-assets/wheels -r configs/tiles/requirements-lab-cu132.txt
   ```

   Si alguna rueda falta, identificá el paquete/tag que falta y resolvelo en el equipo local manteniendo el pin. No sustituyas silenciosamente la versión CUDA o la arquitectura. Conservá el wheelhouse fuera de Git, por ejemplo con una exclusión local en `.git/info/exclude`: `/.lab-assets/`.
2. También en el **equipo local**, descargá estos tres pesos oficiales de Torchvision. El coordinador coteja el prefijo SHA-256 del nombre antes de subir cada uno.

   ```bash
   for name in convnext_tiny-983f1562.pth resnet18-f37072fd.pth resnet50-11ad3fa6.pth; do curl -fL "https://download.pytorch.org/models/$name" -o ".lab-assets/weights/$name" || break; done
   ```

3. Desde el **equipo local**, para cada slot por separado, copiá las ruedas con una sola conexión `rsync` y después instalalas en **su scratch remoto**. Ejemplo para slot 2, repetí con `slot=1` para el otro. Hacé estas transferencias manuales antes de arrancar los monitores o coordiná la exclusión de conexiones con el agente.

   ```bash
   slot=2
   ssh -o BatchMode=yes -o SetEnv=LAB_SLOT="$slot" labo 'mkdir -p "$HOME/scratch/work/does-wheelhouse" "$HOME/scratch/work/venvs"'
   rsync -av --partial -e "ssh -T -o BatchMode=yes -o SetEnv=LAB_SLOT=$slot" .lab-assets/wheels/ labo:scratch/work/does-wheelhouse/
   ssh -o BatchMode=yes -o SetEnv=LAB_SLOT="$slot" labo 'set -eu; export UV_CACHE_DIR="$HOME/scratch/work/cache/uv-does"; venv="$HOME/scratch/work/venvs/scrap-quality-does-cu132"; uv venv --offline --python /usr/bin/python3.12 "$venv"; uv pip install --offline --no-index --no-deps --python "$venv/bin/python" "$HOME"/scratch/work/does-wheelhouse/*.whl; "$venv/bin/python" -c "import torch, torchvision, numpy, PIL; assert torch.__version__ == \"2.15.0+cu132\"; assert torchvision.__version__ == \"0.29.2+cu132\"; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(), torch.ones(2,device=\"cuda\").sum().item())"; realpath "$venv/bin"; uv pip freeze --python "$venv/bin/python"'
   ```

   Si ya existe un entorno con esos pines, validalo y reutilizalo. No modifiques un entorno de otro proyecto. Usá la ruta terminada en `/bin/python` de tu scratch y pasala al coordinador con `--python`. No uses `realpath` sobre el ejecutable, porque resolvería el enlace a Python del sistema y perdería el virtualenv. El venv, las ruedas, el dataset y la caché de ImageNet quedan en scratch, fuera del home NFS.

## 4. Lanzar y supervisar

Desde el **equipo local**, usá la ruta remota verificada de Python. Si los dos slots tienen la misma ruta absoluta en su propio scratch, podés lanzar ambos con un comando. Si se preparan por separado, agregá `--slots 2` o `--slots 1` y ejecutá un coordinador por slot, con la ruta correspondiente. El bloqueo local serializa sus conexiones. En Mac anteponé `caffeinate -is` al comando. Podés ejecutar el coordinador en un tmux local para conservar la consola, manteniendo la supervisión.

```bash
python3 scripts/does_lab_queues.py --data "$DOES_ZIP" --until "$UNTIL" --weights .lab-assets/weights --python '/ruta/remota/verificada/venv/bin/python'
```

El coordinador sube el commit exacto mediante Git bundle y precarga los pesos adecuados. Cada slot ejecuta una cola en su propio **tmux remoto**. Dentro de cada fase hay una sola corrida de GPU a la vez. El supervisor detiene trabajo ante pérdida prolongada de contacto y reserva 15 minutos para resultados. Una corrida que no entra en la ventana queda pospuesta. Confirmá por log que cada corrida realmente arrancó.

| Slot | ID y orden | Configuración específica |
| --- | --- | --- |
| 1 | `does-iv-s0` | PreActResNet18 aleatoria, recortes, CE sin ponderación |
| 1 | `does-v-resnet50-s0` | ResNet50 ImageNet, 50 épocas con todo entrenable, CE sin ponderación |
| 1 | `does-focal-g2-s0` | PreActResNet18 aleatoria, pesos inversos, focal con gamma 2 |
| 1 | `does-ii-iii-raw-s0` | Una PreActResNet18 aleatoria sobre `raw`, ocho clases, CE con pesos inversos. Evalúa el mismo checkpoint sobre los 176 `raw` (III) y 8.131 recortes (II). |
| 2 | `does-convnext-tiny-smoke-s0` | ImageNet, hasta ocho recortes por clase y split, una época congelada y una descongelada. Solo validación. |
| 2 | `does-convnext-tiny-full-s0` | ImageNet, CE con pesos inversos, 5 épocas congelada y 45 de fine-tuning |
| 2 | `does-resnet18-ft-s0` | ImageNet, misma receta de ajuste que ConvNeXt |

Receta común: **50 épocas, 256 × 256, batch 32, semilla 0, Adam 0,001, weight decay 0, sin aumentación**, selección por **accuracy de validación** y evaluación final del mejor checkpoint. En fine-tuning, LR **0,0001** después de descongelar. Todos usan los manifiestos versionados de este checkout. Las corridas de aumentación y la CNN propia ya completadas quedan fuera de esta cola.

## 5. Cierre y entrega

- El coordinador trae cada corrida completa a `experiments/does-lab-<fecha>/<run_id>/`, valida los SHA-256 y conserva los archivos de configuración, historial, métricas, predicciones, checkpoint y log. También registra el commit, slot y hostname. Para II/III, `metrics.json.test` es III y `metrics.json.test_tiles` es II.
- Validá 50 filas de historial para cada corrida completa, la época elegida y una predicción por ID del test correspondiente. ConvNeXt smoke debe tener dos épocas y solo validación. Registrá los IDs terminados y los pospuestos, y entregá los artefactos al equipo por el destino acordado. Al repo subí solo el resumen y métricas pequeñas. Los pesos, el ZIP y las predicciones masivas se preservan fuera de Git.
- Si se corta el coordinador, comprobá el estado después de recuperar acceso. Para volver a supervisar o recuperar paquetes de una campaña existente, usá `--attach experiments/does-lab-<fecha> --slots <slot>` con el mismo `--until`. `tmux` mantiene el proceso ante cortes breves. Si el trabajador terminó por pérdida de contacto o reinicio, guardá el intento anterior. Si el intento tiene `last.pt`, el entrenador puede retomarlo manualmente con el mismo comando y `--resume`, manteniendo juntos `last.pt`, `best.pt`, `history.csv` y `config.json`. Las colas de este PR arrancan campañas nuevas. Para un intento previo sin `last.pt`, hace falta entrenar desde cero. Consultá la [guía de reanudación](como-entrenar.md#si-la-corrida-se-corta). Evitá relanzar las corridas ya verificadas.

### Apagar la computadora local durante una corrida

Para lanzar **solo el slot que ya tiene el ZIP y el entorno CUDA**, agregá `--slots 2 --detach` al comando de lanzamiento (cambiá el número si corresponde). Guardá la ruta de campaña que imprime el comando y esperá a que confirme el inicio de la sesión tmux antes de apagar la computadora. El modo desacoplado conserva el límite horario remoto de `--until` y empaqueta cada corrida en scratch. La desconexión local no detiene el trabajador en ese modo.

Cuando vuelvas a conectar la VPN, ejecutá el coordinador con `--attach experiments/does-lab-<fecha>`, el mismo `--slots`, `--data` y `--until` para bajar los artefactos. También se puede recuperar después del límite de cómputo si los archivos siguen en scratch. Una campaña iniciada sin `--detach` conserva su supervisor de conexión. El reinicio del servidor sigue terminando los procesos de tmux.

## 6. Tanda final

La tanda `final` agrega lo que falta para el informe. Cada corrida cambia una sola cosa respecto de una ya hecha. Se lanza igual que la anterior, con `--queue final`. Antes de lanzarla, bajá con `--attach` lo que haya quedado de la tanda anterior. El repositorio tiene que estar limpio, porque el coordinador transfiere el commit exacto.

```bash
python3 scripts/does_lab_queues.py --data "$DOES_ZIP" --until "2026-12-14 07:00" --weights .lab-assets/weights \
  --python '/ruta/remota/verificada/venv/bin/python' --queue final --detach
```

Usa los mismos pesos de la tanda anterior (ConvNeXt-Tiny y ResNet18). El preflight muestra el hostname de cada slot. Si un slot cae en una máquina que no tiene el ZIP en su scratch, copiarlo tarda unas tres horas. En ese caso, lanzá primero el slot que ya lo tiene, con `--slots`.

| Slot | ID y orden | Qué cambia | Tiempo estimado |
| --- | --- | --- | --- |
| 1 | `does-texture-cnn-s0` | CNN propia clásica, receta del experimento I | 1 h |
| 1 | `does-mini-convnext-s0` | CNN propia moderna (bloques de ConvNeXt), receta del experimento I | 1 h |
| 1 | `does-convnext-tiny-frozen-s0` | ConvNeXt-Tiny con la red base congelada las 50 épocas | 1,2 h |
| 1 | `does-resnet18-frozen-s0` | ResNet18 con la red base congelada las 50 épocas | 0,5 h |
| 1 | `does-resnet18-scratch-s0` | ResNet18 desde cero | 1 h |
| 1 | `does-aug-s0` | Experimento I con espejos y giros en todas las clases | 1 h |
| 1 | `does-sqrt-s0` | Experimento I con sobremuestreo raíz en lugar de pesos | 1 h |
| 1 | `does-i-augrare-s0`, `does-i-augrare-sqrt-s0` | Aumentación solo en E40 y E5H, como en `pedidos_profe.sh` | 2 h |
| 2 | `does-convnext-tiny-ft-noweights-s0` | ConvNeXt-Tiny ft sin pesos por clase (en PreActResNet18, sacarlos mejoró de 68 a 73 %) | 3,4 h |
| 2 | `does-convnext-tiny-ft-aug-s0` | ConvNeXt-Tiny ft con espejos y giros | 3,4 h |
| 2 | `does-convnext-tiny-ft-s1` | ConvNeXt-Tiny ft con semilla 1, para medir la variación entre semillas | 3,4 h |

Lanzando el sábado a la tarde, terminan el domingo de madrugada. Las que no entren antes de `--until` quedan pospuestas, sin cortarse a mitad.

## 7. Tanda de semillas

Con una sola semilla, diferencias de hasta unos 3 puntos no son concluyentes: el mismo ConvNeXt-Tiny con fine-tuning dio 88,43 % con semilla 0 y 85,82 % con semilla 1. Esta tanda repite con semillas 1 y 2 las configuraciones en las que se apoyan las conclusiones, con la receta exacta de la semilla 0. Se lanza con `--queue semillas`.

| Slot | ID y orden | Para qué | Tiempo estimado |
| --- | --- | --- | --- |
| 1 | `does-i-s1`, `does-iv-s1`, `does-texture-cnn-s1` | Experimento I contra IV (pesos por clase) y CNN propia contra I | 3,1 h |
| 1 | `does-i-s2`, `does-iv-s2`, `does-texture-cnn-s2` | Tercera semilla de las mismas | 3,1 h |
| 2 | `does-convnext-tiny-ft-s2` | Tercera semilla del mejor modelo, para el ensamble | 3,4 h |
| 2 | `does-convnext-tiny-frozen-s1`, `does-convnext-tiny-frozen-s2` | Congelada contra fine-tuning | 2,4 h |

Al terminar, cada comparación tiene tres semillas y se informa media ± desvío. El modelo final es el ensamble de las tres semillas de ConvNeXt-Tiny con fine-tuning (`python -m scrap_quality.ensemble`), una regla fijada antes de ver sus resultados.
