"""Prepare both S004 slots, supervise the tmux queues, and fetch each completed run."""

import argparse
import fcntl
import hashlib
import shlex
import subprocess
import tarfile
import tempfile
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
DATA_MD5 = "6dcaf015ec78b47e58d382bbd57a49e6"


def ssh_args(slot):
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
            "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
            "-o", f"SetEnv=LAB_SLOT={slot}", "labo"]


def remote(slot, command, **kwargs):
    lock = ROOT / "experiments" / "does-lab-control" / "ssh.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        return subprocess.run([*ssh_args(slot), command], check=True, timeout=kwargs.pop("timeout", 45), **kwargs)


def hash_file(path, algorithm):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


# pesos de ImageNet que necesita cada slot en cada tanda
WEIGHTS = {"noche-1112": {1: ["resnet50-11ad3fa6.pth"], 2: ["convnext_tiny-983f1562.pth", "resnet18-f37072fd.pth"]},
           "final": {1: ["convnext_tiny-983f1562.pth", "resnet18-f37072fd.pth"], 2: ["convnext_tiny-983f1562.pth"]},
           # el slot 1 entrena desde cero; se copia un archivo igual para no dejar la transferencia vacía
           "semillas": {1: ["resnet18-f37072fd.pth"], 2: ["convnext_tiny-983f1562.pth"]}}


def prepare(slot, scratch, bundle, campaign, weights, queue="noche-1112"):
    root = Path(scratch) / "work" / "scrap-quality-queues" / campaign
    dataset = Path(scratch) / "downloads" / "does-v1" / "DOES.zip"
    python = Path(scratch) / "work" / "scrap-quality-does-i" / "venv" / "bin" / "python"
    q = shlex.quote
    print(f"Slot {slot}: transfiriendo el código de la campaña.", flush=True)
    with bundle.open("rb") as handle:
        remote(slot, f"mkdir -p -- {q(str(root.parent))} && mkdir -- {q(str(root))} && "
                     f"cat > {q(str(root / 'code.bundle'))} && "
                     f"git -c advice.detachedHead=false clone -q {q(str(root / 'code.bundle'))} "
                     f"{q(str(root / 'repo'))}", stdin=handle, timeout=150)
    if weights is not None:
        cache = Path(scratch) / "work" / "cache" / "torch" / "hub" / "checkpoints"
        filenames = WEIGHTS[queue][slot]
        print(f"Slot {slot}: validando y copiando pesos de ImageNet.", flush=True)
        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary) / "weights.tar"
            with tarfile.open(package, "w") as tar:
                for name in filenames:
                    file = weights / name
                    if not hash_file(file, "sha256").startswith(name.split("-")[-1].removesuffix(".pth")):
                        raise ValueError(f"Checksum incorrecto en {file}")
                    tar.add(file, arcname=name)
            staging = root / "weights"
            moves = " && ".join(f"mv -- {q(str(staging / name))} {q(str(cache / name))}" for name in filenames)
            with package.open("rb") as handle:
                remote(slot, f"mkdir -p {q(str(cache))} {q(str(staging))} && "
                             f"tar -xf - -C {q(str(staging))} && {moves}", stdin=handle, timeout=600)
    return root, dataset, python


def fetch(slot, out, archive, destination):
    run_id = archive.removesuffix(".tar.gz")
    with tempfile.TemporaryDirectory(dir=destination) as work:
        work = Path(work)
        package = work / archive
        with package.open("wb") as handle:
            remote(slot, "cat -- " + shlex.quote(str(out / archive)), stdout=handle, timeout=120)
        with tarfile.open(package, "r:gz") as tar:
            tar.extractall(work, filter="data")
        run = work / run_id
        for line in (run / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            if Path(name).name != name or hash_file(run / name, "sha256") != digest:
                raise ValueError(f"Checksum incorrecto en {run_id}/{name}")
        run.rename(destination / run_id)
    print(f"Slot {slot}: {run_id} recibido y verificado.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="DOES.zip en el Mac")
    parser.add_argument("--until", required=True, help="Fin de la sesión supervisada, YYYY-MM-DD HH:MM (Argentina)")
    parser.add_argument("--preflight", action="store_true", help="solo consultar los dos slots")
    parser.add_argument("--slots", nargs="+", type=int, choices=[1, 2], default=[1, 2])
    parser.add_argument("--weights", type=Path, help="caché local con los pesos de ImageNet")
    parser.add_argument("--attach", type=Path, help="retomar la supervisión de una campaña ya iniciada")
    parser.add_argument("--python", help="intérprete CUDA preparado en el slot indicado")
    parser.add_argument("--detach", action="store_true", help="dejar la cola en tmux sin conexión local")
    parser.add_argument("--queue", choices=sorted(WEIGHTS), default="noche-1112",
                        help="tanda de corridas: noche-1112 (la del 11/12), final (CNN propias, modos y desbalance) "
                             "o semillas (semillas 1 y 2 de las comparaciones centrales)")
    args = parser.parse_args()
    deadline = int(datetime.strptime(args.until, "%Y-%m-%d %H:%M")
                   .replace(tzinfo=ZoneInfo("America/Argentina/Buenos_Aires")).timestamp()) - 900
    if args.attach:
        destination = args.attach.resolve()
        active = {}
        for slot in dict.fromkeys(args.slots):
            _, path = (destination / f"slot-{slot}.txt").read_text().splitlines()
            active[slot] = Path(path)
        return monitor(active, {}, destination, destination.name, max(deadline, int(time.time()) + 600))
    if not args.preflight and deadline - time.time() < 3600:
        parser.error("Se requiere al menos una hora de GPU antes del margen final de 15 minutos.")
    if not args.preflight and subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True
    ).strip():
        parser.error("El repositorio debe estar limpio para transferir el commit exacto.")
    campaign = datetime.now().strftime("does-lab-%Y%m%d-%H%M%S")
    hosts = {}
    for slot in dict.fromkeys(args.slots):
        result = remote(slot, 'hostname; realpath "$HOME/scratch"; '
                        'nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv,noheader; '
                        'nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader; '
                        'nproc; uptime; free -h; df -h "$HOME/scratch"; quota -s || true',
                        capture_output=True, text=True)
        print(f"Slot {slot}\n{result.stdout}", flush=True)
        host, scratch, *_ = result.stdout.splitlines()
        if host in (h for h, _ in hosts.values()):
            parser.error("Los dos slots devolvieron el mismo hostname.")
        hosts[slot] = host, scratch
    if args.preflight:
        return 0
    if hash_file(args.data, "md5") != DATA_MD5:
        parser.error("La copia local de DOES no coincide con la oficial.")
    destination = ROOT / "experiments" / campaign
    destination.mkdir()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    (destination / "source-commit.txt").write_text(revision)
    with tempfile.TemporaryDirectory() as work:
        bundle = Path(work) / "code.bundle"
        subprocess.run(["git", "bundle", "create", str(bundle), "HEAD"], cwd=ROOT, check=True)
        slots = {slot: prepare(slot, scratch, bundle, campaign, args.weights, args.queue)
                 for slot, (_, scratch) in hosts.items()}
    active = {}
    completed = {}
    for slot in (2, 1):
        if slot not in slots:
            continue
        root, dataset, python = slots[slot]
        if args.python:
            python = Path(args.python)
        out = root / "runs"
        q = shlex.quote
        worker = shlex.join(["bash", "scripts/does_slot_queue.sh", str(slot), str(out), str(dataset),
                             str(python), str(deadline), "detached" if args.detach else "supervised",
                             args.queue])
        (destination / f"slot-{slot}.txt").write_text(f"{hosts[slot][0]}\n{out}\n")
        try:
            remote(slot, f"mkdir -p {q(str(out))} && date +%s > {q(str(out / 'heartbeat'))} && "
                         + shlex.join(["tmux", "new-session", "-d", "-s", campaign,
                                       "-c", str(root / "repo"), worker]))
            active[slot] = out
        except subprocess.SubprocessError as error:
            completed[slot] = "falló el arranque"
            print(f"Slot {slot}: {error}", flush=True)
    if args.detach:
        print(f"Campaña {destination}. Slots iniciados: {sorted(active)}. Errores: {completed}.", flush=True)
        return int(bool(completed))
    return monitor(active, completed, destination, campaign, deadline)


def monitor(active, completed, destination, campaign, deadline):
    errors = {}
    last_progress = {}
    while active and time.time() < deadline + 600:
        transferred = False
        for slot, out in list(active.items()):
            path = shlex.quote(str(out))
            try:
                status = remote(slot, f"cd {path} && date +%s > heartbeat.tmp && mv heartbeat.tmp heartbeat && "
                                "if test -f queue.exit; then echo EXIT:$(cat queue.exit); "
                                f"elif ! tmux has-session -t {shlex.quote(campaign)} 2>/dev/null && "
                                "! test -f queue.exit; then echo EXIT:tmux-ausente; fi; "
                                "find . -maxdepth 1 -name '*.tar.gz' -printf 'ARCHIVE:%f\\n'; "
                                "tail -n 1 queue.log | sed 's/^/LOG:/'; "
                                "for log in */train.log; do "
                                "if test -s \"$log\"; then tail -n 1 \"$log\" | sed \"s|^|LOG:${log%/*}: |\"; fi; done",
                                capture_output=True, text=True, timeout=55).stdout.splitlines()
                progress = [entry.removeprefix("LOG:") for entry in status if entry.startswith("LOG:")]
                if progress != last_progress.get(slot):
                    print(f"Slot {slot}: " + " | ".join(progress), flush=True)
                    last_progress[slot] = progress
                archives = [entry.removeprefix("ARCHIVE:") for entry in status if entry.startswith("ARCHIVE:")]
                pending = [archive for archive in archives
                           if not (destination / archive.removesuffix(".tar.gz")).exists()]
                if pending and not transferred:
                    transferred = True
                    fetch(slot, out, pending.pop(0), destination)
                if not pending and any(entry.startswith("EXIT:") for entry in status):
                    with (destination / f"slot-{slot}.log").open("wb") as handle:
                        remote(slot, f"cat -- {path}/queue.log", stdout=handle, timeout=55)
                    completed[slot] = next(entry.split(":", 1)[1] for entry in status if entry.startswith("EXIT:"))
                    del active[slot]
                errors.pop(slot, None)
            except (subprocess.SubprocessError, OSError, ValueError, tarfile.TarError) as error:
                errors.setdefault(slot, time.monotonic())
                print(f"Slot {slot}: {error}", flush=True)
                if time.monotonic() - errors[slot] >= 180:
                    completed[slot] = "conexión perdida"
                    del active[slot]
        if active:
            time.sleep(15)
    for slot in active:
        completed[slot] = "plazo de transferencia vencido"
    print(f"Resultados en {destination}. Estados: {completed}.", flush=True)
    return int(any(status != "0" for status in completed.values()))


if __name__ == "__main__":
    raise SystemExit(main())
