"""Copy the verified local archive without blocking the other slot's monitor."""

import argparse
import shlex
import subprocess
import time
from pathlib import Path

from does_lab_queues import DATA_MD5, hash_file, remote


CHUNK_SIZE = 64 * 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot", type=int, choices=[1, 2], required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    if hash_file(args.data, "md5") != DATA_MD5:
        parser.error("El ZIP local no coincide con DOES v1.0.")
    total = args.data.stat().st_size
    host, scratch = remote(args.slot, 'hostname; realpath "$HOME/scratch"',
                           capture_output=True, text=True, timeout=60).stdout.splitlines()
    data = Path(scratch) / "downloads" / "does-v1" / "DOES.zip"
    partial = str(data) + ".incoming"
    q = shlex.quote
    prefix = f'test "$(hostname)" = {q(host)} && '
    remote(args.slot, prefix + f"mkdir -p -- {q(str(data.parent))}", timeout=60)

    ready = remote(args.slot, prefix + f"if [ -f {q(str(data))} ]; then echo ready; fi",
                   capture_output=True, text=True, timeout=60).stdout.strip() == "ready"
    if not ready:
        with args.data.open("rb") as file:
            offset = 0
            consecutive_errors = 0
            while offset < total:
                try:
                    response = remote(args.slot, prefix + f"if [ -e {q(partial)} ]; then "
                                      f"stat -c %s {q(partial)}; else echo 0; fi",
                                      capture_output=True, text=True, timeout=60)
                    offset = int(response.stdout.strip())
                    if not 0 <= offset <= total:
                        raise ValueError(f"Tamaño inesperado del parcial: {offset}")
                    if offset == total:
                        break
                    file.seek(offset)
                    chunk = file.read(CHUNK_SIZE)
                    remote(args.slot, prefix + f"touch {q(partial)} && "
                           f'test "$(stat -c %s {q(partial)})" = {offset} && '
                           f"cat >> {q(partial)}", input=chunk, timeout=115)
                    offset += len(chunk)
                    consecutive_errors = 0
                    print(f"Slot {args.slot}: {offset}/{total} bytes ({offset/total:.1%})", flush=True)
                except subprocess.SubprocessError as error:
                    consecutive_errors += 1
                    if consecutive_errors >= 4:
                        raise
                    print(f"Transferencia interrumpida: {error}. Retomo desde el parcial.", flush=True)
                time.sleep(3)
        remote(args.slot, prefix + f'test "$(md5sum {q(partial)} | cut -d " " -f 1)" = {DATA_MD5} && '
               f"mv -n -- {q(partial)} {q(str(data))}", timeout=180)
    remote(args.slot, prefix + f'test "$(md5sum {q(str(data))} | cut -d " " -f 1)" = {DATA_MD5}', timeout=180)
    print(f"Slot {args.slot}: ZIP completo y verificado en {data}.", flush=True)


if __name__ == "__main__":
    main()
