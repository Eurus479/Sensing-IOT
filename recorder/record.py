"""Save a labelled, four-finger XIAO USB stream. Requires pyserial."""
import argparse
import csv
import math
import time
from pathlib import Path

HEADER = "label,t_us,thumb_adc,index_adc,middle_adc,ring_adc,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps".split(",")


def parse_row(raw):
    fields = raw.decode("ascii").strip().split(",")
    if len(fields) != 11:
        raise ValueError("incomplete row")
    stamp, *adc = map(int, fields[:5])
    if not (0 <= stamp < 2**32 and all(0 <= v <= 4095 for v in adc)):
        raise ValueError("out of range")
    if not all(math.isfinite(float(v)) for v in fields[5:]):
        raise ValueError("invalid IMU value")
    return fields


def main():
    import serial
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("port")
    p.add_argument("label")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    count = rejected = gaps = 0
    previous = None
    try:
        with serial.Serial(args.port, 115200, timeout=1) as device:
            device.reset_input_buffer()
            with args.output.open("x", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(HEADER)
                last = time.monotonic()
                while True:
                    raw = device.readline()
                    if raw.startswith(b"#"):
                        raise RuntimeError(raw.decode(errors="replace").strip())
                    if time.monotonic() - last > 10:
                        raise RuntimeError("No valid samples for 10 seconds.")
                    try:
                        row = parse_row(raw)
                    except ValueError:
                        rejected += 1
                        continue
                    stamp = int(row[0])
                    if previous is not None and (stamp - previous) % 2**32 > 15000:
                        gaps += 1
                    previous = stamp
                    writer.writerow([args.label, *row])
                    count += 1
                    last = time.monotonic()
                    if count == 1 or count % 100 == 0:
                        file.flush()
                        print(f"{count} samples | ADC {row[1:5]} | gaps >15 ms: {gaps}", flush=True)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError) as error:
        raise SystemExit(str(error))
    finally:
        print(f"{count} samples saved, {rejected} incomplete/invalid reads, {gaps} long intervals")


if __name__ == "__main__":
    main()
