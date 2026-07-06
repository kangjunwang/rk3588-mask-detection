import argparse
import time

import serial
from serial.tools import list_ports


def list_serial_ports():
    ports = list(list_ports.comports())
    if not ports:
        print("No serial ports found.")
        return
    for port in ports:
        print(f"{port.device}\t{port.description}\t{port.hwid}")


def main():
    parser = argparse.ArgumentParser(description="Read LD3320A or other voice module serial output.")
    parser.add_argument("--list", action="store_true", help="List serial ports and exit.")
    parser.add_argument("--port", default="/dev/ttyUSB0", help="Serial device, e.g. /dev/ttyUSB0 or /dev/ttyS4.")
    parser.add_argument("--baud", type=int, default=9600, help="Baud rate. Common values: 9600, 115200.")
    parser.add_argument("--timeout", type=float, default=0.2)
    args = parser.parse_args()

    if args.list:
        list_serial_ports()
        return

    print(f"Opening {args.port} at {args.baud} baud. Press Ctrl+C to stop.")
    with serial.Serial(args.port, args.baud, timeout=args.timeout) as ser:
        while True:
            data = ser.read(128)
            if not data:
                continue
            hex_text = " ".join(f"{b:02X}" for b in data)
            try:
                ascii_text = data.decode("utf-8", errors="replace").strip()
            except UnicodeDecodeError:
                ascii_text = ""
            ts = time.strftime("%H:%M:%S")
            print(f"[{ts}] HEX: {hex_text}")
            if ascii_text:
                print(f"[{ts}] TXT: {ascii_text}")


if __name__ == "__main__":
    main()
