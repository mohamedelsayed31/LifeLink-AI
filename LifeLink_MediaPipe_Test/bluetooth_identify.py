
import asyncio
from bleak import BleakScanner

SCAN_SECONDS = 12


async def scan(label):
    print(f"\nScanning: {label} ...")

    results = await BleakScanner.discover(
        timeout=SCAN_SECONDS,
        return_adv=True
    )

    print(f"Detected {len(results)} BLE devices")
    return results


def show_device(identifier, result):
    device, advertisement = result

    name = (
        advertisement.local_name
        or device.name
        or "Unknown Device"
    )

    print(f"Name: {name}")
    print(f"Identifier suffix: ...{identifier[-6:]}")
    print(f"RSSI: {advertisement.rssi} dBm")
    print(
        "Services:",
        advertisement.service_uuids or "Not advertised"
    )
    print("-" * 35)


async def main():
    print("=" * 45)
    print("LifeLink - Identify BLE Device")
    print("=" * 45)

    print("\nSTEP 1")
    input(
        "Turn OFF your test BLE device, "
        "then press ENTER..."
    )

    before = await scan("DEVICE OFF")

    print("\nSTEP 2")
    input(
        "Turn ON your test BLE device "
        "and press ENTER..."
    )

    after = await scan("DEVICE ON")

    new_ids = set(after) - set(before)

    print("\n========== RESULTS ==========")

    print(f"Before: {len(before)} devices")
    print(f"After: {len(after)} devices")
    print(f"New identifiers: {len(new_ids)}")

    if new_ids:
        print("\nNewly detected devices:\n")

        for identifier in sorted(new_ids):
            show_device(
                identifier,
                after[identifier]
            )
    else:
        print("\nNo new BLE identifiers detected.")
        print("The device may not advertise BLE.")
        print("Try a BLE-enabled test device.")

    print("\nTEST COMPLETED")


if __name__ == "__main__":
    asyncio.run(main())
