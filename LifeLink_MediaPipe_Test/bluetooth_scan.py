
import asyncio
from bleak import BleakScanner


# ==========================================
# LIFELINK - REAL BLUETOOTH LE SCANNER
# ==========================================

SCAN_SECONDS = 10.0


async def main():

    print("=" * 45)
    print("LifeLink - Real Bluetooth LE Scanner")
    print("=" * 45)

    print("\nScanning for nearby BLE devices...")
    print("Make sure Bluetooth is enabled.\n")

    try:
        devices = await BleakScanner.discover(
            timeout=SCAN_SECONDS,
            return_adv=True
        )

    except Exception as error:
        print("[SCAN ERROR]", error)
        return

    print("\n========== SCAN RESULTS ==========\n")

    if not devices:
        print("No BLE devices discovered.")
        print("Check Bluetooth and nearby devices.")
        return

    for index, (address, result) in enumerate(
        devices.items(),
        start=1
    ):

        device, advertisement = result

        name = (
            advertisement.local_name
            or device.name
            or "Unknown Device"
        )

        rssi = advertisement.rssi

        print(f"Device #{index}")
        print(f"Name: {name}")
        print(f"Signal (RSSI): {rssi} dBm")
        print(f"BLE Identifier: detected")

        print("-" * 35)

    print(f"\nTotal BLE devices: {len(devices)}")
    print("\nSCAN COMPLETED")


if __name__ == "__main__":
    asyncio.run(main())
