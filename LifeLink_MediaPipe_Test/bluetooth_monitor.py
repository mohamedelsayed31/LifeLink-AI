
import asyncio
import json
import time
import urllib.request
import urllib.error

from bleak import BleakScanner


# ==========================================
# LIFELINK - REAL BLUETOOTH INTEGRATION
# ==========================================

ROOM = "204"

TARGET_NAMES = {
    "Mohamed's S23 Ultra",
    "LifeLinkTest",
}

BRIDGE_URL = (
    "http://127.0.0.1:8000"
    "/api/bluetooth/context"
)

LOST_AFTER = 12.0
REPORT_EVERY = 5.0
CHECK_INTERVAL = 1.0


# ==========================================
# SEND CONTEXT TO FASTAPI BRIDGE
# ==========================================

def post_context(status, device_name, rssi):

    payload = {
        "room": ROOM,
        "status": status,
        "device_name": device_name,
        "rssi": rssi,
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        BRIDGE_URL,
        data=data,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=3
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

            if result.get("accepted") is True:

                print(
                    f"[BRIDGE ACCEPTED] "
                    f"ROOM {ROOM} | {status}",
                    flush=True
                )

                return True

            print(
                "[BRIDGE REJECTED]",
                result,
                flush=True
            )

    except Exception as error:

        print(
            "[BRIDGE ERROR]",
            error,
            flush=True
        )

    return False


# ==========================================
# CONTINUOUS BLE MONITOR
# ==========================================

async def main():

    last_seen = None
    last_name = None
    last_rssi = None

    current_status = None
    last_report = 0.0
    last_sent = 0.0

    print("=" * 50)
    print("LifeLink - Bluetooth Context Integration")
    print("=" * 50)

    print(f"ROOM: {ROOM}")
    print(f"TARGETS: {TARGET_NAMES}")
    print(f"BRIDGE: {BRIDGE_URL}")

    print("\nMonitoring real Bluetooth...")
    print("Press CTRL+C to stop.\n")

    # ======================================
    # BLE ADVERTISEMENT CALLBACK
    # ======================================

    def on_advertisement(device, advertisement):

        nonlocal last_seen
        nonlocal last_name
        nonlocal last_rssi

        name = (
            advertisement.local_name
            or device.name
            or ""
        ).strip()

        if name not in TARGET_NAMES:
            return

        last_seen = time.monotonic()
        last_name = name
        last_rssi = advertisement.rssi

    # ======================================
    # START REAL BLUETOOTH SCANNER
    # ======================================

    async with BleakScanner(
        detection_callback=on_advertisement
    ):

        print("[BLUETOOTH SCANNER STARTED]\n")

        while True:

            now = time.monotonic()

            # ==================================
            # CHECK DEVICE PRESENCE
            # ==================================

            if (
                last_seen is not None
                and now - last_seen < LOST_AFTER
            ):

                new_status = "NEARBY"

                device_name = last_name
                rssi = last_rssi

            else:

                new_status = "NOT_DETECTED"

                device_name = None
                rssi = None

            # ==================================
            # DETECT CONTEXT CHANGES
            # ==================================

            changed = (
                new_status != current_status
            )

            if changed:

                current_status = new_status

                print("\n" + "=" * 45)

                print(
                    "[CONTEXT CHANGE]",
                    current_status
                )

                print(f"ROOM: {ROOM}")

                if current_status == "NEARBY":

                    print(
                        f"DEVICE: {device_name}"
                    )

                    print(
                        f"RSSI: {rssi} dBm"
                    )

                else:

                    print(
                        "Registered device not detected"
                    )

                print("=" * 45 + "\n")

            # ==================================
            # SEND TO BACKEND
            # ==================================

            if (
                changed
                or now - last_sent >= REPORT_EVERY
            ):

                await asyncio.to_thread(
                    post_context,
                    current_status,
                    device_name,
                    rssi
                )

                last_sent = time.monotonic()

            # ==================================
            # CONSOLE STATUS
            # ==================================

            if (
                changed
                or now - last_report >= REPORT_EVERY
            ):

                if current_status == "NEARBY":

                    print(
                        f"[MONITOR] ROOM {ROOM}"
                        f" | NEARBY"
                        f" | RSSI {rssi} dBm",
                        flush=True
                    )

                else:

                    print(
                        f"[MONITOR] ROOM {ROOM}"
                        f" | NOT DETECTED",
                        flush=True
                    )

                last_report = time.monotonic()

            await asyncio.sleep(
                CHECK_INTERVAL
            )


# ==========================================
# START APPLICATION
# ==========================================

if __name__ == "__main__":

    try:

        asyncio.run(main())

    except KeyboardInterrupt:

        print(
            "\n[BLUETOOTH MONITOR STOPPED]"
        )

    except Exception as error:

        print(
            "\n[BLUETOOTH ERROR]",
            error
        )
