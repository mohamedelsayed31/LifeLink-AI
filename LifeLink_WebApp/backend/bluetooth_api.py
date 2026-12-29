"""Find a registered phone nearby by its Bluetooth MAC address (Lab 3).

No app and no pairing: the phone only needs Bluetooth turned on.
  discover_phones()  scan, returns name + MAC      (PyBluez: discover_devices)
  is_nearby(mac)     ask one MAC "are you there?"  (PyBluez: find_service)
PyBluez2 has no build for Python 3.12, so both steps call Windows' own
Bluetooth functions directly.
"""
import ctypes as C
import json
import re
import threading
from ctypes import wintypes as W
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from patient_controls import guard

PHONES_FILE = Path(__file__).resolve().parent / 'registered_phones.json'
PHONE_CLASS = 2                 # Bluetooth "major device class" of phones
radio_lock = threading.Lock()   # one Bluetooth radio: one question at a time
last_found = None


class Radio(C.Structure):
    _fields_ = [('size', W.DWORD)]


class Search(C.Structure):
    _fields_ = [('size', W.DWORD), ('paired', W.BOOL), ('remembered', W.BOOL), ('unknown', W.BOOL),
                ('connected', W.BOOL), ('new_scan', W.BOOL), ('time', C.c_ubyte), ('radio', W.HANDLE)]


class Device(C.Structure):
    _fields_ = [('size', W.DWORD), ('address', C.c_ulonglong), ('kind', W.ULONG), ('connected', W.BOOL),
                ('remembered', W.BOOL), ('paired', W.BOOL), ('seen', W.WORD * 8), ('used', W.WORD * 8),
                ('name', W.WCHAR * 248)]


class Guid(C.Structure):
    _fields_ = [('a', W.DWORD), ('b', W.WORD), ('c', W.WORD), ('d', C.c_ubyte * 8)]


class Query(C.Structure):
    _fields_ = [('size', W.DWORD), ('name', W.LPWSTR), ('service', C.POINTER(Guid)), ('version', C.c_void_p),
                ('comment', W.LPWSTR), ('namespace', W.DWORD), ('provider', C.c_void_p), ('context', W.LPWSTR),
                ('protocols', W.DWORD), ('protocol_list', C.c_void_p), ('query', W.LPWSTR), ('addresses', W.DWORD),
                ('address_list', C.c_void_p), ('flags', W.DWORD), ('blob', C.c_void_p)]


bluetooth = C.WinDLL('bthprops.cpl', use_last_error=True)
bluetooth.BluetoothFindFirstRadio.argtypes = [C.POINTER(Radio), C.POINTER(W.HANDLE)]
bluetooth.BluetoothFindFirstRadio.restype = C.c_void_p
bluetooth.BluetoothFindRadioClose.argtypes = [C.c_void_p]
bluetooth.BluetoothFindFirstDevice.argtypes = [C.POINTER(Search), C.POINTER(Device)]
bluetooth.BluetoothFindFirstDevice.restype = C.c_void_p
bluetooth.BluetoothFindNextDevice.argtypes = [C.c_void_p, C.POINTER(Device)]
bluetooth.BluetoothFindDeviceClose.argtypes = [C.c_void_p]
winsock = C.WinDLL('ws2_32')
winsock.WSALookupServiceBeginW.argtypes = [C.POINTER(Query), W.DWORD, C.POINTER(W.HANDLE)]
winsock.WSALookupServiceEnd.argtypes = [W.HANDLE]
winsock.WSAStartup(0x202, C.create_string_buffer(512))


def bluetooth_on():
    radio = W.HANDLE()
    found = bluetooth.BluetoothFindFirstRadio(C.byref(Radio(C.sizeof(Radio))), C.byref(radio))
    if not found:
        return False
    C.windll.kernel32.CloseHandle(radio)
    bluetooth.BluetoothFindRadioClose(found)
    return True


def discover_phones(seconds=5):
    """Phones already paired with this laptop, and visible phones nearby."""
    search = Search(C.sizeof(Search), 1, 1, 1, 1, 1, round(seconds / 1.28), None)
    device = Device()
    device.size = C.sizeof(Device)
    phones = []
    with radio_lock:
        handle = bluetooth.BluetoothFindFirstDevice(C.byref(search), C.byref(device))
        more = bool(handle)
        while more:
            if (device.kind >> 8) & 31 == PHONE_CLASS:
                mac = f'{device.address:012X}'
                phones.append({'name': device.name or 'Unknown phone',
                               'mac': ':'.join(mac[i:i + 2] for i in range(0, 12, 2)),
                               'paired': bool(device.paired)})
            more = bluetooth.BluetoothFindNextDevice(handle, C.byref(device))
        if handle:
            bluetooth.BluetoothFindDeviceClose(handle)
    return phones


def is_nearby(mac):
    """True when the phone with this MAC answers. A missing phone takes about 13 s."""
    public_services = Guid(0x1002, 0, 0x1000, (C.c_ubyte * 8)(0x80, 0, 0, 0x80, 0x5F, 0x9B, 0x34, 0xFB))
    query = Query()
    query.size = C.sizeof(Query)
    query.service = C.pointer(public_services)
    query.namespace = 16                # Bluetooth
    query.context = f'({mac})'
    handle = W.HANDLE()
    with radio_lock:
        # 0x1000 = ask the phone itself, never an old saved answer.
        if winsock.WSALookupServiceBeginW(C.byref(query), 0x1000 | 0x10, C.byref(handle)):
            return False
        winsock.WSALookupServiceEnd(handle)
    return True


def registered():
    try:
        return json.loads(PHONES_FILE.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []


def save(phones):
    PHONES_FILE.write_text(json.dumps(phones, ensure_ascii=False, indent=2), encoding='utf-8')


class Phone(BaseModel):
    mac: str
    name: str = Field(default='Phone', min_length=1, max_length=248)


router = APIRouter(prefix='/api/bluetooth')


@router.get('/phones')
def phones(request: Request):
    guard(request)
    return registered()


@router.get('/scan')
def scan(request: Request):
    guard(request)
    if not bluetooth_on():
        raise HTTPException(409, 'Turn on Bluetooth on this laptop first.')
    return [p for p in discover_phones() if not p['paired']]


@router.get('/paired')
def paired(request: Request):
    """Phones paired with this laptop before, only if they are really here."""
    guard(request)
    return [p for p in discover_phones(1) if p['paired'] and is_nearby(p['mac'])]


@router.post('/register')
def register(phone: Phone, request: Request):
    guard(request)
    mac = phone.mac.upper()
    if not re.fullmatch(r'([0-9A-F]{2}:){5}[0-9A-F]{2}', mac):
        raise HTTPException(400, 'Invalid MAC address')
    save([p for p in registered() if p['mac'] != mac] + [{'mac': mac, 'name': phone.name}])
    return registered()


@router.post('/remove')
def remove(phone: Phone, request: Request):
    guard(request)
    save([p for p in registered() if p['mac'] != phone.mac.upper()])
    return registered()


@router.get('/context/{room}')
def context(room: str, request: Request):
    """Asked by the "Connect your device" page: is a registered phone here now?"""
    guard(request)
    if not bluetooth_on():
        return {'room': room, 'status': 'BLUETOOTH_OFF'}
    global last_found
    # The phone found last time is asked first, because a missing phone is slow.
    for phone in sorted(registered(), key=lambda p: p['mac'] != last_found):
        if is_nearby(phone['mac']):
            last_found = phone['mac']
            return {'room': room, 'status': 'NEARBY', 'device_name': phone['name'], 'mac': phone['mac']}
    return {'room': room, 'status': 'NOT_DETECTED'}
