"""Windows WASAPI capture for the target process and its child processes."""
import ctypes as c
from ctypes import wintypes as win
import time

from comtypes import COMObject, GUID, HRESULT, IUnknown, STDMETHOD, CoInitialize, CoUninitialize

_PTR = c.c_void_p
_DWORD = win.DWORD
_IAUDIO_CLIENT = GUID('{1CB9AD4C-DBFA-4c32-B178-C2F568A703B2}')
_IAUDIO_CAPTURE_CLIENT = GUID('{C8ADBD64-E71E-48a0-A4DE-185C395CD317}')


class IAgileObject(IUnknown):
    _iid_ = GUID('{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}')
    _methods_ = []


class IActivateAudioInterfaceCompletionHandler(IUnknown):
    _iid_ = GUID('{41D949AB-9862-444A-80F6-C261334DA5EB}')
    _methods_ = [STDMETHOD(HRESULT, 'ActivateCompleted', [_PTR])]


class CompletionHandler(COMObject):
    _com_interfaces_ = [IActivateAudioInterfaceCompletionHandler, IAgileObject]

    def __init__(self):
        import threading
        super().__init__()
        self.event = threading.Event()
        self.client = _PTR()
        self.result = HRESULT(-1)

    def ActivateCompleted(self, this, operation):
        try:
            _call(operation, 3, [c.POINTER(HRESULT), c.POINTER(_PTR)],
                  c.byref(self.result), c.byref(self.client))
        except OSError as error:
            self.result.value = error.winerror
        finally:
            self.event.set()
        return 0


class WaveFormat(c.Structure):
    _pack_ = 1
    _fields_ = [('tag', c.c_ushort), ('channels', c.c_ushort), ('rate', _DWORD), ('bytes_per_second', _DWORD),
                ('block_align', c.c_ushort), ('bits', c.c_ushort), ('extension_size', c.c_ushort)]


class Activation(c.Structure):
    _fields_ = [('type', _DWORD), ('pid', _DWORD), ('mode', _DWORD)]


class Blob(c.Structure):
    _fields_ = [('size', _DWORD), ('data', _PTR)]


class PropertyVariant(c.Structure):
    _fields_ = [('type', c.c_ushort), ('reserved', c.c_ushort * 3), ('blob', Blob)]


def _check(result):
    if result < 0:
        raise c.WinError(result)


def _method(pointer, index, result, args):
    vtable = c.cast(pointer, c.POINTER(c.POINTER(_PTR))).contents
    return c.WINFUNCTYPE(result, _PTR, *args)(vtable[index])


def _call(pointer, index, types, *args):
    _check(_method(pointer, index, HRESULT, types)(pointer, *args))


def _release(pointer):
    if pointer:
        _method(pointer, 2, win.ULONG, ())(pointer)


class ProcessLoopback:
    sample_rate = 44100
    channels = 2

    def __init__(self, pid):
        self.pid = pid
        self.client = _PTR()
        self.capture = _PTR()
        self.active = False
        self.callback = None
        self.initialized = False

    def __enter__(self):
        CoInitialize()
        self.initialized = True
        try:
            self._activate()
        except Exception:
            self.close()
            raise
        return self

    def __exit__(self, *_):
        self.close()

    def _activate(self):
        activation = Activation(1, self.pid, 0)
        variant = PropertyVariant(65, (c.c_ushort * 3)(), Blob(c.sizeof(activation), c.addressof(activation)))
        handler = CompletionHandler()
        complete = handler.QueryInterface(IActivateAudioInterfaceCompletionHandler)
        operation = _PTR()
        activate = c.WinDLL('Mmdevapi').ActivateAudioInterfaceAsync
        activate.argtypes = [win.LPCWSTR, c.POINTER(GUID), c.POINTER(PropertyVariant), _PTR, c.POINTER(_PTR)]
        activate.restype = HRESULT
        try:
            _check(activate(r'VAD\Process_Loopback', c.byref(_IAUDIO_CLIENT), c.byref(variant),
                            c.cast(complete, _PTR), c.byref(operation)))
            if not handler.event.wait(8):
                raise TimeoutError('선택 앱의 오디오 장치를 여는 데 시간이 초과되었습니다.')
            _check(handler.result.value)
            self.client = handler.client
        finally:
            _release(operation)
        pcm = WaveFormat(1, self.channels, self.sample_rate, self.sample_rate * self.channels * 2,
                         self.channels * 2, 16, 0)
        flags = 0x00020000 | 0x80000000  # LOOPBACK | AUTOCONVERTPCM
        _call(self.client, 3, [_DWORD, _DWORD, c.c_int64, c.c_int64, c.POINTER(WaveFormat), _PTR],
              0, flags, 2_000_000, 0, c.byref(pcm), None)
        _call(self.client, 14, [c.POINTER(GUID), c.POINTER(_PTR)],
              c.byref(_IAUDIO_CAPTURE_CLIENT), c.byref(self.capture))

    def open(self, *, stream_callback, **_):
        self.callback = stream_callback
        return self

    def start_stream(self):
        _call(self.client, 10, [])
        self.active = True

    def is_active(self):
        return self.active

    def stop_stream(self):
        if self.active:
            self.active = False
            _call(self.client, 11, [])

    def close(self):
        try:
            self.stop_stream()
        finally:
            _release(self.capture)
            _release(self.client)
            self.capture = self.client = _PTR()
            if self.initialized:
                self.initialized = False
                CoUninitialize()

    def poll(self):
        frames = _DWORD()
        data = _PTR()
        flags = _DWORD()
        qpc = c.c_uint64()
        callback_now = time.perf_counter()
        while True:
            _call(self.capture, 5, [c.POINTER(_DWORD)], c.byref(frames))
            if not frames.value:
                break
            _call(self.capture, 3, [c.POINTER(_PTR), c.POINTER(_DWORD), c.POINTER(_DWORD), _PTR, c.POINTER(c.c_uint64)],
                  c.byref(data), c.byref(frames), c.byref(flags), None, c.byref(qpc))
            try:
                size = frames.value * self.channels * 2
                pcm = bytes(size) if flags.value & 2 else c.string_at(data, size)
                timestamp = qpc.value / 10_000_000 if not flags.value & 4 else 0.
                self.callback(pcm, frames.value, {'input_buffer_adc_time': timestamp, 'current_time': callback_now},
                              2 if flags.value & 1 else 0)
            finally:
                _call(self.capture, 4, [_DWORD], frames.value)
