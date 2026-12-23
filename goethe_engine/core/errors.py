"""The engine's error taxonomy (core/schema/errors.json): every refusal a caller sees carries one code. Stdlib only."""


class EngineError(Exception):
    code = "error"

    def __init__(self, msg="", param=None):
        super().__init__(msg)
        self.param = param                 # the request parameter at fault (parameter errors)


class Refused(EngineError):
    """The pack, its weights or the device cannot serve the request; the message names the reason."""
    code = "refused"


class OutOfMemory(Refused):
    code = "oom"


class DeviceFault(EngineError, RuntimeError):
    """The device failed outside out-of-memory (a CUDA fault): the handle cannot be trusted, so the engine stops and serve reports 503."""
    code = "device_fault"


class RequestFault(EngineError):
    """A step failed for these sequences' own reason, before it ran anything (their input does not encode): they fail, the rest run again."""
    code = "request_fault"

    def __init__(self, msg, sids):
        super().__init__(msg)
        self.sids = frozenset(sids)


class UnsupportedParameter(EngineError, ValueError):
    code = "unsupported_parameter"


class InvalidParameter(EngineError, ValueError):
    code = "invalid_parameter"
