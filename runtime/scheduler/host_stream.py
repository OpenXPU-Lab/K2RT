"""Host FIFO for synchronous owner operations, including bounded, non-cancelling waits."""
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from threading import Condition, Thread, get_ident
from time import monotonic_ns


class HeldOwner(RuntimeError):
    """Closing the stream found isolated domains. Keep the recovery handle until resolved."""
    def __init__(self,owner):
        super().__init__(f"stream closed with isolated domains {owner.quarantined_domains}")
        self.owner = owner


@dataclass(frozen=True)
class Ticket:
    sequence: int
    _result: Future
    def wait(self,timeout=None):
        """A timeout changes no command or storage ownership."""
        return self._result.result(timeout=timeout)


class HostStream:
    """Construct, run and close an injected owner on one dedicated thread.

    Inputs are immutable commands held by the FIFO until its owner consumes them.
    The owner is responsible for its provider's completion proof and safe close.
    """
    def __init__(self,create,execute,capacity=32):
        if type(capacity) is not int or capacity<1:raise ValueError("invalid FIFO capacity")
        self._execute=execute
        self._capacity=capacity
        self._cv=Condition()
        self._pending=deque()
        self._ready=Future()
        self._finished=Future()
        self._closing=False
        self._in_flight=0
        self._accepted=self._completed=self._failed=self._skipped=0
        self._wait_ns=self._service_ns=0
        self._worker=Thread(target=self._serve,args=(create,),name="k2rt-host-fifo")
        self._worker.start()
        try:
            self._ready.result()
        except (KeyboardInterrupt, SystemExit):
            with self._cv:
                self._closing = True
                self._cv.notify()
            self._worker.join()
            raise

    def submit_batch(self,commands):
        items=tuple(commands)
        if not items:raise ValueError("empty command batch")
        with self._cv:
            if self._closing:raise RuntimeError("stream closed or faulted")
            if len(items)+len(self._pending)+self._in_flight>self._capacity:
                raise BufferError("host command capacity exceeded")
            first=self._accepted+1
            now=monotonic_ns()
            entries=[(now,value,Ticket(first+i,Future())) for i,value in enumerate(items)]
            self._pending.extend(entries)
            self._accepted+=len(entries)
            self._cv.notify()
            return tuple(t for _,_,t in entries)

    def _serve(self,create):
        try:owner=create()
        except BaseException as error:
            self._ready.set_exception(error);self._finished.set_exception(error)
            return
        self._ready.set_result(None)
        try:
            while True:
                with self._cv:
                    self._cv.wait_for(lambda:self._pending or self._closing)
                    if not self._pending:break
                    enqueued,value,ticket=self._pending.popleft()
                    self._in_flight=1
                start=monotonic_ns()
                try:
                    result=self._execute(owner,value)
                except BaseException as cause:
                    elapsed=monotonic_ns()-start
                    with self._cv:
                        self._closing=True;self._in_flight=0;self._failed+=1
                        self._wait_ns+=start-enqueued;self._service_ns+=elapsed
                        skipped=list(self._pending);self._pending.clear()
                        self._skipped+=len(skipped)
                    ticket._result.set_exception(cause)
                    for _,_,t in skipped:t._result.set_exception(RuntimeError("earlier command failed before dispatch"))
                    break
                elapsed=monotonic_ns()-start
                with self._cv:
                    self._completed+=1;self._in_flight=0
                    self._wait_ns+=start-enqueued;self._service_ns+=elapsed
                ticket._result.set_result(result)
                del result,value,ticket
        finally:
            try:
                owner.close()
                if getattr(owner,"quarantined_domains",()):
                    raise HeldOwner(owner)
            except BaseException as error:
                if not isinstance(error,HeldOwner) and getattr(owner,"quarantined_domains",()):
                    held=HeldOwner(owner)
                    held.__cause__=error
                    error=held
                self._finished.set_exception(error)
            else:self._finished.set_result(None)

    def stats(self):
        with self._cv:
            return dict(semantics="host FIFO over synchronous owner operations",accepted=self._accepted,
                        completed=self._completed,failed=self._failed,not_dispatched=self._skipped,
                        queued=len(self._pending),in_flight=self._in_flight,host_queue_ns=self._wait_ns,
                        host_service_ns=self._service_ns,device_event_ns=None,physical_overlap=None)

    def close(self,timeout=None):
        if get_ident()==self._worker.ident:raise RuntimeError("cannot join own stream")
        with self._cv:
            self._closing=True;self._cv.notify()
        try:
            self._finished.result(timeout=timeout)
        except HeldOwner as held:
            if held.owner.quarantined_domains:
                raise
        finally:
            if self._finished.done():
                self._worker.join()


@dataclass(frozen=True)
class ChainRequest:
    stages: tuple
    activation: bytes
    weights: tuple
    pins: tuple=()

    @classmethod
    def capture(cls,stages,activation,weights,*,pins=None):
        if type(activation) is not bytes or any(type(data) is not bytes for data in weights.values()):
            raise TypeError("immutable bytes required for deferred storage")
        return cls(tuple(stages),activation,tuple(weights.items()),tuple((pins or {}).items()))

    @staticmethod
    def execute(owner,request):
        return owner.run(request.stages,request.activation,dict(request.weights),pins=dict(request.pins))
