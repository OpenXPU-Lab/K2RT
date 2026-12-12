"""Schedule requests on long-lived, owner-thread-bound K2RT lanes."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from threading import Lock, RLock
from time import monotonic_ns


class AmbiguousCompletion(RuntimeError):
    """The owner cannot prove that a submitted operation has stopped using its resources."""


class DrainUnproved(RuntimeError):
    """No destructive retirement was attempted. The provider may supply proof later."""


@dataclass(frozen=True)
class PriorityRequest:
    args: tuple
    priority: int = 0

    def __post_init__(self):
        if type(self.args) is not tuple or type(self.priority) is not int:
            raise ValueError("expected request arguments and an integer priority")


class OwnerLanes:
    def __init__(self, domains, create):
        domains = tuple(domains)
        if domains not in ((0,), (1,), (0, 1)) or any(type(pd) is not int for pd in domains):
            raise ValueError("unsupported physical topology for this card")
        self.owners = []
        self.quarantined = {}
        self._quarantine_threads = {}
        self._retirement = {}
        self._uncertain = set()
        self.failed = False
        self.gate = RLock()
        try:
            for pd in domains:
                thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"k2rt-pd{pd}")
                try:
                    created = thread.submit(create, pd)
                    try:
                        lane = created.result()
                    except (KeyboardInterrupt, SystemExit):
                        # Creation can finish on the owner after its observer was interrupted.
                        def retire_unobserved(future=created):
                            if not future.cancelled() and future.exception() is None:
                                future.result().close()
                        thread.submit(retire_unobserved).result()
                        raise
                except BaseException:
                    thread.shutdown(wait=True)
                    raise
                self.owners.append((pd, thread, lane))
        except BaseException as exc:
            try:
                self.close()
            except BaseException as cleanup:
                raise exc from cleanup
            raise

    def check_open(self):
        if self.failed or not self.owners:
            raise RuntimeError("closed or retired logical queue")

    def call(self, pd, method, *args):
        for current, thread, lane in self.owners:
            if current == pd:
                try:
                    return thread.submit(lambda: getattr(lane, method)(*args)).result()
                except (KeyboardInterrupt, SystemExit) as error:
                    self._uncertain.add(pd)
                    raise AmbiguousCompletion(f"interrupted wait for PD{pd} {method}") from error
        raise ValueError(f"PD{pd} has no open owner")

    def stats(self):
        with self.gate:
            return [thread.submit(lane.stats).result() for _, thread, lane in self.owners]

    def close(self, quarantine=()):
        with self.gate:
            owners, self.owners = self.owners, []
            self.failed = True
            errors = []
            for pd, thread, lane in owners:
                try:
                    if pd in quarantine or pd in self._uncertain:
                        self.quarantined[pd] = lane
                    else:
                        self._retirement[pd] = thread.submit(lane.close)
                        self._retirement[pd].result()
                        del self._retirement[pd]
                except BaseException as exc:
                    self.quarantined[pd] = lane
                    errors.append(exc)
                finally:
                    if pd in self.quarantined:
                        self._quarantine_threads[pd] = thread
                    else:
                        thread.shutdown(wait=True)
            if errors:
                raise RuntimeError("lane disposal failed") from errors[0]

    def recover(self, pd):
        """Retire a held lane only when its original provider can prove a successful drain."""
        with self.gate:
            if pd not in self.quarantined:
                raise ValueError("owner is not held")
            thread = self._quarantine_threads[pd]
            lane = self.quarantined[pd]

            def retire():
                drain = getattr(lane, "drain_quarantine", None)
                if drain is None or drain() is not True:
                    raise DrainUnproved("completion still unproved")
                lane.close()

            if pd not in self._retirement:
                self._retirement[pd] = thread.submit(retire)
            try:
                self._retirement[pd].result()
            except DrainUnproved:
                # This outcome precedes close. An interrupted observer keeps the same future.
                del self._retirement[pd]
                raise
            thread.shutdown(wait=True)
            del self._retirement[pd]
            del self.quarantined[pd]
            del self._quarantine_threads[pd]
            self._uncertain.discard(pd)


class ReplicaQueue(OwnerLanes):
    def run(self, jobs):
        with self.gate:
            self.check_open()
            requests = list(jobs)
            ordered = iter(sorted(
                enumerate(requests),
                key=lambda item: -item[1].priority if isinstance(item[1], PriorityRequest) else 0,
            ))
            output = [None] * len(requests)
            pending = {}
            admission = Lock()
            stopped = False
            begin = monotonic_ns()

            def run_lane(pd, lane, args):
                nonlocal stopped
                try:
                    return lane.run(*args)
                except BaseException as cause:
                    with admission:
                        stopped = True
                        if isinstance(cause,(AmbiguousCompletion,KeyboardInterrupt,SystemExit)):
                            self._uncertain.add(pd)
                    raise

            def assign(owner):
                pd, thread, lane = owner
                with admission:
                    job = None if stopped else next(ordered, None)
                    if job is not None:
                        index, request = job
                        args = request.args if isinstance(request, PriorityRequest) else request
                        pending[thread.submit(run_lane, pd, lane, args)] = (owner, index)

            try:
                for owner in self.owners:
                    assign(owner)
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    free = []
                    for future in done:
                        owner, index = pending.pop(future)
                        output[index] = dict(pd=owner[0], index=index, **future.result())
                        free.append(owner)
                    for owner in sorted(free, key=lambda item: item[0]):
                        assign(owner)
            except BaseException:
                self.failed = True
                if pending:
                    wait(pending)
                raise
            return dict(begin_ns=begin, end_ns=monotonic_ns(), requests=output)
