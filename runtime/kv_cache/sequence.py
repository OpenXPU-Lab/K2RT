"""Bounded host KV pages. Every configured row carries K/V for one position in one model contract."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock


@dataclass
class Page:
    data: bytes
    tokens: tuple
    users: int = 1
    cold: bool = False
    key: bytes | None = None


@dataclass
class Sequence:
    pages: list
    length: int
    prefix: bytes


def tokens_checked(tokens):
    tokens = tuple(tokens)
    if any(type(t) is not int or not 0 <= t < 2**32 for t in tokens):
        raise ValueError("expected uint32 token IDs")
    return tokens


def next_key(parent, tokens):
    return sha256(parent + b"".join(t.to_bytes(4,"little") for t in tokens)).digest()


class PagePool:
    """A single model/codec/position/adapter namespace; all public operations serialize on the pool lock."""
    def __init__(self, contract, row_bytes, page_tokens, hot_pages, cold_pages=0):
        if not isinstance(contract, bytes) or not contract:
            raise ValueError("immutable model and execution contract required")
        if any(type(x) is not int or x <= 0 for x in (row_bytes,page_tokens,hot_pages)):
            raise ValueError("positive page dimensions required")
        if type(cold_pages) is not int or cold_pages < 0:
            raise ValueError("negative cold capacity")
        self.root = sha256(contract).digest()
        self.row_bytes = row_bytes
        self.page_tokens = page_tokens
        self.capacity = (hot_pages, cold_pages)
        self.pages = {}
        self.prefixes = {}
        self.sequences = {}
        self.stats = Counter()
        self.serial = 0
        self.lock = RLock()

    def open(self, request, prompt=()):
        """Reuse consecutive complete hot pages. The caller submits the remaining tokens."""
        tokens = tokens_checked(prompt)
        with self.lock:
            if request in self.sequences:
                raise ValueError("duplicate request")
            sequence = Sequence([],0,self.root)
            for start in range(0,len(tokens)-self.page_tokens+1,self.page_tokens):
                key = next_key(sequence.prefix,tokens[start:start+self.page_tokens])
                pid = self.prefixes.get(key)
                if pid is None or self.pages[pid].cold:
                    break
                self.pages[pid].users += 1
                sequence.pages.append(pid)
                sequence.length += self.page_tokens
                sequence.prefix = key
            self.sequences[request] = sequence
            self.stats["prefix_hits_tokens"] += sequence.length
            return sequence.length

    def _victims(self, cold, additions, protect=()):
        count = sum(p.cold == cold for p in self.pages.values())
        needed = max(0,count + additions - self.capacity[int(cold)])
        free = [pid for pid,p in self.pages.items() if p.cold == cold and not p.users and pid not in protect]
        if len(free) < needed:
            raise MemoryError("insufficient KV tier capacity")
        return free[:needed]

    def _discard(self, pid):
        page = self.pages.pop(pid)
        if page.key is not None:
            del self.prefixes[page.key]

    def append(self, request, tokens, data):
        """Publish a chunk atomically after checking space and shared-prefix equality."""
        tokens = tokens_checked(tokens)
        if type(data) is not bytes or len(data) != len(tokens)*self.row_bytes:
            raise ValueError("KV row count mismatch")
        with self.lock:
            seq = self.sequences[request]
            if not tokens:
                return
            if any(self.pages[p].cold for p in seq.pages):
                raise RuntimeError("explicit restore required")
            tail = seq.pages[-1] if seq.length % self.page_tokens else None
            if tail is not None:
                page = self.pages[tail]
                tokens = page.tokens + tokens
                data = page.data + data
            staged = []
            key = seq.prefix
            reused = set()
            promote = set()
            for start in range(0,len(tokens),self.page_tokens):
                ids = tokens[start:start+self.page_tokens]
                payload = data[start*self.row_bytes:(start+len(ids))*self.row_bytes]
                full_key = next_key(key,ids) if len(ids)==self.page_tokens else None
                pid = self.prefixes.get(full_key)
                if pid is not None:
                    old = self.pages[pid]
                    if old.data != payload:
                        raise ValueError("same prefix produced different KV bytes under this contract")
                    if old.cold:
                        if old.users:
                            raise RuntimeError("matching prefix belongs to a parked request")
                        promote.add(pid)
                    reused.add(pid)
                staged.append((ids,payload,full_key,pid))
                if full_key is not None:
                    key = full_key
            needed = sum(pid is None for _,_,_,pid in staged) + len(promote) - int(tail is not None)
            for pid in self._victims(False,needed,reused):
                self._discard(pid)
            if tail is not None:
                seq.pages.pop()
                seq.length -= len(self.pages[tail].tokens)
                self._discard(tail)
            for ids,payload,full_key,pid in staged:
                if pid is None:
                    self.serial += 1
                    pid = self.serial
                    self.pages[pid] = Page(payload,ids,key=full_key)
                    if full_key is not None:
                        self.prefixes[full_key] = pid
                else:
                    if pid in promote:
                        self.pages[pid].data = payload
                        self.pages[pid].cold = False
                    self.pages[pid].users += 1
                seq.pages.append(pid)
                seq.length += len(ids)
            seq.prefix = key
            self.stats["appends"] += 1

    def move(self, request, *, cold):
        """Move retained pages to the selected simulated tier. Shared live pages stay in place."""
        if type(cold) is not bool:
            raise ValueError("explicit target tier required")
        with self.lock:
            pages = self.sequences[request].pages
            moving = [pid for pid in pages if self.pages[pid].cold != cold]
            if any(self.pages[pid].users != 1 for pid in moving):
                raise RuntimeError("cannot relocate another active request's shared page")
            victims = self._victims(cold,len(moving))
            copies = [memoryview(self.pages[pid].data).tobytes() for pid in moving]
            for pid in victims:
                self._discard(pid)
            for pid,blob in zip(moving,copies):
                self.pages[pid].cold = cold
                self.pages[pid].data = blob
            total = sum(map(len,copies))
            self.stats["host_spill_bytes" if cold else "host_restore_bytes"] += total
            return total

    def requires_restore(self, request):
        """Inspect the request's page tier without copying the KV payload."""
        with self.lock:
            return any(self.pages[pid].cold for pid in self.sequences[request].pages)

    def read(self,request,start=0,stop=None):
        with self.lock:
            seq = self.sequences[request]
            stop = seq.length if stop is None else stop
            if any(type(x) is not int for x in (start,stop)) or not 0 <= start <= stop <= seq.length:
                raise ValueError("invalid position interval")
            parts = []
            pos=start
            while pos < stop:
                index, offset = divmod(pos,self.page_tokens)
                page = self.pages[seq.pages[index]]
                if page.cold:
                    raise RuntimeError("explicit restore required")
                end=min(stop-pos+offset,len(page.tokens))
                parts.append(page.data[offset*self.row_bytes:end*self.row_bytes])
                pos+=end-offset
            return b"".join(parts)

    def close(self,request):
        with self.lock:
            seq = self.sequences.pop(request)
            for pid in seq.pages:
                page = self.pages[pid]
                page.users -= 1
                if page.users == 0 and page.key is None:
                    self._discard(pid)

    def snapshot(self):
        with self.lock:
            pages = list(self.pages.values())
            extent = self.row_bytes*self.page_tokens
            return {**self.stats,"provider":"host-memory","requests":len(self.sequences),
                    "hot_reserved_bytes":sum(not p.cold for p in pages)*extent,
                    "cold_reserved_bytes":sum(p.cold for p in pages)*extent,
                    "tail_slack_bytes":sum(extent-len(p.data) for p in pages),
                    "referenced_pages":sum(p.users>0 for p in pages),"cached_pages":len(self.prefixes),
                    "physical_submissions":0}
