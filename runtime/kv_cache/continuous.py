"""Continuous admission over a host PagePool. An injected batch executor owns numerical evaluation."""
from collections import OrderedDict
from dataclasses import dataclass, field

from .sequence import tokens_checked


@dataclass(frozen=True)
class WorkItem:
    name: str
    position: int
    tokens: tuple
    phase: str


@dataclass
class Request:
    prompt: tuple
    limit: int
    cursor: int
    generated: list = field(default_factory=list)


class ContinuousQueue:
    """Single scheduler owner. Move pages between steps.

    The evaluator must remain side-effect-free until its rows are accepted.
    """
    def __init__(self,pool,chunk_tokens,*,context_limit=None,stop_tokens=()):
        if type(chunk_tokens) is not int or chunk_tokens < 1:
            raise ValueError("positive prefill chunk required")
        self.pool = pool
        self.chunk_tokens = chunk_tokens
        if context_limit is not None and (type(context_limit) is not int or context_limit<1):
            raise ValueError("invalid model context")
        self.context_limit=context_limit
        self.stop_tokens=frozenset(tokens_checked(stop_tokens))
        self.active = OrderedDict()

    def admit(self,name,prompt,max_new_tokens):
        prompt = tokens_checked(prompt)
        if not prompt or type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("empty prompt or invalid generation length")
        if self.context_limit is not None and len(prompt)+max_new_tokens-1>self.context_limit:
            raise ValueError("request exceeds configured position limit")
        # Even a full prefix hit needs the final prompt position to produce next-token logits.
        position = self.pool.open(name,prompt[:-1])
        self.active[name] = Request(prompt,max_new_tokens,position)
        return position

    def cancel(self,name):
        if name not in self.active:
            raise KeyError(name)
        self.pool.close(name)
        del self.active[name]

    def step(self,token_budget,evaluate):
        if type(token_budget) is not int or token_budget < 1:
            raise ValueError("positive token budget required")
        order = []
        todo = []
        for name,req in self.active.items():
            if not token_budget:
                break
            phase = "prefill" if req.cursor < len(req.prompt) else "decode"
            if self.pool.requires_restore(name):
                order.append((name, phase, None))
                continue
            if phase == "prefill":
                part = req.prompt[req.cursor:req.cursor+min(token_budget,self.chunk_tokens)]
            else:
                part = (req.generated[-1],)
            item = WorkItem(name,req.cursor,part,phase)
            todo.append(item)
            order.append((name, phase, item))
            token_budget -= len(part)
        outputs = list(evaluate(tuple(todo))) if todo else []
        if len(outputs) != len(todo):
            raise ValueError("one result per request required")
        for item,(name,data,next_token) in zip(todo,outputs):
            if name != item.name or type(data) is not bytes or len(data)!=len(item.tokens)*self.pool.row_bytes:
                raise ValueError("invalid batch order or KV layout")
            tokens_checked((next_token,))
        result = []
        evaluated = iter(outputs)
        for name, phase, item in order:
            if item is None:
                result.append(dict(name=name,state="blocked",phase=phase,committed=0,reason="explicit restore required"))
                self.active.move_to_end(name)
                continue
            _, data, next_token = next(evaluated)
            req = self.active[name]
            try:
                self.pool.append(item.name,item.tokens,data)
            except MemoryError:
                result.append(dict(name=item.name,state="capacity",phase=item.phase,committed=0))
                self.active.move_to_end(item.name)
                continue
            except RuntimeError as error:
                result.append(dict(name=item.name,state="blocked",phase=item.phase,committed=0,reason=str(error)))
                self.active.move_to_end(item.name)
                continue
            except ValueError as error:
                # A deterministic prefix conflict belongs to this request. Deliver receipts
                # for earlier successful siblings and retire only the conflicting request.
                result.append(dict(name=item.name,state="rejected",phase=item.phase,committed=0,reason=str(error)))
                self.cancel(item.name)
                continue
            req.cursor += len(item.tokens)
            if req.cursor >= len(req.prompt):
                req.generated.append(next_token)
            done = len(req.generated)==req.limit or bool(req.generated and req.generated[-1] in self.stop_tokens)
            result.append(dict(name=item.name,state="complete" if done else "active",phase=item.phase,
                               committed=len(item.tokens),generated=tuple(req.generated)))
            if done:
                self.cancel(item.name)
            else:
                self.active.move_to_end(item.name)
        return result
