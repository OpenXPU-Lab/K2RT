# Two-slot expert result handoff

This optional C++17 host helper is an original K2RT contribution under Apache-2.0. Keep the root K2RT LICENSE and NOTICE. No frontend, model, runtime binary or SDK is included. It has no authority to dispatch work.

    c++ -std=c++17 -O0 -Wall -Wextra -Werror -pedantic test.cpp -o test
    ./test

Use the helper on a serialized owner with two alternating result objects. Only the active result can be reused. Both objects must outlive the operation. The parent's fence covers every pending copy and evaluator. Its normal return must mean completion. A fallible scheduler needs an adapter that checks the status and stops on failure. The type checks reject an ignored return value. If the fence throws, the active pointer is already cleared, both slots still hold their original resources and the parent must contain the failure before any reuse. Keep exceptions inside the host boundary. The reset and forget methods must not throw.

On a cache hit, use the existing code unchanged. On a rebuild replace the active-pointer clear and target reset with before_rebuild(active, target, fence). Continue with the parent's ordinary scheduler reset and allocation. The helper fences at most once if either result holds expert resources. When switching slots it releases the outgoing expert result only after draining. It does not reset a distinct outgoing ordinary result.

On failed graph construction, failed allocation or rejected submission, invoke discard_failed(active, target, fence, forget) before returning the original failure. The result must be the current candidate or the active result. The forget callback resets the existing scheduler after the fence. Queued copies must also be covered. Status collection, generation revocation, rollback and terminal failure policy stay with the owner. Do not fall back to CPU after an attempted submit. Do not use this helper to handle an unresponsive backend without an effective fence.

The test uses controlled object state, not a device. It checks both slot directions, empty and ordinary caches, same-slot replacement, ownership combinations and failure ordering.
