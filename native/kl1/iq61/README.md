# IQ61 C++ owner verifier tests

Run on a C++17 Linux host with GCC and the undefined-behavior sanitizer.

    sh ci.sh

This test uses ordinary C++ structs with the v04 17-argument layout.
The diagnostic stream, handles, coefficients, parent, issue counter and
ticket are fixtures. No SDK, runtime library, model, device or network is
needed. The CI script builds in a temporary directory, runs the executable
and removes only its own test binary and directory.

The test exercises the verifier in verify.hpp. It rejects 35 cases
including stale generations, wrong threads, swapped roles, malformed
arguments, bad slot offsets, a corrupt final wait, owner failure, a
non-advancing ticket, refused claim and an aliased output. It checks
that a failure does not publish a partial result and that the original
hook is restored. It also denies reuse after success and checks a new
independent scope. Assertions must stay enabled.

The public fixture checks the verifier boundary only. Real callback
eligibility, deployment approval, exception handling by the enclosing
session, arithmetic and performance require separate evidence. Keep the
original claim, owner session, stream and retirement checks. This is not
a runner or a source of execution authority.

Original K2RT host code under Apache-2.0. Retain the repository LICENSE,
NOTICE and THIRD_PARTY_NOTICES.md. The verifier is unchanged from the
companion compiler reference overlay, SHA-256
ca3181cf24ca5e0323685c5bb20c40627c97401e038e05ec2315d271de14281f.
