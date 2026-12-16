# Joint M32 accounting

The standalone `joint_account.py` exports `account(log, delta, layers)`.
Pass it as the base accountant to the existing joint HC and QSA wrappers.
Those wrappers still verify their own records and reconcile their physical queue
tickets before calling the base accountant. The base keeps the original GDN,
state-cache, Q6_K head, data-transfer and two-domain queue checks.

Emit `g32` after `g16` in both route and batch records, including on zero
counts. The first batch with M32 on a domain requires one prior
`K54 bind pd=P images=3 bytes=18240 ns=T` record for that domain.
No M32 on a domain means no binding record. The result reports code traffic
and timing in `lazy_bind`. The original data-only traffic fields and owner
counters exclude these code bytes.

Historical logs require `account(log, delta, layers, legacy=True)`.
Keep this flag off in live operation. The transition does not need to rewrite
historical evidence.

Run the offline tests with `python -B test_account.py [EVIDENCE_DIR]`.
The optional operand is the original joint evidence directory containing
`task.json`, `delta.json`, and `run/service/llama-server.log`.
To recreate the generated module, run
`python generate.py ORIGINAL_JOINT_ACCOUNT MOE53_WIDE_ACCOUNT joint_account.py`.
The inputs are the MAIN46 joint accountant and the MOE53 wide graph accountant,
respectively. The generator and runtime use the Python standard library.

Offline replay of accepted m43capb2 closed at 444/751 Top8 rows,
60,140 launches and 3,310 waits. Replay of m43jointb1 still rejects the
missing GDN state counter. Simulated joint accounting covers 4,096-row
callbacks, no binding, either single domain, both domains, and malformed
binding, ticket, dispatch, transfer and cache receipts.
