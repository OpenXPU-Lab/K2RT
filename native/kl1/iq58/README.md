# IQ2_S and IQ3_XXS host routing for Top8

This header selects continuous row ranges for the existing K2RT owner. It does no I/O, allocation on an accelerator, submission or synchronization. The unit of work is one callback. No input fingerprint selects a route.

Build the standalone synthetic checks with a C++17 compiler.

    c++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic test.cpp -o test
    ./test

## Integration

Use one Registry per graph weight group on its serialized owner thread. Before binding, the caller checks the operator contract, original route precedence, model provenance and eligibility of its existing implementations. The supported inference math uses normalized nonzero softmax coefficients, gate SiLU times up, down, then weighted addition in original Top8 slot order. Gate and up are each 2048 by 512 and down is 512 by 2048. The graph supplies the layer number, expert count, generation and one source file extent.

By default all three views must be contiguous IQ2_S (82 bytes per 256 weights). Passing `allow_xxs=true` to `bind` allows IQ3_XXS (98 bytes per 256 weights) for Down alone or for all three views. Gate and Up always have the same format. Each projection keeps its original block representation. Binding offers a host plan only. Dispatch still requires device qualification for the exact formats, shape, owner and numerical contract. See the group tests and [the native checks](test_formats.cpp).

Bind three immutable borrowed views in gate, up, down order. The binding verifier checks the trusted tensor descriptor and identity including role, layer, geometry, offset, byte count and full content. Keep the views and manifest immutable until clear. Before freeing views or replacing the owner, clear the registry. The pointer spans and generation must come from the same live parent session. The caller controls generation uniqueness, sequence, allocation ownership, and all alias and threading constraints.

Call choose with actual row count, contiguous Top8 IDs and weights, F32 activations, element counts and available workspace bytes after the aligned reservation. The piece verifier checks the exact role, expert index and compressed bytes against an independently trusted manifest. Each selected piece is verified once before returning any blocks. Verification callbacks are trusted and must fail closed. The synthetic test uses direct byte comparison.

A miss returns an empty plan and leaves the entire callback on its previous path. An invalid result means stale ownership or identity failure. Stop on errors or exceptions. An OK result still requires original execution and numerical gates. Never publish a partial result. The parent reuses one temporary workspace after previous consumers finish. Each block provides the sorted expert bank, row range, natural four-row group count, and original twenty region sizes with 256-byte guards on both sides accounted in the total. The policy minimizes block count, then grouped command count. These are structural estimates. They do not establish speed.

The test exercises synthetic inputs from 1 to 64 rows, multiple layer identifiers, exact capacity boundaries, stale generations, wrong tensor descriptors, changed active bytes, invalid inputs and lack of consecutive reuse. It does not reproduce private model numerics or establish hardware qualification.
