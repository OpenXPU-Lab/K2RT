# L0 GDN Native17 command builder

The caller owns one Native17 session, one PD, the allocation leases and the graph lifetime. Bind the five images in images.csv on that PD. Use the loader SHA-256, zero-padded loader length, symbol, grid, argument kinds and loader PC from the manifest. The manifest PC is the Native17 load PC, including the entry trampoline. Set the five returned kernel IDs in k2rt46_gdn_binding_v1 using the enum image order.

Give the builder all 15 views on both calls. Each view supplies the role, PD, allocation ID, capacity, offset and exact live span. Set reserved to zero and set size on each descriptor and on the binding. Views can be listed in any order. Nonoverlapping subviews can share a single allocation ID. The same ID must report the same capacity. The owner resolves the Native17 handles, verifies the physical aperture and disjointness across handles, and pins views and kernels. The owner also confirms the weight identities, view generations, read readiness and write reservations. The builder checks the supplied metadata and produces the records synchronously.

```cpp
k2rt_v04_graph_command graph[9]{};
if (k2rt46_gdn_build_v1(&binding, views, K2RT46_GDN_VIEW_COUNT,
                       K2RT46_GDN_FRONT, graph, 3) != K2RT41_OK)
    return K2RT41_INVALID;
if (k2rt46_gdn_build_v1(&binding, views, K2RT46_GDN_VIEW_COUNT,
                       K2RT46_GDN_BACK, graph + 7, 2) != K2RT41_OK)
    return K2RT41_INVALID;
// The caller fills graph[3..6] with its middle GDN commands.
```

FRONT emits Q8_K/W13 EW encode, fused Q4_K projection and BF16 beta/alpha. X is shared input to the front encoder and BF16 projection. QKVZ and BA feed the middle, which writes MID. BACK emits Q6_K activation quantization and on-chip output projection. The caller inserts any final wait and applies the session's existing graph preparation, execution, publication and failure retirement. A rejected build leaves all output records untouched. Successful calls write exactly the selected segment. The builder only emits Native17 launch records.

```sh
bash build_host.sh "$NATIVE17_INCLUDE" "$K2RT_INCLUDE" "$MAIN41_INCLUDE" ./build-host
```

The host build runs the mock at O0 and O3 with UBSan and checks that both standalone builder objects have zero undefined symbols. It produces a standalone static archive and Linux shared library.
