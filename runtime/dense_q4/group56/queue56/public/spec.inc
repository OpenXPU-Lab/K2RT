// SPDX-License-Identifier: MIT
// Host descriptor for an isolated, complete contiguous M1 branch.
struct QueueView56 {
    void* root;
    size_t bytes,offset;
};
struct QueueBranch56 {
    const void* runtime;
    uint64_t generation;
    int width; // 256 -> Q, K, V in caller order after Q; 5632/6144 -> Gate, Up, Down
    bool pair;
    bool segmented;
    QueueView56 x, y[3], h;
    const CommonQ4Weight* w[3];
    uint64_t weight_generation[3];
    QueueView56 packed[3];
};
struct QueueReport56 {
    uint64_t generation;
    unsigned submitted, completed, waits, quant, generic, wave, glu;
};
// false = preflight miss, no launch. A device failure after issue is fatal.
bool common_q4_queue56(CommonQ4Workspace&,Kernel&,const QueueBranch56&,QueueReport56&);
