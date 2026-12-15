#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
cd /op
for opt in 0 3; do
    g++ -std=c++17 -O"$opt" -I/shared -I/native/include -I/native/backends/kl1/v04 \
        -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
        dense41.cpp test_dense41.cpp -o /tmp/check
    /tmp/check
    g++ -std=c++17 -O"$opt" -I/shared -I/native/include -I/native/backends/kl1/v04 \
        -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
        dense41.cpp graph42.cpp test_graph42.cpp -o /tmp/graph42
    /tmp/graph42 /op/slots.txt
    g++ -std=c++17 -O"$opt" -I/shared -I/native/include -I/native/backends/kl1/v04 \
        -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
        w13/owner.cpp w13/test_owner.cpp -o /tmp/w13
    /tmp/w13
    g++ -std=c++17 -O"$opt" -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
        dense_pack.cpp test_pack.cpp -o /tmp/check_pack
    /tmp/check_pack /fixture/q5.bin /fixture/N512.w5 /fixture/K2048.x8
done
g++ -std=c++17 -O3 -I/shared -I/native/include -I/native/backends/kl1/v04 -fPIC -c dense41.cpp -o /out/dense41.o
g++ -std=c++17 -O3 -fPIC -c dense_pack.cpp -o /out/pack.o
sha256sum /out/dense41.o /out/pack.o
g++ -std=c++17 -O3 -I/shared -I/native/include -I/native/backends/kl1/v04 -fPIC -c graph42.cpp -o /out/graph42.o
sha256sum /out/graph42.o
