#include "ordered_streams.hpp"

#include <cassert>
#include <cstdio>
#include <memory>
#include <sys/wait.h>
#include <thread>
#include <vector>

using kl1_queue8::CrossStream;
using kl1_queue8::OrderedStreams;
using kl1_queue8::StreamStatus;
using kl1_queue8::Ticket;

int main() {
    OrderedStreams<2> first, foreign;
    std::vector<int> events;
    auto launch = [&](size_t lane) { events.push_back(1 + lane); return 0; };
    auto wait = [&](size_t lane) { events.push_back(3 + lane); return 0; };
    auto expect = [&](std::initializer_list<int> expected) {
        assert(events == std::vector<int>(expected));
        events.clear();
    };
    Ticket a, b, c, invalid, other;
    assert(first.submit(0, {}, CrossStream::require_completion, launch, wait, a));
    assert(first.submit(0, {a}, CrossStream::require_completion, launch, wait, b));
    expect({1, 1});
    assert(first.submit(1, {a, b}, CrossStream::require_completion, launch, wait, c).status == StreamStatus::requires_join);
    assert(first.submit(1, {a, invalid}, CrossStream::host_join, launch, wait, c).status == StreamStatus::rejected);
    expect({});
    const std::vector<Ticket> dep_list{a, b, a};
    assert(first.submit(1, dep_list, CrossStream::host_join, launch, wait, c));
    assert(first.complete(a, wait));
    assert(first.complete(b, wait));
    assert(first.drain(wait));
    assert(first.drain(wait));
    expect({3, 2, 4});
    assert(first.submit(1, {a, c}, CrossStream::require_completion, launch, wait, c));
    assert(first.complete(c, wait));
    expect({2, 4});
    assert(foreign.submit(0, {}, CrossStream::require_completion, launch, wait, other));
    assert(first.submit(0, {other}, CrossStream::host_join, launch, wait, c).status == StreamStatus::rejected);
    assert(first.submit(2, {}, CrossStream::host_join, launch, wait, c).status == StreamStatus::rejected);
    assert(first.submit(0, {}, static_cast<CrossStream>(2), launch, wait, c).status == StreamStatus::rejected);
    expect({1});

    std::thread other_thread([&] { assert(first.complete(a, wait).status == StreamStatus::rejected); });
    other_thread.join();
    auto child = fork();
    assert(child >= 0);
    if (!child) _exit(first.drain(wait).status == StreamStatus::rejected ? 0 : 1);
    int status = 0;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    expect({});
    std::unique_ptr<OrderedStreams<1>> expired_owner;
    std::thread constructor([&] { expired_owner = std::make_unique<OrderedStreams<1>>(); });
    constructor.join();
    std::thread late([&] {
        assert(expired_owner->submit(0, {}, CrossStream::host_join, launch, wait, c).status == StreamStatus::rejected);
    });
    late.join();
    expect({});

    OrderedStreams<2> failed_launch, failed_wait;
    auto bad_launch = [&](size_t lane) { events.push_back(1 + lane); return -12; };
    auto bad_wait = [&](size_t lane) { events.push_back(3 + lane); return -54; };
    const auto failed = failed_launch.submit(0, {}, CrossStream::require_completion, bad_launch, wait, a);
    assert(failed.status == StreamStatus::failed && failed.sdk_status == -12);
    assert(failed_launch.complete(a, wait).sdk_status == -12 && failed_launch.drain(wait).sdk_status == -12);
    expect({1});
    assert(failed_wait.submit(1, {}, CrossStream::require_completion, launch, wait, b));
    assert(failed_wait.submit(0, {b}, CrossStream::host_join, launch, bad_wait, c).sdk_status == -54);
    assert(failed_wait.drain(wait).sdk_status == -54);
    assert(failed_wait.submit(0, {}, CrossStream::require_completion, launch, wait, a).sdk_status == -54);
    expect({2, 4});
    std::puts("ticket contract: same stream, joined and rejected cross dependencies, deduplicated wait, lifetime and failures PASS");
}
