#include "kernellab/device.h"
#include "kernellab/lab_runner.h"
#include "kernellab/stats.h"
#include "kernellab/verify.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

void test_stats() {
    const auto empty = kernellab::summarize({});
    require(empty.count == 0, "empty stats count must be 0");

    const auto s = kernellab::summarize({5.0, 1.0, 3.0, 2.0, 4.0});
    require(s.count == 5, "stats count mismatch");
    require(std::abs(s.min - 1.0) < 1e-12, "stats min mismatch");
    require(std::abs(s.max - 5.0) < 1e-12, "stats max mismatch");
    require(std::abs(s.mean - 3.0) < 1e-12, "stats mean mismatch");
    require(std::abs(s.median - 3.0) < 1e-12, "stats median mismatch");
}

void test_verify_and_fp16() {
    const std::vector<float> a = {1.0f, -2.5f, 0.0f, 3.14159f};
    const std::vector<float> b = {1.00001f, -2.5f, 0.0f, 3.1416f};
    const auto ok = kernellab::check_allclose(a.data(), b.data(), a.size(), 1e-3, 1e-3);
    require(ok.passed, "close vectors should pass");

    std::vector<float> bad = b;
    bad[2] = 1.0f;
    const auto fail = kernellab::check_allclose(a.data(), bad.data(), a.size(), 1e-4, 1e-4);
    require(!fail.passed && fail.first_bad_idx == 2, "mismatch should be detected at index 2");

    // Verify IEEE-754 fp32 <-> fp16 roundtrip for common values.
    for (float v : {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.5f, 65504.0f, -0.125f}) {
        const uint16_t h = kernellab::fp32_to_fp16(v);
        const float back = kernellab::fp16_to_fp32(h);
        require(std::abs(back - v) <= 1e-3f * std::max(1.0f, std::abs(v)), "fp16 roundtrip failed");
    }
}

void test_verify_tracker() {
    kernellab::VerifyTracker t_todo{};
    t_todo.record_impl(true, false);
    require(t_todo.exit_code() == 77, "all-TODO lab must return CTest skip code 77");

    kernellab::VerifyTracker t_partial{};
    t_partial.record_impl(false, true);
    t_partial.record_impl(true, false);
    require(t_partial.exit_code() == 0, "passing Level 1 + remaining TODOs must return 0");

    kernellab::VerifyTracker t_fail{};
    t_fail.record_impl(false, true);
    t_fail.record_impl(false, false);
    require(t_fail.exit_code() == 1, "any failed implemented kernel must return 1");
}

void test_device_query() {
    const auto inv = kernellab::query_devices();
    require(!inv.status.empty(), "device inventory status must be non-empty");
}

} // namespace

int main() {
    try {
        test_stats();
        test_verify_and_fp16();
        test_verify_tracker();
        test_device_query();
        std::cout << "[PASS] KernelLab framework unit tests passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }
}
