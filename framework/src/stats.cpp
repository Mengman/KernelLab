#include "kernellab/stats.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace kernellab {

namespace {

std::size_t nearest_rank(double percentile, std::size_t n) {
    const double rank = std::ceil(percentile / 100.0 * static_cast<double>(n));
    const auto idx = static_cast<std::size_t>(std::max(1.0, rank)) - 1;
    return std::min(idx, n - 1);
}

} // namespace

Stats summarize(std::vector<double> samples) {
    if (samples.empty()) {
        return Stats{};
    }
    Stats s{};
    s.count = samples.size();
    std::sort(samples.begin(), samples.end());
    s.min = samples.front();
    s.max = samples.back();
    s.mean = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(s.count);
    s.median = samples[nearest_rank(50.0, s.count)];
    s.p90 = samples[nearest_rank(90.0, s.count)];
    s.p99 = samples[nearest_rank(99.0, s.count)];
    return s;
}

} // namespace kernellab
