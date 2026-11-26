#pragma once

#include <cstddef>
#include <vector>

namespace kernellab {

struct Stats {
    std::size_t count = 0;
    double min = 0.0;
    double max = 0.0;
    double mean = 0.0;
    double median = 0.0;
    double p90 = 0.0;
    double p99 = 0.0;
};

Stats summarize(std::vector<double> samples);

} // namespace kernellab
