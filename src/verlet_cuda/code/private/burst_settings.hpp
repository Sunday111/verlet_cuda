#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

#include "emitters/burst_layout.hpp"

namespace verlet
{
struct BurstSettings
{
    std::size_t particles;
    std::size_t warmup;
    std::size_t samples;
    bool shuffle_storage;
    bool packing;
    float speed;
    BurstMotion motion;
    std::string output;
};

[[nodiscard]] inline BurstSettings ParseBurstSettings(const nlohmann::json& config)
{
    auto count = [](const nlohmann::json& value, const char* name)
    {
        if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<std::int64_t>() < 0) ||
            value.get<std::uint64_t>() == 0 || value.get<std::uint64_t>() > std::numeric_limits<std::size_t>::max())
            throw std::invalid_argument(std::string("Expected a positive integer for ") + name);
        return value.get<std::size_t>();
    };
    const auto particles = count(config.at("particles"), "particles");
    if (particles > constants::kMaxObjects) throw std::invalid_argument("Benchmark population exceeds capacity");
    const auto warmup = config.contains("warmup") ? count(config.at("warmup"), "warmup") : 120;
    const auto samples = config.contains("samples") ? count(config.at("samples"), "samples") : 300;
    if (samples > std::numeric_limits<std::size_t>::max() - warmup)
        throw std::invalid_argument("Benchmark frame interval overflows");
    const auto motion = config.value("motion", std::string{"radial"});
    if (motion != "linear" && motion != "radial") throw std::invalid_argument("Invalid burst motion");
    if (config.contains("speed") && !config.at("speed").is_number())
        throw std::invalid_argument("Expected a numeric burst speed");
    const auto speed = config.value("speed", 80.);
    if (!std::isfinite(speed) || speed < 0. || speed > 240.) throw std::invalid_argument("Invalid burst speed");
    const auto output = config.at("output").get<std::string>();
    if (output.empty() || output.contains('\0')) throw std::invalid_argument("Invalid benchmark output path");
    return {
        particles,
        warmup,
        samples,
        config.value("shuffle_storage", true),
        config.value("packing", true),
        static_cast<float>(speed),
        motion == "linear" ? BurstMotion::Linear : BurstMotion::Radial,
        output};
}
}  // namespace verlet
