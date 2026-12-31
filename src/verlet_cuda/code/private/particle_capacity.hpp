#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "constants.hpp"

namespace verlet
{
// PopulateGrid rounds up to a multiple of 256 using 32-bit indices.
static_assert(constants::kMaxObjects <= std::numeric_limits<std::uint32_t>::max() - 255);

struct ParticleReservation
{
    std::size_t capacity;
    bool allocate_cache;
};

[[nodiscard]] constexpr std::size_t NextCapacity(std::size_t current, std::size_t required, std::size_t limit)
{
    if (required > limit || current > limit) throw std::length_error("Particle capacity exceeded");
    if (required <= current) return current;
    const auto increment = current ? std::max(current / 2, std::size_t{1}) : std::size_t{5000};
    return std::max(required, current + std::min(increment, limit - current));
}

[[nodiscard]] constexpr ParticleReservation
PlanReservation(std::size_t current, std::size_t required, std::size_t limit, bool has_cache)
{
    const auto capacity = NextCapacity(current, required, limit);
    return {capacity, required >= constants::kCollisionCacheMinObjects && (!has_cache || capacity != current)};
}
}  // namespace verlet
