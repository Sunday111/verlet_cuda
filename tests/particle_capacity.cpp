#include "particle_capacity.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>

#include "burst_settings.hpp"

namespace
{
using namespace verlet;
constexpr auto threshold = constants::kCollisionCacheMinObjects;
constexpr auto limit = threshold + 1000000;
constexpr auto max_count = std::numeric_limits<std::size_t>::max();

static_assert(NextCapacity(0, 0, limit) == 0);
static_assert(NextCapacity(0, 1, 30) == 30);
static_assert(NextCapacity(0, 5000, limit) == 5000);
static_assert(NextCapacity(0, 1000000, limit) == 1000000);
static_assert(NextCapacity(5000, 5001, limit) == 7500);
static_assert(NextCapacity(5000, 1500000, limit) == 1500000);
static_assert(NextCapacity(max_count - 1, max_count, max_count) == max_count);
constexpr auto headroom = PlanReservation(threshold - 1, threshold - 1, limit, false);
static_assert(!headroom.allocate_cache);
constexpr auto growth = PlanReservation(threshold - 2, threshold - 1, limit, false);
static_assert(growth.capacity == limit && !growth.allocate_cache);
constexpr auto crossed = PlanReservation(growth.capacity, threshold, limit, false);
static_assert(crossed.capacity == growth.capacity && crossed.allocate_cache);
static_assert(!PlanReservation(limit, threshold + 1, limit, true).allocate_cache);
static_assert(PlanReservation(threshold, threshold + 1, limit, true).allocate_cache);
static_assert(PlanReservation(0, limit, limit, false).allocate_cache);

void Reject(const nlohmann::json& config)
{
    try
    {
        (void)ParseBurstSettings(config);
    }
    catch (const std::invalid_argument&)
    {
        return;
    }
    throw std::runtime_error("Accepted invalid burst settings: " + config.dump());
}
}  // namespace

int main()
{
    using Json = nlohmann::json;
    Json config = {{"particles", 1}, {"output", "report.csv"}};
    auto settings = ParseBurstSettings(config);
    if (settings.samples != 300 || settings.warmup != 120 || settings.motion != BurstMotion::Radial)
        throw std::runtime_error("Incorrect burst defaults");

    for (auto key : {"particles", "warmup", "samples"})
        for (const auto& invalid : Json::array({0, -1, 1.5, true, "1", max_count, 1.e30}))
        {
            auto bad = config;
            bad[key] = invalid;
            Reject(bad);
        }
    for (const auto& invalid : Json::array({-1.e-50, 240.000001, true, std::numeric_limits<double>::infinity()}))
    {
        auto bad = config;
        bad["speed"] = invalid;
        Reject(bad);
    }
    config["motion"] = "invalid";
    Reject(config);
    config["motion"] = "linear";
    config["speed"] = 240;
    config["particles"] = constants::kMaxObjects;
    if (ParseBurstSettings(config).motion != BurstMotion::Linear) throw std::runtime_error("Expected linear burst");
    config["particles"] = constants::kMaxObjects + 1;
    Reject(config);
    std::cout << "Particle capacity and burst settings passed\n";
}
