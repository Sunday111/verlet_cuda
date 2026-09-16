#include "../src/verlet_cuda/code/private/emitters/burst_layout.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

int main()
{
    const auto require = [](bool condition)
    {
        if (!condition) throw std::runtime_error("Burst layout regression");
    };
    require(verlet::BurstLayout::Generate(0, true, true).empty());
    require(verlet::BurstLayout::Centre({}) == verlet::Vec2f{});
    const auto central_previous = verlet::BurstLayout::PreviousPosition({}, {}, 80.f, verlet::BurstMotion::Radial);
    require(central_previous.x() == 0.f && central_previous.y() < 0.f);
    constexpr auto bounds = verlet::constants::kWorldRange.Enlarged(-2.f);
    const auto less = [](const verlet::Vec2f& a, const verlet::Vec2f& b)
    {
        return a.y() != b.y() ? a.y() < b.y() : a.x() < b.x();
    };
    for (bool packing : {false, true})
    {
        for (size_t count : {size_t{1}, size_t{37}, size_t{10000}})
        {
            auto ordered = verlet::BurstLayout::Generate(count, packing, false);
            auto shuffled = verlet::BurstLayout::Generate(count, packing, true);
            require(ordered.size() == count && shuffled.size() == count);
            require(shuffled == verlet::BurstLayout::Generate(count, packing, true));
            if (count > 1) require(ordered != shuffled);
            for (const auto& position : ordered) require(position == bounds.Clamp(position));
            const auto centre = verlet::BurstLayout::Centre(ordered);
            require(centre == verlet::BurstLayout::Centre(shuffled));
            for (const auto& position : ordered)
            {
                for (const auto motion : {verlet::BurstMotion::Linear, verlet::BurstMotion::Radial})
                {
                    require(verlet::BurstLayout::PreviousPosition(position, centre, 0.f, motion) == position);
                    const auto displacement =
                        position - verlet::BurstLayout::PreviousPosition(position, centre, 80.f, motion);
                    require(
                        std::abs(displacement.Length() - 80.f * verlet::constants::kTimeSubStepDurationSeconds) <
                        0.0003f);
                    if (motion == verlet::BurstMotion::Linear)
                        require(displacement.x() == 0.f && displacement.y() > 0.f);
                    else if ((position - centre).SquaredLength() > 0.f)
                        require((displacement.Normalized() - (position - centre).Normalized()).Length() < 0.002f);
                }
            }
            std::sort(ordered.begin(), ordered.end(), less);
            std::sort(shuffled.begin(), shuffled.end(), less);
            require(ordered == shuffled);
            if (packing)
            {
                for (size_t i = 0; i < count; ++i)
                {
                    for (size_t j = i + 1; j < count && ordered[j].y() - ordered[i].y() < 1.f; ++j)
                        require((ordered[j] - ordered[i]).SquaredLength() >= 1.f);
                }
            }
        }
    }
    const auto too_many = static_cast<size_t>(bounds.Extent().x() * bounds.Extent().y() * 2.f);
    require(verlet::BurstLayout::Generate(too_many, true, false).empty());
    std::cout << "Burst layout checks passed\n";
}
