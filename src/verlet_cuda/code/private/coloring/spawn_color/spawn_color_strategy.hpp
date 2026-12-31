#pragma once

#include "coloring/object_color_function.hpp"
#include "refl/get_type_info.hpp"

namespace kiki
{
class Context;
}

namespace verlet
{
class VerletCudaApp;
class SpawnColorStrategy
{
public:
    explicit SpawnColorStrategy(const VerletCudaApp& app) : app_{&app} {}
    virtual ~SpawnColorStrategy() = default;
    [[nodiscard]] virtual ObjectColorFunction GetColorFunction() = 0;
    [[nodiscard]] virtual const refl::Type& GetType() const = 0;
    virtual void DrawGUI(kiki::Context&) {}

    [[nodiscard]] const VerletCudaApp& GetApp() const { return *app_; }

private:
    const VerletCudaApp* app_ = nullptr;
};
}  // namespace verlet
