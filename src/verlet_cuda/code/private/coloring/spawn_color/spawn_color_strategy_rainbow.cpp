#include "spawn_color_strategy_rainbow.hpp"

#include <kiki/ui.hpp>

#include "edt/math/math.hpp"
#include "verlet_cuda_app.hpp"

namespace verlet
{
[[nodiscard]] ObjectColorFunction SpawnColorStrategyRainbow::GetColorFunction()
{
    return [t = edt::Math::DegToRad(phase_degrees_) +
                frequency_ * GetApp().GetTimeSeconds()]([[maybe_unused]] const VerletObject& object)
    {
        auto rgb = edt::Math::GetRainbowColors(t);
        Vec4u8 c;
        c.x() = rgb.x();
        c.y() = rgb.y();
        c.z() = rgb.z();
        c.w() = 255;
        return c.Cast<float>() / 255;
    };
}

void SpawnColorStrategyRainbow::DrawGUI(kiki::Context& ui)
{
    ui.Slider("Phase (deg)", phase_degrees_, 0.f, 180.f).Apply(phase_degrees_);
    ui.Drag("Frequency (rad/s)", frequency_, 0.05, 0.f, 2.f).Apply(frequency_);
}
}  // namespace verlet
