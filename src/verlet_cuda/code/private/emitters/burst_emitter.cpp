#include "burst_emitter.hpp"

#include <kiki/ui.hpp>

#include "burst_layout.hpp"
#include "coloring/spawn_color/spawn_color_strategy.hpp"
#include "verlet_cuda_app.hpp"

namespace verlet
{
void BurstEmitter::Tick(VerletCudaApp& app)
{
    if (!enabled || emitted_ || !edt::Math::IsFinite(speed) || speed < 0.f) return;
    const size_t count = app.GetRemainingObjectCapacity();
    if (count == 0) return;
    const auto positions = BurstLayout::Generate(count, packing, shuffle_storage);
    does_not_fit_ = positions.size() != count;
    if (does_not_fit_)
    {
        enabled = false;
        return;
    }
    app.ReservePendingObjects(count);
    const auto centre = BurstLayout::Centre(positions);
    auto color = app.GetSpawnColorStrategy().GetColorFunction();
    for (const auto& position : positions)
    {
        const VerletObject object{.position = position};
        app.AddObject(
            object,
            BurstLayout::PreviousPosition(position, centre, speed, motion),
            {.color = color(object), .scale = Vec2f{} + constants::kObjectRadius});
    }
    emitted_ = true;
}

void BurstEmitter::GUI(kiki::Context& ui)
{
    if (!ui.Header("Burst")) return;
    DrawControls(ui);
    ui.Checkbox("Shuffle storage", shuffle_storage).Apply(shuffle_storage);
    ui.Checkbox("Packing", packing).Apply(packing);
    ui.Drag("Speed (units/s)", speed, 0.5, 0.f, 240.f).Apply(speed);
    if (ui.Radio("Linear", motion == BurstMotion::Linear)) motion = BurstMotion::Linear;
    ui.SameLine();
    if (ui.Radio("Radial", motion == BurstMotion::Radial)) motion = BurstMotion::Radial;
    ui.Text("Spawns the remaining budget once.");
    if (does_not_fit_)
    {
        ui.Text("Packed burst does not fit.");
        ui.Text("No particles were spawned.");
    }
    if (ui.Button("Rearm"))
    {
        emitted_ = false;
        does_not_fit_ = false;
    }
}

void BurstEmitter::ResetRuntimeState()
{
    Emitter::ResetRuntimeState();
    emitted_ = false;
    does_not_fit_ = false;
}

std::unique_ptr<Emitter> BurstEmitter::Clone() const
{
    auto clone = std::make_unique<BurstEmitter>(*this);
    clone->ResetRuntimeState();
    return clone;
}
}  // namespace verlet
