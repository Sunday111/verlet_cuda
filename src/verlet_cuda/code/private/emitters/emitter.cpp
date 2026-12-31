#include "emitter.hpp"

#include <kiki/ui.hpp>

namespace verlet
{
void Emitter::DrawControls(kiki::Context& ui)
{
    if (ui.Button("Delete")) pending_kill = true;
    ui.SameLine();
    if (ui.Button("Clone")) clone_requested = true;
    ui.Checkbox("Enabled", enabled).Apply(enabled);
}

void Emitter::ResetRuntimeState()
{
    ui_id = 0;
    pending_kill = false;
    clone_requested = false;
    enabled = false;
}

}  // namespace verlet
