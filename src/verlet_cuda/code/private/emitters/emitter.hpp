#pragma once

#include <cstdint>
#include <memory>

#include "emitter_type.hpp"

namespace kiki
{
class Context;
}

namespace verlet
{

class VerletCudaApp;

class Emitter
{
public:
    virtual void Tick(VerletCudaApp& app) = 0;
    virtual void GUI(kiki::Context& ui) = 0;
    [[nodiscard]] virtual constexpr EmitterType GetType() const = 0;
    [[nodiscard]] virtual std::unique_ptr<Emitter> Clone() const = 0;
    virtual void ResetRuntimeState();
    virtual ~Emitter() = default;

    void DrawControls(kiki::Context& ui);

    std::uint64_t ui_id = 0;

    bool pending_kill = false;
    bool clone_requested = false;
    bool enabled = false;
};

}  // namespace verlet
