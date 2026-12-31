#pragma once

#include <fmt/chrono.h>

#include <chrono>
#include <cstdint>
#include <edt/math/float_range.hpp>
#include <edt/math/math.hpp>

#include "cuda_util.hpp"
#include "kernels.hpp"
#include "klvk/application.hpp"
#include "klvk/camera/camera_2d.hpp"
#include "klvk/rhi/graphics.hpp"
#include "klvk/window.hpp"
#include "klvk_rhi/policy.hpp"

namespace verlet
{

class SpawnColorStrategy;
class Emitter;

class VerletCudaApp : public klvk::Application
{
public:
    static constexpr unsigned kSeed = 12345;

    VerletCudaApp();
    ~VerletCudaApp() override;

    [[nodiscard]] klvk::rhi::Requirements GetGraphicsRequirements() const override;
    [[nodiscard]] bool AcceptVulkanAdapter(const klvk::rhi::DeviceCapabilities& adapter) const override;
    void Initialize() override;
    void CreateCircleMaskTexture();
    void CreatePipeline();
    void UpdateCamera();
    [[nodiscard]] Vec2f GetMousePositionInWorldCoordinates() const;
    void Tick() override;
    void PostTick() override;
    void ReservePendingObjects(size_t additional);
    void AddObject(const VerletObject& object, Vec2f previous_position, const VerletAppearance& appearance)
    {
        if (GetRemainingObjectCapacity() != 0)
        {
            if (pending_objects_.size() == pending_capacity_) ReservePendingObjects(1);
            pending_objects_.push_back(object);
            pending_previous_positions_.push_back(previous_position);
            pending_appearances_.push_back(appearance);
        }
    }

    [[nodiscard]] size_t GetMaxObjectsCount() const { return max_objects_count_; }
    [[nodiscard]] size_t GetObjectsCount() const { return used_objects_count_; }
    [[nodiscard]] size_t GetRemainingObjectCapacity() const
    {
        const size_t queued_objects_count = used_objects_count_ + pending_objects_.size();
        return queued_objects_count < GetMaxObjectsCount() ? GetMaxObjectsCount() - queued_objects_count : 0;
    }
    [[nodiscard]] SpawnColorStrategy& GetSpawnColorStrategy() const { return *spawn_color_strategy_; }

private:
    void SpawnPendingObjects();
    void DrawObjects();

private:
    struct BurstBenchmark;
    std::unique_ptr<BurstBenchmark> burst_benchmark_;
    size_t max_objects_count_ = constants::kMaxObjects;
    std::chrono::steady_clock::time_point fps_interval_start_{};
    size_t fps_interval_frames_ = 0;
    double measured_fps_ = 0.;
    cudaStream_t cuda_stream_{};

    std::unique_ptr<SpawnColorStrategy> spawn_color_strategy_;

    float zoom_power_ = 0.f;
    klvk::Camera2d camera_{};
    klvk::Viewport viewport_{};
    klvk::RenderTransforms2d render_transforms_{};

    struct ParticleStorage
    {
        size_t capacity = 0;
        CudaPtr<VerletObject> objects;
        CudaPtr<Vec2f> previous_positions;
        std::array<CudaVkBuffer, kFramesInFlight> snapshots;
        CudaVkBuffer appearances;

        void Allocate(size_t count, cudaStream_t stream, klvk::DeviceContext& device);
    };

    struct CollisionStorage
    {
        CudaPtr<Vec2f> positions;
        CudaPtr<uint32_t> links;
        CudaPtr<uint32_t> original_indices;
        CudaPtr<CollisionCacheMetadata> metadata;
        CudaPtr<Vec2f> previous_positions;

        void Allocate(size_t count, cudaStream_t stream);
        [[nodiscard]] CollisionCache View() const
        {
            return {positions.get(), links.get(), original_indices.get(), metadata.get(), previous_positions.get()};
        }
    };

    ParticleStorage particles_;
    CollisionStorage collisions_;
    size_t render_snapshot_index_ = 0;

    std::unique_ptr<klvk::rhi::Graphics> graphics_;
    klvk::rhi::Texture texture_;
    klvk::rhi::Pipeline pipeline_;

    CudaPtr<GridCell> grid_cells_;
    size_t collision_cache_frame_ = 0;

    size_t pending_capacity_ = 0;
    std::vector<VerletObject> pending_objects_;
    std::vector<Vec2f> pending_previous_positions_;
    std::vector<VerletAppearance> pending_appearances_;
    std::vector<std::unique_ptr<Emitter>> emitters_;
    std::uint64_t next_emitter_id_ = 1;

    size_t used_objects_count_ = 0;
};
}  // namespace verlet
