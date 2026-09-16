#pragma once

#include <fmt/chrono.h>

#include <chrono>
#include <edt/math/float_range.hpp>
#include <edt/math/math.hpp>

#include "cuda_util.hpp"
#include "imgui.h"
#include "kernels.hpp"
#include "klvk/application.hpp"
#include "klvk/camera/camera_2d.hpp"
#include "klvk/events/event_manager.hpp"
#include "klvk/events/mouse_events.hpp"
#include "klvk/vulkan/descriptor_sets.hpp"
#include "klvk/vulkan/pipeline_layout.hpp"
#include "klvk/vulkan/texture.hpp"
#include "klvk/vulkan/vulkan.hpp"
#include "klvk/window.hpp"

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

    void Initialize() override;
    void CreateCircleMaskTexture();
    void CreatePipeline();
    void UpdateCamera();
    void OnMouseScroll(const klvk::events::OnMouseScroll& event);
    [[nodiscard]] Vec2f GetMousePositionInWorldCoordinates() const;
    void Tick() override;
    void PostTick() override;
    void AddObject(const VerletObject& object, Vec2f previous_position, const VerletAppearance& appearance)
    {
        if (GetRemainingObjectCapacity() != 0)
        {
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
    // Grows particle storage when needed and returns a device view of the objects.
    std::span<VerletObject> ReserveAndGetDevicePtr(size_t required_size);
    void DrawObjects();

private:
    struct BurstBenchmark;
    std::unique_ptr<BurstBenchmark> burst_benchmark_;
    size_t max_objects_count_ = constants::kMaxObjects;
    std::chrono::steady_clock::time_point fps_interval_start_{};
    size_t fps_interval_frames_ = 0;
    double measured_fps_ = 0.;
    cudaStream_t cuda_stream_{};

    klvk::events::EventSubscription event_subscription_;
    std::unique_ptr<SpawnColorStrategy> spawn_color_strategy_;

    float zoom_power_ = 0.f;
    klvk::Camera2d camera_{};
    klvk::Viewport viewport_{};
    klvk::RenderTransforms2d render_transforms_{};

    std::array<CudaVkBuffer, kFramesInFlight> render_objects_buffers_;
    size_t render_snapshot_index_ = 0;
    CudaVkBuffer appearances_buffer_;

    std::unique_ptr<klvk::Texture> texture_;
    klvk::DescriptorSets descriptor_sets_;
    klvk::PipelineLayout pipeline_layout_;
    vk::UniquePipeline pipeline_;

    CudaPtr<GridCell> grid_cells_;
    CudaPtr<Vec2f> previous_positions_;
    CudaPtr<VerletObject> simulation_objects_;
    CudaPtr<Vec2f> collision_positions_;
    CudaPtr<uint32_t> collision_links_;
    CudaPtr<uint32_t> collision_original_indices_;
    CudaPtr<CollisionCacheMetadata> collision_metadata_;
    CudaPtr<Vec2f> collision_previous_positions_;
    size_t collision_cache_frame_ = 0;

    std::vector<VerletObject> pending_objects_;
    std::vector<Vec2f> pending_previous_positions_;
    std::vector<VerletAppearance> pending_appearances_;
    std::vector<std::unique_ptr<Emitter>> emitters_;

    size_t reserved_objects_count_ = 0;
    size_t used_objects_count_ = 0;
};
}  // namespace verlet
