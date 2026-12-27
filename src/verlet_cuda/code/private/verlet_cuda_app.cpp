#include "verlet_cuda_app.hpp"

#include <chrono>
#include <fstream>

#include "coloring/spawn_color/spawn_color_strategy_rainbow.hpp"
#include "constants.hpp"
#include "emitters/burst_emitter.hpp"
#include "emitters/radial_emitter.hpp"
#include "imgui.h"
#include "klvk/error_handling.hpp"
#include "klvk/events/event_listener_method.hpp"
#include "klvk/events/event_manager.hpp"
#include "klvk/reflection/matrix_reflect.hpp"  // IWYU pragma: keep
#include "klvk/texture/procedural_texture_generator.hpp"
#include "klvk/vulkan/device_context.hpp"
#include "klvk/vulkan/graphics_pipeline_builder.hpp"

namespace verlet
{
namespace
{
constexpr float kObjectCounterFontScale = 45.f / 13.f;

// The world-to-view matrix as three vec4 columns, matching the push constant block layout.
struct PushConstants
{
    std::array<Vec4f, 3> columns;
};

}  // namespace

struct VerletCudaApp::BurstBenchmark
{
    size_t frame = 0;
    size_t warmup = 120;
    size_t samples = 300;
    std::chrono::steady_clock::time_point start;
    std::ofstream output;
    std::ofstream frame_output;
    std::vector<double> frame_times;
    std::chrono::steady_clock::time_point previous_frame;
};

[[nodiscard]] static constexpr ImVec2 ToImVec(Vec2f v) noexcept
{
    return {v.x(), v.y()};
}

[[nodiscard]] static constexpr Vec2f FromImVec(ImVec2 v) noexcept
{
    return {v.x, v.y};
}

[[nodiscard]] inline auto MeasureTime(auto&& f)
{
    using Clock = std::chrono::high_resolution_clock;
    using Duration = std::chrono::duration<float, std::milli>;
    auto start_time = Clock::now();
    f();
    auto finish_time = Clock::now();
    return std::chrono::duration_cast<Duration>(finish_time - start_time);
}

VerletCudaApp::VerletCudaApp()
{
    event_subscription_ = GetEventManager().AddEventListener(
        klvk::events::EventListenerMethodCallbacks<&VerletCudaApp::OnMouseScroll>::CreatePtr(this));
    spawn_color_strategy_ = std::make_unique<SpawnColorStrategyRainbow>(*this);
}

VerletCudaApp::~VerletCudaApp()
{
    if (cuda_stream_)
    {
        GetDeviceContext().WaitIdleNoexcept();
        cudaStreamSynchronize(cuda_stream_);
        cudaStreamDestroy(cuda_stream_);
    }
}

void VerletCudaApp::Initialize()
{
    klvk::Application::Initialize();

    SetTargetFramerate({60.f});

    SetClearColor({});
    GetWindow().SetSize(1920, 1080);
    GetWindow().SetTitle("Cuda and Vulkan");
    ImGui::GetStyle().FontScaleMain = 2.f;

    CreateCircleMaskTexture();
    CreatePipeline();

    CheckResult(cudaStreamCreate(&cuda_stream_));

    grid_cells_ = MakeCudaArray<GridCell>(constants::kGridNumCells, cuda_stream_);
    CudaMemset(std::span{grid_cells_.get(), constants::kGridNumCells}, 0, cuda_stream_);
    cudaStreamSynchronize(cuda_stream_);

    do  // NOLINT
    {
        zoom_power_ -= 0.1f;
        camera_.zoom = std::max(std::powf(1.1f, zoom_power_), std::numeric_limits<float>::lowest());
    } while (camera_.zoom > 1.f / constants::kWorldRange.Extent().Max());

    if (const auto* application = GetDiagnosticApplicationConfig();
        application && application->contains("burst_benchmark"))
    {
        const auto& config = application->at("burst_benchmark");
        max_objects_count_ = config.at("particles").get<size_t>();
        klvk::ErrorHandling::Ensure(
            max_objects_count_ > 0 && max_objects_count_ <= constants::kMaxObjects,
            "Benchmark population exceeds the configured capacity");
        burst_benchmark_ = std::make_unique<BurstBenchmark>();
        auto& benchmark = *burst_benchmark_;
        benchmark.warmup = config.value("warmup", size_t{120});
        benchmark.samples = config.value("samples", size_t{300});
        klvk::ErrorHandling::Ensure(benchmark.warmup > 0 && benchmark.samples > 0, "Invalid benchmark interval");
        benchmark.output.open(config.at("output").get<std::string>());
        klvk::ErrorHandling::Ensure(benchmark.output.good(), "Cannot open benchmark output");
        benchmark.frame_output.open(config.at("output").get<std::string>() + ".frames.csv");
        klvk::ErrorHandling::Ensure(benchmark.frame_output.good(), "Cannot open frame timing output");
        benchmark.frame_times.reserve(benchmark.samples);
        SetTargetFramerate(std::nullopt);
        BurstEmitter emitter;
        emitter.shuffle_storage = config.value("shuffle_storage", true);
        emitter.packing = config.value("packing", true);
        emitter.speed = config.value("speed", 80.f);
        const auto motion = config.value("motion", std::string{"radial"});
        klvk::ErrorHandling::Ensure(motion == "linear" || motion == "radial", "Invalid burst motion");
        klvk::ErrorHandling::Ensure(
            edt::Math::IsFinite(emitter.speed) && emitter.speed >= 0.f && emitter.speed <= 240.f,
            "Invalid burst speed");
        emitter.motion = motion == "linear" ? BurstMotion::Linear : BurstMotion::Radial;
        emitter.enabled = true;
        emitter.Tick(*this);
        SpawnPendingObjects();
        klvk::ErrorHandling::Ensure(
            used_objects_count_ == max_objects_count_,
            "The entire burst must fit in the world");
        fmt::print(
            "Burst benchmark: {} particles, world {} x {}, shuffle={}, packing={}, warmup={}, samples={}\n",
            used_objects_count_,
            constants::kWorldRange.Extent().x(),
            constants::kWorldRange.Extent().y(),
            emitter.shuffle_storage,
            emitter.packing,
            benchmark.warmup,
            benchmark.samples);
    }
}

void VerletCudaApp::PostTick()
{
    klvk::Application::PostTick();
    if (!burst_benchmark_) return;
    auto& benchmark = *burst_benchmark_;
    ++benchmark.frame;
    if (benchmark.frame > benchmark.warmup && benchmark.frame <= benchmark.warmup + benchmark.samples)
    {
        const auto frame_end = std::chrono::steady_clock::now();
        benchmark.frame_times.push_back(
            std::chrono::duration<double, std::milli>(frame_end - benchmark.previous_frame).count());
        benchmark.previous_frame = frame_end;
    }
    if (benchmark.frame != benchmark.warmup && benchmark.frame != benchmark.warmup + benchmark.samples) return;
    GetDeviceContext().WaitIdle();
    CheckResult(cudaStreamSynchronize(cuda_stream_));
    const auto now = std::chrono::steady_clock::now();
    if (benchmark.frame == benchmark.warmup)
    {
        benchmark.start = now;
        benchmark.previous_frame = now;
        return;
    }
    const auto elapsed = std::chrono::duration<double, std::milli>(now - benchmark.start).count();
    const auto framebuffer_size = GetWindow().GetFramebufferSize();
    benchmark.output << "particles,frames,total_ms,mean_ms,framebuffer_width,framebuffer_height\n"
                     << used_objects_count_ << ',' << benchmark.samples << ',' << elapsed << ','
                     << elapsed / static_cast<double>(benchmark.samples) << ',' << framebuffer_size.x() << ','
                     << framebuffer_size.y() << '\n';
    benchmark.frame_output << "sample,post_tick_ms\n";
    for (size_t sample = 0; sample < benchmark.frame_times.size(); ++sample)
        benchmark.frame_output << sample << ',' << benchmark.frame_times[sample] << '\n';
    benchmark.frame_output.flush();
    klvk::ErrorHandling::Ensure(benchmark.frame_output.good(), "Cannot write frame timing results");
    benchmark.output.flush();
    klvk::ErrorHandling::Ensure(benchmark.output.good(), "Cannot write benchmark results");
}

void VerletCudaApp::CreateCircleMaskTexture()
{
    constexpr auto size = Vec2<size_t>{} + 128;
    const auto pixels = klvk::ProceduralTextureGenerator::CircleMask(size, 2);
    texture_ = klvk::Texture::CreateR8(GetDeviceContext(), size.Cast<uint32_t>(), pixels);
}

void VerletCudaApp::CreatePipeline()
{
    klvk::DeviceContext& context = GetDeviceContext();
    descriptor_sets_ = klvk::DescriptorSets::Builder(context)
                           .Binding(0, vk::DescriptorType::eCombinedImageSampler, vk::ShaderStageFlagBits::eFragment)
                           .Build(1);
    descriptor_sets_.WriteImage(0, 0, texture_->GetView(), texture_->GetSampler());

    {
        const std::array push_constant_ranges{
            vk::PushConstantRange{}.setStageFlags(vk::ShaderStageFlagBits::eVertex).setSize(sizeof(PushConstants))};
        const std::array set_layouts{descriptor_sets_.GetLayoutView()};
        pipeline_layout_ = klvk::PipelineLayout{context, set_layouts, push_constant_ranges};
    }

    pipeline_ = klvk::GraphicsPipelineBuilder(*this)
                    .Layout(pipeline_layout_)
                    .VertexShaderFile(GetShaderDir() / "cuda_verlet/cuda_verlet.vert.slang")
                    .FragmentShaderFile(GetShaderDir() / "cuda_verlet/cuda_verlet.frag.slang")
                    .VertexBinding(0, sizeof(VerletObject), vk::VertexInputRate::eInstance)
                    .VertexBinding(1, sizeof(VerletAppearance), vk::VertexInputRate::eInstance)
                    .VertexAttribute(0, 0, vk::Format::eR32G32Sfloat, offsetof(VerletObject, position))
                    .VertexAttribute(1, 1, vk::Format::eR32G32B32A32Sfloat, offsetof(VerletAppearance, color))
                    .VertexAttribute(2, 1, vk::Format::eR32G32Sfloat, offsetof(VerletAppearance, scale))
                    .AlphaBlend()
                    .Build();
}

std::span<VerletObject> VerletCudaApp::ReserveAndGetDevicePtr(size_t required_size)
{
    if (required_size <= reserved_objects_count_)
    {
        return std::span{simulation_objects_.get(), reserved_objects_count_};
    }

    constexpr size_t kCapacityGrowthStep = 5000;
    const size_t new_capacity = kCapacityGrowthStep * ((required_size + kCapacityGrowthStep) / kCapacityGrowthStep);
    auto new_simulation_objects = MakeCudaArray<VerletObject>(new_capacity, cuda_stream_);
    auto new_previous_positions = MakeCudaArray<Vec2f>(new_capacity, cuda_stream_);
    std::array<CudaVkBuffer, kFramesInFlight> new_buffers;
    for (auto& buffer : new_buffers) buffer = CudaVkBuffer(GetDeviceContext(), sizeof(VerletObject) * new_capacity);
    CudaVkBuffer new_appearances_buffer(GetDeviceContext(), sizeof(VerletAppearance) * new_capacity);
    const std::span<VerletObject> new_device_objects{new_simulation_objects.get(), new_capacity};
    const auto new_device_appearances = new_appearances_buffer.GetDeviceSpan<VerletAppearance>();

    if (used_objects_count_ != 0)
    {
        const std::span<VerletObject> prev_device_objects{simulation_objects_.get(), reserved_objects_count_};
        const auto prev_device_appearances = appearances_buffer_.GetDeviceSpan<VerletAppearance>();
        klvk::ErrorHandling::Ensure(
            prev_device_appearances.size() == reserved_objects_count_,
            "Unexpected size of appearance array. Expected: {}. Actual: {}",
            reserved_objects_count_,
            prev_device_appearances.size());
        CudaMemcpy(
            prev_device_objects.subspan(0, used_objects_count_),
            new_device_objects.subspan(0, used_objects_count_),
            cudaMemcpyDeviceToDevice,
            cuda_stream_);
        CudaMemcpy(
            prev_device_appearances.subspan(0, used_objects_count_),
            new_device_appearances.subspan(0, used_objects_count_),
            cudaMemcpyDeviceToDevice,
            cuda_stream_);
        CudaMemcpy(
            std::span{previous_positions_.get(), used_objects_count_},
            std::span{new_previous_positions.get(), used_objects_count_},
            cudaMemcpyDeviceToDevice,
            cuda_stream_);
        CheckResult(cudaStreamSynchronize(cuda_stream_));
    }

    if (new_capacity >= constants::kCollisionCacheMinObjects)
    {
        collision_previous_positions_ = MakeCudaArray<Vec2f>(new_capacity, cuda_stream_);
        collision_positions_ = MakeCudaArray<Vec2f>(new_capacity, cuda_stream_);
        collision_links_ = MakeCudaArray<uint32_t>(new_capacity, cuda_stream_);
        collision_original_indices_ = MakeCudaArray<uint32_t>(new_capacity, cuda_stream_);
        if (!collision_metadata_) collision_metadata_ = MakeCudaArray<CollisionCacheMetadata>(1, cuda_stream_);
    }

    simulation_objects_ = std::move(new_simulation_objects);
    previous_positions_ = std::move(new_previous_positions);
    render_objects_buffers_ = std::move(new_buffers);
    appearances_buffer_ = std::move(new_appearances_buffer);

    reserved_objects_count_ = new_capacity;
    return new_device_objects;
}

void VerletCudaApp::SpawnPendingObjects()
{
    if (pending_objects_.empty())
    {
        return;
    }

    GetDeviceContext().WaitIdle();
    CheckResult(cudaStreamSynchronize(cuda_stream_));

    if (collision_cache_frame_ != 0)
    {
        const CollisionCache cache{
            collision_positions_.get(),
            collision_links_.get(),
            collision_original_indices_.get(),
            collision_metadata_.get(),
            collision_previous_positions_.get()};
        CheckResult(
            Kernels::RestorePositions(
                cuda_stream_,
                used_objects_count_,
                simulation_objects_.get(),
                previous_positions_.get(),
                cache));
        collision_cache_frame_ = 0;
    }
    const size_t new_count = used_objects_count_ + pending_objects_.size();
    const std::span<VerletObject> device_objects = ReserveAndGetDevicePtr(new_count);
    const auto device_appearances = appearances_buffer_.GetDeviceSpan<VerletAppearance>();
    klvk::ErrorHandling::Ensure(
        device_objects.size() == reserved_objects_count_ && device_appearances.size() == reserved_objects_count_,
        "Unexpected size of device arrays. Expected: {}. Objects: {}. Appearances: {}",
        reserved_objects_count_,
        device_objects.size(),
        device_appearances.size());
    CudaMemcpy(
        std::span{pending_objects_},
        device_objects.subspan(used_objects_count_, pending_objects_.size()),
        cudaMemcpyHostToDevice,
        cuda_stream_);
    CudaMemcpy(
        std::span{pending_appearances_},
        device_appearances.subspan(used_objects_count_, pending_appearances_.size()),
        cudaMemcpyHostToDevice,
        cuda_stream_);

    CudaMemcpy(
        std::span{pending_previous_positions_},
        std::span{previous_positions_.get() + used_objects_count_, pending_previous_positions_.size()},
        cudaMemcpyHostToDevice,
        cuda_stream_);
    CheckResult(cudaStreamSynchronize(cuda_stream_));

    used_objects_count_ = new_count;
    pending_objects_.clear();
    pending_previous_positions_.clear();
    pending_appearances_.clear();
}

void VerletCudaApp::UpdateCamera()
{
    if (!ImGui::GetIO().WantCaptureKeyboard)
    {
        Vec2f offset{};
        if (ImGui::IsKeyDown(ImGuiKey_W)) offset.y() += 1.f;
        if (ImGui::IsKeyDown(ImGuiKey_S)) offset.y() -= 1.f;
        if (ImGui::IsKeyDown(ImGuiKey_D)) offset.x() += 1.f;
        if (ImGui::IsKeyDown(ImGuiKey_A)) offset.x() -= 1.f;

        camera_.eye += GetLastFrameDurationSeconds() * offset / camera_.zoom;
    }

    viewport_.MatchWindowSize(GetWindow().GetSize());
    render_transforms_.Update(camera_, viewport_, klvk::AspectRatioPolicy::ShrinkToFit);
}

void VerletCudaApp::OnMouseScroll(const klvk::events::OnMouseScroll& event)
{
    if (!ImGui::GetIO().WantCaptureMouse)
    {
        zoom_power_ += event.value.y();
        camera_.zoom = std::max(std::powf(1.1f, zoom_power_), std::numeric_limits<float>::lowest());
    }
}

Vec2f VerletCudaApp::GetMousePositionInWorldCoordinates() const
{
    const ImGuiIO& io = ImGui::GetIO();
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    const Vec2f framebuffer_scale{io.DisplayFramebufferScale.x, io.DisplayFramebufferScale.y};
    const Vec2f viewport_position{viewport->Pos.x, viewport->Pos.y};
    Vec2f screen_position = (FromImVec(ImGui::GetMousePos()) - viewport_position) * framebuffer_scale;
    screen_position.y() = GetWindow().GetSize2f().y() - screen_position.y();
    return edt::Math::TransformPos(render_transforms_.screen_to_world, screen_position);
}

void VerletCudaApp::DrawObjects()
{
    if (used_objects_count_ == 0) return;

    const vk::CommandBuffer command_buffer = GetCurrentCommandBuffer();
    const std::array descriptor_sets{descriptor_sets_.Get(0)};
    command_buffer.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline_.get());
    command_buffer
        .bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipeline_layout_.GetHandle(), 0, descriptor_sets, {});

    const std::array vertex_buffers{
        render_objects_buffers_.at(render_snapshot_index_).GetHandle(),
        appearances_buffer_.GetHandle()};
    const std::array<vk::DeviceSize, 2> offsets{0, 0};
    command_buffer.bindVertexBuffers(0, vertex_buffers, offsets);

    // The shader constructs the mat3 from columns.
    PushConstants push_constants{};
    for (size_t column = 0; column != 3; ++column)
    {
        const Vec3f matrix_column = render_transforms_.world_to_view.GetColumn(column);
        push_constants.columns.at(column) = Vec4f{matrix_column.x(), matrix_column.y(), matrix_column.z(), 0.f};
    }
    command_buffer.pushConstants(
        pipeline_layout_.GetHandle(),
        vk::ShaderStageFlagBits::eVertex,
        0,
        sizeof(push_constants),
        &push_constants);

    command_buffer.draw(6, static_cast<uint32_t>(used_objects_count_), 0, 0);
}

void VerletCudaApp::Tick()
{
    klvk::Application::Tick();
    const auto frame_start = std::chrono::steady_clock::now();
    if (fps_interval_start_ == std::chrono::steady_clock::time_point{})
        fps_interval_start_ = frame_start;
    else
    {
        ++fps_interval_frames_;
        const double seconds = std::chrono::duration<double>(frame_start - fps_interval_start_).count();
        if (seconds >= 0.5)
        {
            measured_fps_ = static_cast<double>(fps_interval_frames_) / seconds;
            fps_interval_start_ = frame_start;
            fps_interval_frames_ = 0;
        }
    }
    render_snapshot_index_ = GetFrameInFlightIndex();

    UpdateCamera();

    // Objects queued during the previous tick become visible now. This ran at the end of
    // the tick under OpenGL; it has to happen before the draw is recorded because a
    // reallocation swaps the Vulkan buffer the draw would reference.
    SpawnPendingObjects();

    // Do simulation substeps
    auto sim_time = MeasureTime(
        [&]
        {
            if (used_objects_count_ == 0) return;

            const std::span<VerletObject> device_objects{simulation_objects_.get(), used_objects_count_};

            const bool use_cache = used_objects_count_ >= constants::kCollisionCacheMinObjects;
            const CollisionCache cache{
                collision_positions_.get(),
                collision_links_.get(),
                collision_original_indices_.get(),
                collision_metadata_.get(),
                collision_previous_positions_.get()};
            for (size_t substep = 0; substep != constants::kNumSubSteps; ++substep)
            {
                CheckResult(
                    cudaMemsetAsync(grid_cells_.get(), 255, sizeof(GridCell) * constants::kGridNumCells, cuda_stream_));
                if (substep == 0)
                {
                    CheckResult(
                        Kernels::PopulateGrid(
                            cuda_stream_,
                            grid_cells_.get(),
                            use_cache && collision_cache_frame_ != 0 ? cache.GetObjects() : device_objects.data(),
                            device_objects.size(),
                            use_cache ? &cache.metadata->last_occupied_cell : nullptr),
                        "PopulateGrid launch");
                }
                else
                {
                    CheckResult(
                        Kernels::UpdateAndPopulateGrid(
                            cuda_stream_,
                            grid_cells_.get(),
                            use_cache ? cache.GetObjects() : device_objects.data(),
                            used_objects_count_,
                            use_cache ? cache.previous_positions : previous_positions_.get(),
                            use_cache ? &cache.metadata->last_occupied_cell : nullptr),
                        "Integrate and populate grid");
                }
                if (use_cache && substep == 0 && collision_cache_frame_ == 0)
                    CheckResult(
                        Kernels::CacheGrid(
                            cuda_stream_,
                            grid_cells_.get(),
                            device_objects.data(),
                            previous_positions_.get(),
                            cache),
                        "CacheGrid launch");
                for (size_t offset_y = 0; offset_y != 3; ++offset_y)
                {
                    for (size_t offset_x = 0; offset_x != 3; ++offset_x)
                    {
                        CheckResult(
                            Kernels::SolveCollisions(
                                cuda_stream_,
                                grid_cells_.get(),
                                use_cache ? cache.GetObjects() : device_objects.data(),
                                {offset_x, offset_y},
                                use_cache ? &cache.metadata->last_occupied_cell : nullptr),
                            "SolveCollisions launch at offset ({}, {})",
                            offset_x,
                            offset_y);
                    }
                }
            }
            CheckResult(
                Kernels::UpdatePositions(
                    cuda_stream_,
                    used_objects_count_,
                    use_cache ? cache.GetObjects() : device_objects.data(),
                    use_cache ? cache.previous_positions : previous_positions_.get()),
                "UpdatePositions launch");

            if (use_cache)
            {
                collision_cache_frame_ = (collision_cache_frame_ + 1) % constants::kCollisionCacheFrames;
                CheckResult(
                    Kernels::RestorePositions(
                        cuda_stream_,
                        used_objects_count_,
                        device_objects.data(),
                        collision_cache_frame_ == 0 ? previous_positions_.get() : nullptr,
                        cache),
                    "RestorePositions launch");
            }
            CudaMemcpy(
                device_objects,
                render_objects_buffers_.at(render_snapshot_index_)
                    .GetDeviceSpan<VerletObject>()
                    .first(used_objects_count_),
                cudaMemcpyDeviceToDevice,
                cuda_stream_);
            CheckResult(cudaStreamSynchronize(cuda_stream_));
        });

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    constexpr ImVec2 kDebugWindowSize{640.0f, 840.0f};
    ImGui::SetNextWindowSize(kDebugWindowSize, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowPos(ImVec2{viewport->WorkPos.x + 32.0f, viewport->WorkPos.y + 32.0f}, ImGuiCond_FirstUseEver);

    if (ImGui::Begin("Debug"))
    {
        if (ImGui::CollapsingHeader("Perf"))
        {
            std::string txt = fmt::format("{}", sim_time);
            ImGui::Text("%s", txt.data());  // NOLINT
            if (measured_fps_ > 0.)
                ImGui::Text("Measured FPS: %.1f", measured_fps_);  // NOLINT
            else
                ImGui::TextUnformatted("Measured FPS: sampling");
            ImGui::Text("Clock FPS: %.1f", static_cast<double>(GetFramerate()));  // NOLINT
        }

        if (ImGui::CollapsingHeader("Emitters"))
        {
            ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * 0.58f);
            for (auto& emitter : emitters_)
            {
                emitter->GUI();
            }
            ImGui::PopItemWidth();

            if (ImGui::Button("New Radial"))
            {
                emitters_.push_back(std::make_unique<RadialEmitter>());
            }

            ImGui::SameLine();
            if (ImGui::Button("New Burst")) emitters_.push_back(std::make_unique<BurstEmitter>());

            if (ImGui::Button("Enable All"))
            {
                for (auto& emitter : emitters_)
                {
                    emitter->enabled = true;
                }
            }

            ImGui::SameLine();

            if (ImGui::Button("Disable All"))
            {
                for (auto& emitter : emitters_)
                {
                    emitter->enabled = false;
                }
            }
        }
    }
    ImGui::End();

    // Tick emitters
    {
        auto r = std::ranges::remove(emitters_, true, &Emitter::pending_kill);
        emitters_.erase(r.begin(), r.end());

        // Iterate only through emitters that existed before
        for (const size_t emitter_index : std::views::iota(size_t{0}, emitters_.size()))
        {
            auto& emitter = *emitters_.at(emitter_index);
            emitter.Tick(*this);

            if (emitter.clone_requested)
            {
                emitter.clone_requested = false;
                auto cloned = emitter.Clone();
                cloned->ResetRuntimeState();
                emitters_.push_back(std::move(cloned));
            }
        }
    }

    DrawObjects();

    if (ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !ImGui::GetIO().WantCaptureMouse)
    {
        const auto mouse_position = GetMousePositionInWorldCoordinates();
        AddObject(
            {.position = mouse_position},
            mouse_position,
            {.color = {1, 0, 0, 1}, .scale = Vec2f{} + constants::kObjectRadius});
    }

    {
        const Vec2f window_padding{10, 10};

        ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * kObjectCounterFontScale);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ToImVec(window_padding));

        auto text = fmt::format("Objects count: {}", used_objects_count_);
        char* text_begin = text.data();
        char* text_end = std::next(text_begin, static_cast<int>(text.size()));
        const Vec2f text_size = FromImVec(ImGui::CalcTextSize(text_begin, text_end));
        const Vec2f text_window_size = text_size + 2 * window_padding;
        const ImVec2 counter_margin{32.0f, 32.0f};

        constexpr int flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                              ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings |
                              ImGuiWindowFlags_AlwaysAutoResize;

        ImGui::SetNextWindowPos(
            ImVec2{
                viewport->WorkPos.x + viewport->WorkSize.x - counter_margin.x,
                viewport->WorkPos.y + counter_margin.y,
            },
            ImGuiCond_Always,
            ImVec2{1.0f, 0.0f});
        ImGui::SetNextWindowSize(ToImVec(text_window_size));

        if (ImGui::Begin("Counter", nullptr, flags))
        {
            ImGui::TextUnformatted(text_begin, text_end);  // NOLINT
            ImGui::End();
        }

        ImGui::PopStyleVar(2);
        ImGui::PopFont();
    }
}

}  // namespace verlet
