#include "verlet_cuda_app.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <kiki/ui.hpp>
#include <string_view>
#include <utility>

#include "burst_settings.hpp"
#include "coloring/spawn_color/spawn_color_strategy_rainbow.hpp"
#include "constants.hpp"
#include "emitters/burst_emitter.hpp"
#include "emitters/radial_emitter.hpp"
#include "klvk/error_handling.hpp"
#include "klvk/reflection/matrix_reflect.hpp"  // IWYU pragma: keep
#include "klvk/rhi/vulkan.hpp"
#include "klvk/texture/procedural_texture_generator.hpp"
#include "klvk/vulkan/device_context.hpp"
#include "particle_capacity.hpp"

namespace verlet
{
namespace
{
constexpr Vec2f kDebugPosition{32.f, 32.f};
constexpr Vec2f kDebugSize{640.f, 840.f};

// The world-to-view matrix as three vec4 columns, matching the push constant block layout.
struct PushConstants
{
    std::array<Vec4f, 3> columns;
};

}  // namespace

struct VerletCudaApp::BurstBenchmark
{
    size_t frame = 0;
    size_t warmup;
    size_t samples;
    std::chrono::steady_clock::time_point start;
    std::ofstream output;
    std::ofstream frame_output;
    std::vector<double> frame_times;
    std::chrono::steady_clock::time_point previous_frame;
};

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
    spawn_color_strategy_ = std::make_unique<SpawnColorStrategyRainbow>(*this);
}

VerletCudaApp::~VerletCudaApp()
{
    if (cuda_stream_)
    {
        Vulkan().GetDeviceContext().WaitIdleNoexcept();
        CheckCleanup(cudaStreamSynchronize(cuda_stream_), "Drain CUDA stream");
        CheckCleanup(cudaStreamDestroy(cuda_stream_), "Destroy CUDA stream");
    }
}

klvk::rhi::Requirements VerletCudaApp::GetGraphicsRequirements() const
{
    klvk::rhi::Requirements required;
    required.backend = klvk::rhi::Backend::Vulkan;
    required[klvk::rhi::Feature::CudaInterop] = true;
    return required;
}

bool VerletCudaApp::AcceptVulkanAdapter(const klvk::rhi::DeviceCapabilities& adapter) const
{
    if (FindCudaDevice(adapter)) return true;
    fmt::print(stderr, "Skipping Vulkan adapter '{}'. No CUDA-visible device has the same UUID.\n", adapter.name);
    return false;
}

void VerletCudaApp::Initialize()
{
    klvk::Application::Initialize();

    const auto cuda_device = FindCudaDevice(GetCapabilities());
    klvk::ErrorHandling::Ensure(cuda_device.has_value(), "The Vulkan adapter is not visible to CUDA");
    CheckResult(cudaSetDevice(*cuda_device), "Selecting the CUDA adapter matching the Vulkan device");
    graphics_ = std::make_unique<klvk::rhi::Graphics>(*this);

    SetTargetFramerate({60.f});

    SetClearColor({});
    GetWindow().SetSize(1920, 1080);
    GetWindow().SetTitle("Cuda and Vulkan");
    GetUi().SetScale(2.f);

    CreateCircleMaskTexture();
    CreatePipeline();

    CheckResult(cudaStreamCreate(&cuda_stream_));

    grid_cells_ = MakeCudaArray<GridCell>(constants::kGridNumCells, cuda_stream_);
    CudaMemset(std::span{grid_cells_.get(), constants::kGridNumCells}, 0, cuda_stream_);
    CheckResult(cudaStreamSynchronize(cuda_stream_), "Initialise collision grid");

    do  // NOLINT
    {
        zoom_power_ -= 0.1f;
        camera_.zoom = std::max(std::powf(1.1f, zoom_power_), std::numeric_limits<float>::lowest());
    } while (camera_.zoom > 1.f / constants::kWorldRange.Extent().Max());

    if (const auto* application = GetRunApplicationConfig(); application && application->contains("burst_benchmark"))
    {
        const auto settings = ParseBurstSettings(application->at("burst_benchmark"));
        max_objects_count_ = settings.particles;
        burst_benchmark_ = std::make_unique<BurstBenchmark>();
        auto& benchmark = *burst_benchmark_;
        benchmark.warmup = settings.warmup;
        benchmark.samples = settings.samples;
        benchmark.frame_times.reserve(settings.samples);
        SetTargetFramerate(std::nullopt);
        BurstEmitter emitter;
        emitter.shuffle_storage = settings.shuffle_storage;
        emitter.packing = settings.packing;
        emitter.speed = settings.speed;
        emitter.motion = settings.motion;
        emitter.enabled = true;
        emitter.Tick(*this);
        SpawnPendingObjects();
        klvk::ErrorHandling::Ensure(
            used_objects_count_ == max_objects_count_,
            "The entire burst must fit in the world");
        benchmark.output.open(settings.output);
        klvk::ErrorHandling::Ensure(benchmark.output.good(), "Cannot open benchmark output");
        benchmark.frame_output.open(settings.output + ".frames.csv");
        klvk::ErrorHandling::Ensure(benchmark.frame_output.good(), "Cannot open frame timing output");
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
    Vulkan().GetDeviceContext().WaitIdle();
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
    texture_ = graphics_->CreateR8(size.Cast<uint32_t>(), pixels);
}

void VerletCudaApp::CreatePipeline()
{
    using klvk::rhi::VertexFormat;
    pipeline_ = graphics_->CreatePipeline({
        .vertex = GetShaderDir() / "cuda_verlet/cuda_verlet.vert.slang",
        .fragment = GetShaderDir() / "cuda_verlet/cuda_verlet.frag.slang",
        .bindings = {{0, sizeof(VerletObject), true}, {1, sizeof(VerletAppearance), true}},
        .attributes =
            {{0, 0, VertexFormat::Float2, offsetof(VerletObject, position)},
             {1, 1, VertexFormat::Float4, offsetof(VerletAppearance, color)},
             {2, 1, VertexFormat::Float2, offsetof(VerletAppearance, scale)}},
        .textures = 1,
        .constant_bytes = sizeof(PushConstants),
        .blend = klvk::rhi::Blend::Straight,
    });
}

void VerletCudaApp::ReservePendingObjects(size_t additional)
{
    klvk::ErrorHandling::Ensure(additional <= GetRemainingObjectCapacity(), "Particle capacity exceeded");
    const auto required = pending_objects_.size() + additional;
    if (required <= pending_capacity_) return;
    const auto capacity = NextCapacity(pending_capacity_, required, max_objects_count_ - used_objects_count_);
    pending_previous_positions_.reserve(capacity);
    pending_appearances_.reserve(capacity);
    pending_objects_.reserve(capacity);
    pending_capacity_ = capacity;
}

void VerletCudaApp::ParticleStorage::Allocate(size_t count, cudaStream_t stream, klvk::DeviceContext& device)
{
    for (auto& buffer : snapshots) buffer = CudaVkBuffer(device, sizeof(VerletObject) * count);
    appearances = CudaVkBuffer(device, sizeof(VerletAppearance) * count);
    objects = MakeCudaArray<VerletObject>(count, stream);
    previous_positions = MakeCudaArray<Vec2f>(count, stream);
    capacity = count;
}

void VerletCudaApp::CollisionStorage::Allocate(size_t count, cudaStream_t stream)
{
    positions = MakeCudaArray<Vec2f>(count, stream);
    previous_positions = MakeCudaArray<Vec2f>(count, stream);
    links = MakeCudaArray<uint32_t>(count, stream);
    original_indices = MakeCudaArray<uint32_t>(count, stream);
    metadata = MakeCudaArray<CollisionCacheMetadata>(1, stream);
}

void VerletCudaApp::SpawnPendingObjects()
{
    if (pending_objects_.empty()) return;
    const auto count = used_objects_count_ + pending_objects_.size();
    const auto plan = PlanReservation(particles_.capacity, count, max_objects_count_, bool(collisions_.metadata));
    const bool grow = plan.capacity != particles_.capacity;
    auto& device = Vulkan().GetDeviceContext();
    device.WaitIdle();
    CheckResult(cudaStreamSynchronize(cuda_stream_));

    ParticleStorage replacement;
    CollisionStorage new_cache;
    auto& target = grow ? replacement : particles_;
    try
    {
        if (grow) replacement.Allocate(plan.capacity, cuda_stream_, device);
        if (plan.allocate_cache) new_cache.Allocate(plan.capacity, cuda_stream_);

        const std::span objects{target.objects.get(), target.capacity};
        const std::span previous{target.previous_positions.get(), target.capacity};
        const auto appearances = target.appearances.GetDeviceSpan<VerletAppearance>();
        if (collision_cache_frame_ != 0)
        {
            CheckResult(
                Kernels::RestorePositions(
                    cuda_stream_,
                    used_objects_count_,
                    objects.data(),
                    previous.data(),
                    collisions_.View()),
                "Restore cached particles before spawning");
        }
        else if (grow && used_objects_count_)
        {
            CudaMemcpy(
                std::span{particles_.objects.get(), used_objects_count_},
                objects.first(used_objects_count_),
                cudaMemcpyDeviceToDevice,
                cuda_stream_);
            CudaMemcpy(
                std::span{particles_.previous_positions.get(), used_objects_count_},
                previous.first(used_objects_count_),
                cudaMemcpyDeviceToDevice,
                cuda_stream_);
        }
        if (grow && used_objects_count_)
            CudaMemcpy(
                particles_.appearances.GetDeviceSpan<VerletAppearance>().first(used_objects_count_),
                appearances.first(used_objects_count_),
                cudaMemcpyDeviceToDevice,
                cuda_stream_);

        auto append = [&](auto& pending, auto destination)
        {
            CudaMemcpy(
                std::span{pending},
                destination.subspan(used_objects_count_, pending.size()),
                cudaMemcpyHostToDevice,
                cuda_stream_);
        };
        append(pending_objects_, objects);
        append(pending_previous_positions_, previous);
        append(pending_appearances_, appearances);
        CheckResult(cudaStreamSynchronize(cuda_stream_), "Upload pending particles");
    }
    catch (...)
    {
        // The queued copies may still reference the temporary CUDA and Vulkan buffers.
        CheckCleanup(cudaStreamSynchronize(cuda_stream_), "Drain cancelled particle upload");
        throw;
    }

    if (grow) particles_ = std::move(replacement);
    if (plan.allocate_cache) collisions_ = std::move(new_cache);
    collision_cache_frame_ = 0;
    used_objects_count_ = count;
    pending_objects_.clear();
    pending_previous_positions_.clear();
    pending_appearances_.clear();
}

void VerletCudaApp::UpdateCamera()
{
    auto& ui = GetUi();
    if (!ui.WantsMouse() && ui.Scroll().y() != 0.f)
    {
        zoom_power_ += ui.Scroll().y();
        camera_.zoom = std::max(std::powf(1.1f, zoom_power_), std::numeric_limits<float>::lowest());
    }
    if (!ui.WantsKeyboard())
    {
        Vec2f offset{};
        if (GetWindow().IsKeyPressed(klvk::Key::W)) offset.y() += 1.f;
        if (GetWindow().IsKeyPressed(klvk::Key::S)) offset.y() -= 1.f;
        if (GetWindow().IsKeyPressed(klvk::Key::D)) offset.x() += 1.f;
        if (GetWindow().IsKeyPressed(klvk::Key::A)) offset.x() -= 1.f;

        camera_.eye += GetLastFrameDurationSeconds() * offset / camera_.zoom;
    }

    viewport_.MatchWindowSize(GetWindow().GetSize());
    render_transforms_.Update(camera_, viewport_, klvk::AspectRatioPolicy::ShrinkToFit);
}

Vec2f VerletCudaApp::GetMousePositionInWorldCoordinates() const
{
    Vec2f screen_position = GetWindow().GetCursorPos();
    screen_position.y() = GetWindow().GetSize2f().y() - screen_position.y();
    return edt::Math::TransformPos(render_transforms_.screen_to_world, screen_position);
}

void VerletCudaApp::DrawObjects()
{
    if (used_objects_count_ == 0) return;

    graphics_->SetPipeline(pipeline_);
    graphics_->SetTexture(0, texture_);
    particles_.snapshots.at(render_snapshot_index_).Bind(*graphics_, 0);
    particles_.appearances.Bind(*graphics_, 1);

    // The shader constructs the mat3 from columns.
    PushConstants push_constants{};
    for (size_t column = 0; column != 3; ++column)
    {
        const Vec3f matrix_column = render_transforms_.world_to_view.GetColumn(column);
        push_constants.columns.at(column) = Vec4f{matrix_column.x(), matrix_column.y(), matrix_column.z(), 0.f};
    }
    graphics_->SetConstants(std::as_bytes(std::span{&push_constants, 1}));
    graphics_->Draw(6, static_cast<uint32_t>(used_objects_count_));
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

            const std::span<VerletObject> device_objects{particles_.objects.get(), used_objects_count_};

            const bool use_cache = used_objects_count_ >= constants::kCollisionCacheMinObjects;
            const auto cache = collisions_.View();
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
                            use_cache ? cache.previous_positions : particles_.previous_positions.get(),
                            use_cache ? &cache.metadata->last_occupied_cell : nullptr),
                        "Integrate and populate grid");
                }
                if (use_cache && substep == 0 && collision_cache_frame_ == 0)
                    CheckResult(
                        Kernels::CacheGrid(
                            cuda_stream_,
                            grid_cells_.get(),
                            device_objects.data(),
                            particles_.previous_positions.get(),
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
                    use_cache ? cache.previous_positions : particles_.previous_positions.get()),
                "UpdatePositions launch");

            if (use_cache)
            {
                collision_cache_frame_ = (collision_cache_frame_ + 1) % constants::kCollisionCacheFrames;
                CheckResult(
                    Kernels::RestorePositions(
                        cuda_stream_,
                        used_objects_count_,
                        device_objects.data(),
                        collision_cache_frame_ == 0 ? particles_.previous_positions.get() : nullptr,
                        cache),
                    "RestorePositions launch");
            }
            CudaMemcpy(
                device_objects,
                particles_.snapshots.at(render_snapshot_index_)
                    .GetDeviceSpan<VerletObject>()
                    .first(used_objects_count_),
                cudaMemcpyDeviceToDevice,
                cuda_stream_);
            CheckResult(cudaStreamSynchronize(cuda_stream_));
        });

    auto& ui = GetUi();
    fmt::memory_buffer buffer;
    auto format = [&]<typename... Args>(fmt::format_string<Args...> pattern, Args&&... args) -> std::string_view
    {
        buffer.clear();
        fmt::format_to(std::back_inserter(buffer), pattern, std::forward<Args>(args)...);
        return {buffer.data(), buffer.size()};
    };
    if (ui.BeginWindow("Debug", {.position = kDebugPosition, .size = kDebugSize}))
    {
        if (ui.Header("Perf"))
        {
            ui.Text(format("{}", sim_time));
            if (measured_fps_ > 0.)
                ui.Text(format("Measured FPS: {:.1f}", measured_fps_));
            else
                ui.Text("Measured FPS: sampling");
            ui.Text(format("Clock FPS: {:.1f}", GetFramerate()));
        }
        if (ui.Header("Emitters"))
        {
            for (auto& emitter : emitters_)
            {
                if (!emitter->ui_id) emitter->ui_id = next_emitter_id_++;
                ui.PushId(emitter->ui_id);
                emitter->GUI(ui);
                ui.PopId();
            }

            if (ui.Button("New Radial")) emitters_.push_back(std::make_unique<RadialEmitter>());
            ui.SameLine();
            if (ui.Button("New Burst")) emitters_.push_back(std::make_unique<BurstEmitter>());

            if (ui.Button("Enable All"))
            {
                for (auto& emitter : emitters_) emitter->enabled = true;
            }
            ui.SameLine();
            if (ui.Button("Disable All"))
            {
                for (auto& emitter : emitters_) emitter->enabled = false;
            }
        }
        if (ui.Header("Spawn colour")) spawn_color_strategy_->DrawGUI(ui);
    }
    ui.EndWindow();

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

    if (ui.MouseClicked(kiki::ButtonId::Left) && !ui.WantsMouse())
    {
        const auto mouse_position = GetMousePositionInWorldCoordinates();
        AddObject(
            {.position = mouse_position},
            mouse_position,
            {.color = {1, 0, 0, 1}, .scale = Vec2f{} + constants::kObjectRadius});
    }

    const float available = ui.Size().x() - kDebugSize.x() - 3.f * kDebugPosition.x() - 24.f * ui.Scale();
    const float max_width = ui.Measure(format("Objects count: {}", GetMaxObjectsCount())).x();
    const float counter_scale = std::clamp(std::floor(available / std::max(max_width, 1.f) * 4.f) / 4.f, 1.f, 2.75f);
    ui.PushFontScale(counter_scale);
    const auto text = format("Objects count: {}", used_objects_count_);
    const Vec2f size{ui.Measure(text).x() + 24.f * ui.Scale(), ui.LineHeight() + 12.f * ui.Scale()};
    if (ui.BeginWindow(
            "Counter",
            {.position = {std::max(0.f, ui.Size().x() - size.x() - 32.f), 32.f},
             .size = size,
             .fixed = true,
             .title = false,
             .save = false}))
    {
        ui.Text(text);
    }
    ui.EndWindow();
    ui.PopFontScale();
}

}  // namespace verlet
