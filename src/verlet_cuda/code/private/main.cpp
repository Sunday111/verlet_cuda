#include "klvk/error_handling.hpp"
#include "verlet_cuda_app.hpp"

void Main(int argc, char** argv)
{
    verlet::VerletCudaApp app;
    app.RunWithArguments(argc, argv, klvk::VideoEncodingDevice::Gpu);
}

int main(int argc, char** argv)
{
    return klvk::ErrorHandling::InvokeAndCatchAll(Main, argc, argv);
}
