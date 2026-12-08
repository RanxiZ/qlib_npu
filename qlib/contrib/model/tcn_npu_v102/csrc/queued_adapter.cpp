#include <ATen/ATen.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" void launch_pack_weight(void*,void*,void*,int,void*);
extern "C" int launch_v102_k7(void*,void*,void*,void*,void*,int,int,int,int,int,int,void*);

extern "C" int launch_v102_d1(void*,void*,void*,void*,void*,int,int,void*);
extern "C" int launch_v102_wgrad_address(void*,void*,void*,void*,void*,void*,int,int,int,int,void*);

namespace {
std::tuple<at::Tensor,at::Tensor> weights(const at::Tensor& raw)
{
    int channels=raw.size(1);
    TORCH_CHECK(raw.is_contiguous() && raw.scalar_type()==at::kFloat &&
                raw.size(0)==32 && raw.size(2)==7 && (channels==20 || channels==32));
    auto fw=at::empty({32,7,channels},raw.options());
    auto dx=at::empty({channels,7,32},raw.options());
    auto stream=c10_npu::getCurrentNPUStream(raw.device().index()).stream(false);
    at_npu::native::OpCommand::RunOpApiV2("V102WeightLayouts",[raw,fw,dx,channels,stream]() -> int {
        launch_pack_weight(raw.data_ptr(),fw.data_ptr(),dx.data_ptr(),channels,stream);
        return 0;
    });
    return {fw,dx};
}

at::Tensor convolve(const at::Tensor& input,const at::Tensor& w,const c10::optional<at::Tensor>& bias,
                    const c10::optional<at::Tensor>& coords,int64_t dilation,bool backward)
{
    int batches=input.size(0), times=coords ? coords->numel():20;
    int channels=backward?w.size(0):w.size(2);
    int outputChannels=backward?channels:32;
    TORCH_CHECK(input.is_contiguous() && w.is_contiguous() && input.scalar_type()==at::kFloat &&
                w.scalar_type()==at::kFloat && input.size(1)==20 && (backward || bias));
    auto out=times==20?at::empty({batches,outputChannels,20},input.options()):
                       at::zeros({batches,outputChannels,20},input.options());
    auto stream=c10_npu::getCurrentNPUStream(input.device().index()).stream(false);
    at_npu::native::OpCommand::RunOpApiV2("V102Convolve",
        [input,w,bias,coords,out,batches,times,channels,dilation,backward,stream]() -> int {
            return launch_v102_k7(input.data_ptr(),w.data_ptr(),backward?nullptr:bias->data_ptr(),
                                  out.data_ptr(),coords?coords->data_ptr():nullptr,batches,times,
                                  channels,dilation,int(backward),48,stream);
        });
    return out;
}
at::Tensor wgrad(const at::Tensor& x,const at::Tensor& g,const at::Tensor& offset,
                 const at::Tensor& addresses,int64_t dilation)
{
    int channels=x.size(1);
    TORCH_CHECK(x.is_contiguous() && g.is_contiguous() && x.scalar_type()==at::kFloat &&
                g.scalar_type()==at::kFloat && x.size(0)==40001 && g.size(0)==40001 &&
                g.size(1)==32 && (channels==20 || channels==32));
    auto out=at::empty({32,channels,7},x.options());
    auto stream=c10_npu::getCurrentNPUStream(x.device().index()).stream(false);
    if (dilation==1) {
        at_npu::native::OpCommand::RunOpApiV2("V102WeightGradientD1",
            [x,g,offset,addresses,out,channels,stream]() -> int {
                return launch_v102_d1(g.data_ptr(),x.data_ptr(),out.data_ptr(),offset.data_ptr(),
                                      addresses.data_ptr(),channels,256,stream);
            });
    } else {
        auto part=at::empty({28,32,channels,7},x.options());
        at_npu::native::OpCommand::RunOpApiV2("V102WeightGradientDeep",
            [x,g,part,out,offset,addresses,channels,stream]() -> int {
                return launch_v102_wgrad_address(g.data_ptr(),x.data_ptr(),part.data_ptr(),out.data_ptr(),
                                                  offset.data_ptr(),addresses.data_ptr(),channels,28,4,48,stream);
            });
    }
    return out;
}
}

TORCH_LIBRARY(v102_queued,m) {
    m.def("weights(Tensor raw) -> (Tensor, Tensor)");
    m.def("wgrad(Tensor x, Tensor g, Tensor offset, Tensor addresses, int dilation) -> Tensor");
    m.def("convolve(Tensor input, Tensor w, Tensor? bias, Tensor? coords, int dilation, bool backward) -> Tensor");
}
TORCH_LIBRARY_IMPL(v102_queued,PrivateUse1,m) {
    m.impl("weights",weights);
    m.impl("wgrad",wgrad);
    m.impl("convolve",convolve);
}
