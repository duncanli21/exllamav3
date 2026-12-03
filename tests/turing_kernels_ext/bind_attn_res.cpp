// Test build of the attention-residual kernels alone (tests/test_turing_decode_kernels.py): the same sources as
// the extension, bound under their own module so that they run next to the installed extension's kernels
#include <torch/extension.h>
#include "../../exllamav3/exllamav3_ext/attn_res.cuh"

// head_clip_gr / row_proj_gr record graph sites; the test never passes a graph
void Graph::record_param(void*, int, int, int) {}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("attn_res_mix", &attn_res_mix);
    m.def("attn_res_mix2", &attn_res_mix2, py::arg("x"), py::arg("src_slots0"), py::arg("queries0"), py::arg("out0"),
          py::arg("src_slots1"), py::arg("queries1"), py::arg("out1"), py::arg("mix_eps"), py::arg("rms0") = py::none(),
          py::arg("rms1") = py::none(), py::arg("rms_eps") = 0.0f);
    m.def("attn_res_gate", &attn_res_gate, py::arg("a"), py::arg("m"), py::arg("down"), py::arg("forget"), py::arg("gain"),
          py::arg("norm_w"), py::arg("out"), py::arg("gate_eps"), py::arg("norm_eps"), py::arg("dvec") = py::none(),
          py::arg("blend") = py::none(), py::arg("rms_a") = py::none(), py::arg("rms_m") = py::none());
    m.def("attn_res_gate_splits", &attn_res_gate_splits);
}
