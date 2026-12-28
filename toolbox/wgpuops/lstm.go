package wgpuops

import (
	"fmt"

	"github.com/ahmedtd/ml/toolbox/tensor"
)

// lstmWGSL runs an LSTM's recurrence over whole sequences: workgroup x takes
// sequences x, x + nwg.x, and so on.  The invocations share the hidden state,
// and each computes every 256th unit of it, keeping those units' cell states
// in private memory.
var lstmWGSL = activationFnsWGSL + fmt.Sprintf(`
struct Params {
    N: u32,
    T: u32,
    H: u32,
    reverse: u32,
}

@group(0) @binding(0) var<storage, read> z: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

const maxH = %du;
const unitsPerInvocation = maxH / 256u;

var<workgroup> h: array<f32, maxH>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lidv: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let lid = lidv.x;
    let H = params.H;
    var c: array<f32, unitsPerInvocation>;
    var next: array<f32, unitsPerInvocation>;
    for (var n = wid.x; n < params.N; n = n + nwg.x) {
        workgroupBarrier();
        for (var u = 0u; u < unitsPerInvocation; u = u + 1u) {
            c[u] = 0.0;
            h[u * 256u + lid] = 0.0;
        }
        for (var s = 0u; s < params.T; s = s + 1u) {
            let t = select(s, params.T - 1u - s, params.reverse != 0u);
            let row = n * params.T + t;
            workgroupBarrier();
            for (var u = 0u; u * 256u + lid < H; u = u + 1u) {
                let j = u * 256u + lid;
                let at = row * 4u * H + j;
                var gates = vec4<f32>(z[at], z[at + H], z[at + 2u * H], z[at + 3u * H]);
                let wi = j * H;
                let wf = (H + j) * H;
                let wg = (2u * H + j) * H;
                let wo = (3u * H + j) * H;
                for (var i = 0u; i < H; i = i + 1u) {
                    gates = gates + h[i] * vec4<f32>(w[wi + i], w[wf + i], w[wg + i], w[wo + i]);
                }
                c[u] = sigmoid(gates.y) * c[u] + sigmoid(gates.x) * stableTanh(gates.z);
                next[u] = sigmoid(gates.w) * stableTanh(c[u]);
            }
            workgroupBarrier();
            for (var u = 0u; u * 256u + lid < H; u = u + 1u) {
                let j = u * 256u + lid;
                h[j] = next[u];
                y[row * H + j] = next[u];
            }
        }
    }
}
`, tensor.MaxLSTMHidden)

// LSTM computes an LSTM layer's recurrence.  See toolbox.Accelerator and
// lstmWGSL.
func (acc *Accelerator) LSTM(z, w, y tensor.Tensor, reverse bool) error {
	bufs, err := acc.buffers([]string{"z", "w", "y"}, z, w, y)
	if err != nil {
		return err
	}
	n, T, H, err := tensor.CheckLSTM(z.Shape(), w.Shape(), y.Shape())
	if err != nil {
		return err
	}
	if n == 0 || T == 0 || H == 0 {
		return nil
	}
	params := []uint32{uint32(n), uint32(T), uint32(H), 0}
	if reverse {
		params[3] = 1
	}
	// One workgroup per sequence, up to a limit: each takes every nth.
	return acc.run(acc.lstm, grid{uint32(min(n, rowKernelMaxWorkgroups)), 1, 1}, bufs, params, false)
}
