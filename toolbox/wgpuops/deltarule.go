package wgpuops

import (
	"fmt"

	"github.com/ahmedtd/ml/toolbox/tensor"
)

// deltaRuleColumns is the number of state columns (value features) a
// workgroup of the gated delta rule updates, one per invocation.
const deltaRuleColumns = 64

// deltaRuleWGSL runs the gated delta rule for one value head (workgroup y)
// and deltaRuleColumns of its value features (workgroup x), over all the
// tokens in order. Each invocation keeps its column of the state S (Dk, Dv)
// in private memory, so the columns need no synchronization; only the
// token's key and query are shared. With state, the columns start from the
// states s (Hv, Dk, Dv), and are written back to them at the end; without,
// they start at zero.
func deltaRuleWGSL(state bool) string {
	load, store, binding, params := "s[i] = 0.0;", "", "", 6
	if state {
		load = "s[i] = 0.0;\n        if (j < Dv) {\n            s[i] = states[(h * Dk + i) * Dv + j];\n        }"
		store = `
    if (j < Dv) {
        for (var i = 0u; i < Dk; i = i + 1u) {
            states[(h * Dk + i) * Dv + j] = s[i];
        }
    }`
		binding = "@group(0) @binding(6) var<storage, read_write> states: array<f32>;"
		params = 7
	}
	return fmt.Sprintf(`
struct Params {
    T: u32,
    Hk: u32,
    Hv: u32,
    Dk: u32,
    Dv: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> g: array<f32>;
@group(0) @binding(4) var<storage, read> beta: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
%[3]s
@group(0) @binding(%[4]d) var<uniform> params: Params;

const maxDk = %[1]du;

var<workgroup> kt: array<f32, maxDk>;
var<workgroup> qt: array<f32, maxDk>;

@compute @workgroup_size(%[2]d)
fn main(
    @builtin(local_invocation_id) lidv: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lid = lidv.x;
    let h = wid.y;
    let kh = h / (params.Hv / params.Hk);
    let j = wid.x * %[2]du + lid;
    let Dk = params.Dk;
    let Dv = params.Dv;
    var s: array<f32, maxDk>;
    for (var i = 0u; i < Dk; i = i + 1u) {
        %[5]s
    }
    for (var t = 0u; t < params.T; t = t + 1u) {
        workgroupBarrier();
        for (var i = lid; i < Dk; i = i + %[2]du) {
            kt[i] = k[(t * params.Hk + kh) * Dk + i];
            qt[i] = q[(t * params.Hk + kh) * Dk + i];
        }
        workgroupBarrier();
        if (j < Dv) {
            let decay = exp(g[t * params.Hv + h]);
            var mem = 0.0;
            for (var i = 0u; i < Dk; i = i + 1u) {
                s[i] = s[i] * decay;
                mem = mem + s[i] * kt[i];
            }
            let at = (t * params.Hv + h) * Dv + j;
            let delta = beta[t * params.Hv + h] * (v[at] - mem);
            var out = 0.0;
            for (var i = 0u; i < Dk; i = i + 1u) {
                s[i] = s[i] + kt[i] * delta;
                out = out + s[i] * qt[i];
            }
            y[at] = out;
        }
    }%[6]s
}
`, maxDeltaRuleDk, deltaRuleColumns, binding, params, load, store)
}

// maxDeltaRuleDk is the most key features GatedDeltaRule supports: the size
// of each invocation's column of the state.
const maxDeltaRuleDk = 128

// GatedDeltaRule computes the gated delta rule.  See toolbox.Accelerator.
func (acc *Accelerator) GatedDeltaRule(q, k, v, g, beta, s, y tensor.Tensor) error {
	names, ts, kern := []string{"q", "k", "v", "g", "beta", "y"}, []tensor.Tensor{q, k, v, g, beta, y}, acc.deltaRule
	if s != nil {
		names, ts, kern = append(names, "s"), append(ts, s), acc.deltaRuleState
	}
	bufs, err := acc.buffers(names, ts...)
	if err != nil {
		return err
	}
	T, Hk, Hv, Dk, Dv, err := tensor.DeltaRuleShapes(q, k, v, g, beta, s, y)
	if err != nil {
		return err
	}
	if Dk > maxDeltaRuleDk {
		return fmt.Errorf("the keys have %d features, more than %d", Dk, maxDeltaRuleDk)
	}
	if T == 0 || Dv == 0 {
		return nil
	}
	params := []uint32{uint32(T), uint32(Hk), uint32(Hv), uint32(Dk), uint32(Dv)}
	return acc.run(kern, grid{uint32(ceilDiv(Dv, deltaRuleColumns)), uint32(Hv), 1}, bufs, params, false)
}
