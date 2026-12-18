package simdops

import (
	"fmt"
	"math"
	"sync"

	"github.com/ahmedtd/ml/toolbox/tensor"
)

// GatedDeltaRule computes the gated delta rule.  See toolbox.Accelerator.
// The heads are independent, so they run in parallel.
func (Accelerator) GatedDeltaRule(q, k, v, g, beta, s, y tensor.Tensor) error {
	h, err := hosts([]string{"q", "k", "v", "g", "beta", "y"}, q, k, v, g, beta, y)
	if err != nil {
		return err
	}
	if err := checkDistinct("y", h[5], h[:5]...); err != nil {
		return err
	}
	var states []float32
	if s != nil {
		hs, err := hosts([]string{"s"}, s)
		if err != nil {
			return err
		}
		if err := checkDistinct("s", hs[0], h...); err != nil {
			return err
		}
		states = hs[0].V
	}
	T, Hk, Hv, Dk, Dv, err := tensor.DeltaRuleShapes(q, k, v, g, beta, s, y)
	if err != nil {
		return err
	}
	if Dk > maxDeltaRuleDk {
		return fmt.Errorf("the keys have %d features, more than %d", Dk, maxDeltaRuleDk)
	}
	qv, kv, vv, gv, bv, yv := h[0].V, h[1].V, h[2].V, h[3].V, h[4].V, h[5].V
	var wg sync.WaitGroup
	for hd := range Hv {
		kh := hd / (Hv / Hk)
		wg.Go(func() {
			s := make([]float32, Dk*Dv) // S[i, j] at i*Dv + j
			if states != nil {
				copy(s, states[hd*Dk*Dv:][:Dk*Dv])
				defer copy(states[hd*Dk*Dv:][:Dk*Dv], s)
			}
			for t := range T {
				qt, kt := qv[(t*Hk+kh)*Dk:][:Dk], kv[(t*Hk+kh)*Dk:][:Dk]
				vt, yt := vv[(t*Hv+hd)*Dv:][:Dv], yv[(t*Hv+hd)*Dv:][:Dv]
				decay, b := float32(math.Exp(float64(gv[t*Hv+hd]))), bv[t*Hv+hd]
				for j := range Dv {
					var mem float32
					for i := range Dk {
						s[i*Dv+j] *= decay
						mem += s[i*Dv+j] * kt[i]
					}
					delta := b * (vt[j] - mem)
					var out float32
					for i := range Dk {
						s[i*Dv+j] += kt[i] * delta
						out += s[i*Dv+j] * qt[i]
					}
					yt[j] = out
				}
			}
		})
	}
	wg.Wait()
	return nil
}

// maxDeltaRuleDk is the most key features GatedDeltaRule supports, as
// wgpuops does.
const maxDeltaRuleDk = 128
