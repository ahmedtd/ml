# Pure-go ML toolkit

This repository contains a no-CGO ML toolkit, including:
* autograd (toolbox/autograd)
* SIMD acceleration (toolbox/simdops)
* WebGPU acceleration, based on github.com/gogpu/wgpu (toolbox/wgpuops)
* Vulkan acceleration, based on direct bindings (toolbox/vkops).  This is needed in order to access cooperative matrix extensions for higher performance (and may be removed once WebGPU standardizes these extensions, and wgpu supports them).

It started as a pre-AI handwritten framework from following Andrew Ng's Machine Learning course on Coursera, that could eventually run training and inference on MNIST.

I have used Claude Code to extend it with the autograd functionality, and build out a small library of local ML models, including:
* LLMs
  * Gemma 4
  * Qwen 4
  * Qwen 3.5
* Image Diffusers
  * Flux
  * ZImage
  * MOSS
* Text-to-speech
  * Kokoro (external, in github.com/ahmedtd/ml-kokoro)
 
It also contains a basic agent harness (cmd/coxswain), which runs in the terminal
(`coxswain tui`) or a web browser (`coxswain webui`, at http://127.0.0.1:8080/).

The API and repo are *not* (yet) stable:
* I am still adding accelerator operations as I build out local models.
* I am evaluating how best to allow external packages to define new accelerated operations.
* Auxiliary functionality (example models, harness) may eventually move out to their own repositories.
