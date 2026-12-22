# Patches to other projects

| Folder | Applies to | What it is |
|---|---|---|
| [linux/](linux/) | Linux 7.3.8, `drivers/gpu/drm/amd/display` | Test-only flip-queue prototype. Never booted on the card. See [flip-queue-prototype.md](../measurements/flip-queue-prototype.md). |
| [llama.cpp/](llama.cpp/README.md) | llama.cpp 6d3568e31 | FP8 and BF16 routes for RDNA 4. See [ai-speed.md](../measurements/ai-speed.md). |
| [../bugreports/fixes/](../bugreports/fixes/README.md) | LLVM 9cadeb7db | Suggested fixes for the three compiler bugs in [bugreports/](../bugreports/README.md). |

The repository's MIT licence covers the study's own files. A patch changes another project's code and is offered
under the licence of the files it changes.
