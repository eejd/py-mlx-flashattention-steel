# Carried changes

- MacPorts MLX 0.32.5 compatibility: extend the verified nanobind ABI mapping to
  MLX 0.32.5 and the `0.32.5+local01` fork, both built with nanobind 3.1.0.
  The local build is explicitly mapped rather than accepting arbitrary local versions.
  Raise both package dependency ceilings in lockstep. Based on the existing
  `local` branch and its 0.32.4 allocator and nanobind compatibility work.
