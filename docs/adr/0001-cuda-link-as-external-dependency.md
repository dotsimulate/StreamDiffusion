# cuda-link is an external pip dependency, not vendored

Status: accepted

## Context & Decision

StreamDiffusion previously vendored the `cuda-link` CUDA-IPC library into
`src/streamdiffusion/_compat/` as two mirror trees (`cuda_ipc/` Python runtime +
`td_exporter/` TouchDesigner DAT source). Keeping the mirrors in lockstep was a recurring
maintenance trap (the "RE-VENDORING TRAP" documented in `VENDORED_VERSION.txt`: 5
relative-import patches re-applied on every re-vendor) and the dependency seam was
dishonest — `wrapper.py` hard-imported `cuda_link` while `setup.py` never declared it.

We now **depend solely on the pip-installed `cuda-link`** (declared in `setup.py` as a direct
wheel-URL pin — `cuda-link @ https://github.com/forkni/cuda-link/releases/download/v2.3.2/cuda_link-2.3.2-cp311-cp311-win_amd64.whl`
— exposed via the `cuda_ipc` optional extra). The TouchDesigner side consumes the same installed package through
`CUDALinkBootstrap`'s **library mode** (in the pinned cuda-link 2.3.2, a layered resolver: the
Base Folder passed by `StreamDiffusionExt._prepare_cuda_link`, then `<project.folder>`, then
`CUDALINK_LIB_PATH`, then `sys.path` — it injects the matching venv onto TD's `sys.path` and
aliases the 14 bare module names used by TD DATs), so the TD DAT mirror inside the repo is
no longer needed either.

## Considered Options

- **Re-vendor on each release** — rejected: the 5-patch RE-VENDORING TRAP makes every
  upstream update a multi-step, error-prone manual process with no test coverage.
- **Keep mirrors as read-only reference copies** — rejected: they silently diverge from the
  installed version, giving a false sense of documentation accuracy.
- **Depend on pip + library mode (chosen)** — single source of truth; honest dependency
  seam; TD and Python both consume the same binary; upgrade is `pip install -U cuda-link`.

## Consequences

- The load-bearing diffusers monkey-patch (`diffusers_kvo_patch.py`) was relocated from
  `_compat/` to `src/streamdiffusion/_patches/` — it was misfiled there (nothing to do
  with cuda-link). See `_patches/__init__.py` for the import-time side effect.
- IPC is an **optional feature**: `pip install -e .[cuda_ipc]`. The `wrapper.py` imports
  are lazy/in-method so the core package installs and runs without cuda-link.
- The `github.com/forkni/cuda-link` release **must publish the exact wheel asset** the pin names
  or clean installs fail. Current pin in `setup.py`: **`v2.3.2`**'s
  `cuda_link-2.3.2-cp311-cp311-win_amd64.whl` — verified present in the `v2.3.2` release
  (published 2026-11-28) via `gh release view v2.3.2 --repo forkni/cuda-link --json assets`
  before this pin was pushed.
- **Pinned to the wheel URL, not the VCS tag.** An earlier draft of this pin used
  `cuda-link @ git+https://github.com/forkni/cuda-link@v1.12.1`, which looks equivalent but
  isn't: `cuda-link` builds via `scikit_build_core.build` (compiles `_native_waiter.cpp`), so a
  VCS pin makes `pip install` clone the repo and build from source — requiring MSVC on Windows
  — even though a prebuilt wheel is published for the same tag. Pinning straight to the release
  wheel asset makes `pip install .[cuda_ipc]` a pure wheel install, no compiler required. This
  is safe to hard-pin to `cp311-win_amd64` specifically (rather than resolving a wheel per the
  installer's tag-matching logic) because SD's actual Python constraint is **3.11**, not the
  3.10 the README/CI currently document — TouchDesigner embeds cp311, and cuda-link's TD-side
  consumption via `CUDALinkBootstrap` library mode requires the installed package to match TD's
  interpreter. The stale 3.10 references are a separate, pre-existing doc/CI inaccuracy
  (`README.md:91`'s `conda create ... python=3.10`, `README.md:187`'s "demo expects Python
  3.10", and `.github/workflows/release.yml:17`'s `python-version: '3.10'`).
  **Known gap from this hard-pin:** `setup.py:140`'s `python_requires=">=3.10.0"` still nominally
  permits a 3.10 install. The pin's environment marker (`python_version == "3.11"`) makes pip
  skip `cuda-link` there, so on 3.10 `pip install .[cuda_ipc]` succeeds without it and IPC
  fails only at runtime, not at install time. Tightening `python_requires` to `>=3.11.0` is the correct follow-up, but is
  deliberately deferred: `.github/workflows/release.yml` still builds on Python 3.10, so bumping
  `python_requires` here would need a coordinated CI change, not a silent `setup.py` edit.
- **1.10.x history and the CUDA 719 incident (2026-06-10):** cuda-link 1.10.0 introduced
  async-by-default `export()` (no per-frame `cudaStreamSynchronize`) and opt-in
  `CUDALINK_D2H_PIPELINED` for overlapped D2H copy. However, **1.10.0 had a producer-side
  source-buffer lifetime race specific to the TD Sender**: `export_frame()` reads directly
  from TD's cook-scoped TOP texture (`cm.ptr`), which TD recycles the instant the cook
  returns. Under a loaded GPU consumer (e.g. SD's TRT inference), the async IPC-stream memcpy
  queued by 1.10.0 executed *after* TD recycled the source → illegal GPU memory read → sticky
  `cudaErrorLaunchFailure` (719) cascading through the consumer's CUDA context. Root cause
  confirmed by Loop A (`CUDALINK_EXPORT_SYNC=1` eliminated the crash; Hypothesis #2 —
  producer-side async source-buffer lifetime race). Note: `record_source_sync` /
  `_arm_same_stream_ordering` is a *pre-copy ordering* primitive only — it does not guarantee
  the source buffer outlives the queued async read. **Fixed in 1.10.1**: the TD Sender now
  blocks by default (`TDSenderEngine._resolve_export_sync`: unset/`None` → blocking; explicit
  `CUDALINK_EXPORT_SYNC=0` opts back into async for callers with a stable persistent source
  buffer). A second 1.10.1 fix adds `stream_synchronize(ipc_stream)` before teardown in
  `Exporter._do_cleanup` (latent 719 on geometry-change reopen / explicit `close()`). Skip
  1.10.0 entirely — it carries the 719 regression. The 1.10.x new features (D2H pipelining,
  sender stats log) are present in 1.10.1.
- **1.10.2 / 1.10.3 fixes (folded into 1.11.0 venv install):** receiver idle-cook skip,
  import hot-path allocation reduction, non-Windows `Exporter.open()` fix, pipelined-D2H teardown
  drain + stale-frame reprime, TD-sender FPS telemetry fix.
- **1.11.0 opt-in perf features (2026-06-12):** `CUDALINK_TORCH_GPU_WAIT_ADAPTIVE=1` replaces the
  consumer's CPU-side event poll with `cudaStreamWaitEvent` on the torch path — auto-latches only
  when real sleep-blocking is detected (~20% of frames at 30 fps; correctly stays in cpu-spin at
  60 fps). Enabled by default in `td_manager.py` `start_streaming()` via `os.environ.setdefault`.
  `CUDALINK_DOORBELL=1` (Win32 named-event kernel wake) is now persisted by the installer's
  `phase4c_cuda_link_env` (see the 1.12.1 note below) — SD's topology is bidirectional (TD Sender
  and SD Exporter are each a producer on their own IPC leg), and `Importer.open()` in
  `td_manager.py` opens the doorbell speculatively under the default `wait_backend="auto"`
  regardless, so no `wait_for_doorbell()` loop needs to be added to `_streaming_loop` for the
  consumer side to benefit.
- **1.12.0 migration (2026-07-07 pin bump; no consumer API change — all 1.11.0 code works
  unmodified):**
  - **Prebuilt wheels; no MSVC required on install.** Per
    [cuda-link ADR-0013](https://github.com/forkni/cuda-link/blob/v1.12.0/docs/adr/0013-prebuilt-wheel-distribution.md),
    CI now publishes both a native `cp311-cp311-win_amd64` wheel (compiled `_native_waiter`
    accelerator) and a compiler-free `py3-none-any` fallback as GitHub Release assets.
    `scripts/install_td_library.py` (moved from repo-root `install_td_library.py`) resolves a
    wheel **per install target's own Python version**: `--wheel <path>` override → tag-matched
    wheel already in `dist/` → auto-download the matching Release asset → only with the new
    **`--build`** flag, compile locally via `utils\build_wheel.cmd` (dev-only; no longer the
    silent default). Mode 5 (installing into TD's own bundled Python) is now deprecated in the
    installer menu — steer to mode 2 (venv) or mode 4 (system Python), both of which resolve a
    native wheel automatically.
  - **CUDA 13 runtime support**: `CUDARuntimeAPI._load_cuda_runtime()` also probes
    `cudart64_13*.dll` alongside the 12.x candidates. Transparent — no action needed on a
    CUDA 12.x box.
  - **Opt-in native wait backend** (`ImportPolicy.wait_backend`: `"auto"` default | `"python"` |
    `"native"`; env `CUDALINK_WAIT_BACKEND`) replaces the pure-Python spin/sleep poll in
    `Importer._wait_for_slot` with a native `cudaEventQuery` + doorbell-blocking call.
    Consumer/importer-side config — but SD is *also* an importer/consumer, not solely the
    producer/exporter side: `td_manager.py`'s `Importer.open(ImportSpec(...))` calls (input +
    ControlNet channels) pass no policy, so `ImportPolicy.from_env()` applies to the SD process
    too. `CUDALINK_WAIT_BACKEND` is left unset (its `"auto"` default already resolves identically
    to `"native"`), but the doorbell/native fast path it enables is gated by the *producer's*
    `CUDALINK_DOORBELL` — see the 1.12.1 note below for why that must be installer-persisted.
  - **Torn-frame race fix in the native waiter's block phase** (`native_waiter.cpp`): the block
    phase now treats `cudaEventQuery` as the only valid "ready" signal instead of accepting a
    `write_idx` advance as a proxy. Per the cuda-link 1.12.0 release notes this bug was **"not
    reachable via the TD Sender (blocking export since v1.10.1 guarantees the copy is done
    before publish); reachable via the Python `Exporter`'s async default under GPU load."** SD's
    exporter already forces blocking export (see the "force blocking IPC export" fix above), so
    this fix is defense-in-depth on the consumer side, not a gap SD was exposed to.
- **1.12.1 migration (2026-07-12 pin bump; bugfix-only, no consumer API change):** fixes two
  reference-count leaks that only surface on repeated failure/retry paths, not on the happy
  path — **`nvml_observer.py`**: a failed `start()` after `acquire()` used to leave `nvmlInit()`
  unpaired with `nvmlShutdown()`, compounding across retries; and **`TDReceiverEngine
  .initialize_receiver()`**: a raise after the validation guards but before
  `connection_committed` used to leak the locally-opened `shm_handle` on every failed attempt
  and backoff retry. Neither leak is reachable via SD's normal (non-retrying,
  non-NVML-observing) exporter/importer paths; upgrade is precautionary hardening.
  - **Installer `phase4c` now also persists `CUDALINK_DOORBELL=1`** (previously only
    `CUDALINK_LIB_PATH`). The doorbell/native-wait fast path only engages when the *producer* on
    an IPC leg has `CUDALINK_DOORBELL=1` (`exporter.py` only creates the named Win32 event under
    that policy); SD's topology is bidirectional, so TD's Sender is a producer too, and it runs in
    TD's own bundled-Python **process** — a runtime `os.environ.setdefault` (the pattern used for
    `CUDALINK_TORCH_GPU_WAIT_ADAPTIVE`) can't reach a separate process, so this var must be
    persisted via `setx`, same as `CUDALINK_LIB_PATH`. Without it, the doorbell fast path silently
    degrades to poll-sleep on a fresh install — this gap was found via a clean-slate
    reproducibility test (removing `cuda_link` + all cuda-link env vars, then re-running
    `phase4b`/`phase4c` and confirming the vars they declare are sufficient on their own).
    `CUDALINK_WAIT_BACKEND` is intentionally left unset — its default `"auto"` already selects the
    native path.
- **1.12.2 migration (2026-08-11 pin bump; bugfix-only, no consumer API change):** per the
  [cuda-link 1.12.2 release notes](https://github.com/forkni/cuda-link/releases/tag/v1.12.2):
  - Fixes an undersized `cudaPointerAttributes` ctypes binding (`cuda_runtime_types.py`) — CUDA
    13.x's `driver_types.h` grew a `reserved[8]` field the 12.x-era struct didn't account for,
    and the loader probes 13.x cudart candidates before 12.x ones, so a 13.x runtime on the host
    could receive an undersized out-parameter on the per-frame `pointer_get_attributes()` path.
  - Fixes `cudaDevAttrAsyncEngineCount` being mislabeled as attribute index `4` (the real
    `cudaDevAttrMaxBlockDimZ`) in `cuda_ipc_wrapper.py` — per the release notes this was latent,
    with no production caller querying it yet.
  - Fixes the new `check_ipc_capability()` IPC probe (added earlier in this release) hard-failing
    `Exporter.open()` on a CUDA 11.x runtime instead of degrading gracefully — relevant here
    because the release notes call out that TouchDesigner ships `cudart64_110.dll`, which the
    loader also probes.
  - Adds `check_ipc_capability()` itself to the `CudaPort` protocol/adapters, called once from
    `Exporter.open()` before minting an IPC handle; logs an informational note on a driver-support
    gap rather than hard-failing, raising only if the driver reports IPC flatly unsupported.
  - This entry summarizes the published release notes; unlike the 1.10.x–1.12.1 entries above, it
    was not re-verified against SD's own exporter/importer code paths with a live reproduction
    test this pass — worth a follow-up pass if any of these prove reachable in practice.
- **1.13.0 migration (2026-09-27 pin bump; TD-side resolver change, no server-side API change):**
  per the [cuda-link 1.13.0 release notes](https://github.com/forkni/cuda-link/releases/tag/v1.13.0)
  and its ADR-0014 ("project-anchored install resolution"):
  - `CUDALinkBootstrap` is now a layered resolver: `_bootstrap(basefolder)` probes
    `<basefolder>/{cuda_link,StreamDiffusion,src,.}` (venv layout included), then
    `<project.folder>`, then `CUDALINK_LIB_PATH`, then `sys.path`, and activates only an install
    whose on-disk `__version__` **strictly equals** the component's `MIRROR_VERSION` (`1.13.0`).
    A non-matching venv is reported as `failure_kind="mismatch"`; a different `cuda_link`
    already imported into the TD process is `"rival"` (fix: restart TD); no candidate at all is
    `"missing"`. Degraded mode always compiles, so the COMP loads even when the library is absent.
  - `CUDAIPCExtension` reads `failure_kind`/`MIRROR_VERSION` to show cause-specific status text
    and de-duplicates the library-unavailable notice per process.
  - `TDHost` compares the managed node colour with a float32 tolerance instead of exact equality
    (the previous compare re-tinted nodes every cook on some builds).
  - SDTD consequences: the local 255-line `CUDALinkBootstrap` fork in the `Scripts/` mirrors
    (Base-Folder-par walk-up + APPDATA config layer) is retired; the four shmem replicas now
    carry the canonical 1.13.0 `CUDALinkBootstrap`/`CUDAIPCExtension`/`TDHost` byte-for-byte.
    `StreamDiffusionExt._prepare_cuda_link` already passes the Base Folder explicitly, so no
    extension change was needed. Because of the strict version stamp, **the venv's `cuda-link`
    must be 1.13.0 too** (this pin) and TouchDesigner must be restarted once after upgrading so
    the previously loaded 1.12.2 module is dropped. `wrapper.py`, `td_manager.py` and the IPC
    unit tests are unchanged — the `Exporter`/`Importer`/`FrameSpec` API did not move.
- **1.14.0 migration (2026-10-19 pin bump; TD-side fixes, no server-side API change):**
  per the [cuda-link 1.14.0 release notes](https://github.com/forkni/cuda-link/releases/tag/v1.14.0)
  (`CHANGELOG.md` `[1.14.0]`):
  - `TDSender` exports float16 source TOPs as float32 (`cudaMemory(pixelFormat='*32float')`,
    a lossless GPU-side conversion; the shared frame is twice the float16 bytes) instead of
    rejecting them, sets `FLAGS_BGRA` on 8-bit RGBA frames (TD hands them over in B,G,R,A
    order; no producer set the flag before), and drops and re-initializes its exporter when
    `Exporter.open` fails during a resolution or format change instead of raising from the cook
    callback.
  - `TDReceiver` refreshes in place: new IPC handles open before the old ones close, the float16
    staging buffers are rebuilt and the write index resets; a flags-only change counts as a
    format update, and a sender drop reconnects without the up-to-120-frame backoff.
  - The activation barrier holds: `increment`/`decrement`/`bump_skip` write only their own
    fields, `HolderBarrier.acquire` is a no-op while held, and a failed `TDSender.initialize`
    force-releases the barrier instead of pausing the producer until the 5 s stale timeout.
  - The native waiter reports CUDA faults: `cudaEventQuery` is tri-state and a new
    `WaitStatus.CUDA_ERROR` (5) makes the loader raise `RuntimeError`, matching the pure-Python
    wait path, instead of counting the fault as "not ready" until the timeout. `Exporter` also
    clears the error a failed CUDA graph launch latched before falling back to the legacy path.
  - SDTD consequences: the `Exporter`/`ExportPolicy`/`FrameSpec`/`GpuFrame`/`FrameOutcome`
    names `wrapper.py` imports are unchanged, so no server-side code moves. The bootstrap's
    strict version stamp still applies: the TD-side mirrors (`MIRROR_VERSION` `1.14.0`) and the
    venv's wheel (this pin) must match, and TouchDesigner must be restarted once after upgrading
    so the previously loaded 1.13.0 module is dropped.
- **1.14.1 migration (2026-10-24 pin bump; bugfix and input validation, no server-side API change):**
  per the [cuda-link 1.14.1 release notes](https://github.com/forkni/cuda-link/releases/tag/v1.14.1):
  - Stricter inputs: `FrameSpec` rejects a height or width ≤ 0, and `Exporter` accepts only a
    true integer `frame.ptr` (`operator.index`): a float, `str` or `ctypes.c_void_p` raises
    `ValueError` (the last with a "pass .value" hint) instead of being truncated.
  - Consumer hardening: an event handle that cannot be opened raises the new
    `IPCEventOpenError`; after a wait timeout the frame cursor rolls back and later calls give
    the pending frame one non-blocking check, so a stuck producer no longer stalls every
    `get_frame*()` for `timeout_ms`; a reused SHM segment is size-checked first; the
    activation barrier ignores a segment with a foreign magic or version;
    `wait_for_doorbell` honours `doorbell=False`.
  - TD side: the `TDHost` status-tint lifecycle is fixed, the `CUDALINK_TD_PERSIST_STREAM` and
    `CUDALINK_TD_INIT_PACE` env vars and the never-read `TDSenderConfig` fields `init_pace`,
    `persist_stream` and `nvml` are removed, the .tox carries a LICENSE DAT and the sources
    carry SPDX headers.
  - SDTD consequences: none server-side — `wrapper.py` passes `bgra.data_ptr()` (an `int`) and
    positive `FrameSpec` dimensions, and no tracked file in this repo sets the removed config
    (the fields were never read). The strict version stamp still applies: TD-side mirrors
    (`MIRROR_VERSION` `1.14.1`) and this pin must match, and TouchDesigner must be restarted
    once after upgrading so the previously loaded 1.14.0 module is dropped.
- **2.0.0 migration (2026-11-23 pin bump; protocol v0.6, breaking across peers):**
  per the [cuda-link 2.0.0 release notes](https://github.com/forkni/cuda-link/releases/tag/v2.0.0):
  - Protocol v0.6 (per-slot meta: `producer_frame`, `stream_id`, `host_timestamp`). A 1.x peer
    cannot talk to a 2.x peer ("sender uses protocol v0.5"), so the venv wheel, the four TD
    COMPs (`shmem`, `shmem_out`, `shmem_out_cn`, `shmem_in_cn_processed`) and this pin move
    together.
  - `CUDALINK_DOORBELL`, `CUDALINK_USE_GRAPHS` and `CUDALINK_TD_USE_GRAPHS` are removed: the
    doorbell is always on and a value left in the environment has no effect. The installer's
    `phase4c_cuda_link_env` step is removed with it.
  - `CUDALINK_WAIT_SPIN_US` default 200 -> 500 µs (`ImportPolicy.wait_spin_us`).
  - The `.tox` is library mode only: it ships no mirror DATs, so without a matching install
    the COMP cannot fall back to them.
  - SDTD consequences: none server-side. The `Exporter`/`ExportPolicy`/`FrameSpec`/`GpuFrame`/
    `FrameOutcome` names `wrapper.py` uses and the `Importer`/`ImportSpec`/`ImportOutcome`
    names `td_manager.py` uses are unchanged. The strict version stamp still applies
    (`MIRROR_VERSION` `2.0.0`), and TouchDesigner must be restarted once so the loaded 1.14.1
    module is dropped (the operator's one-click CUDA-Link update does this).
- **2.2.0 (2026-11-25 pin bump; no protocol change from 2.0.0):** per the
  [cuda-link 2.1.0 and 2.2.0 release notes](https://github.com/forkni/cuda-link/releases/tag/v2.2.0):
  the `.tox` Sender keeps TD's `CUDAMemory` object until the copy has read it, recovers from a
  latched CUDA error instead of failing each later export, and a second sender on a held name is
  refused (`SenderConflictError`). `Exporter.recover()`, `slot_copy_done()` and `drain()` are new;
  no name SDTD imports changed. The strict version stamp moves with it (`MIRROR_VERSION` `2.2.0`).
- **SDTD uses the 2.2.0 Exporter API (`src/streamdiffusion/_ipc_export.py`):**
  - *Failure recovery.* After `FrameOutcome.FAILED`, the main output and the ControlNet preview
    call `Exporter.recover()` and follow the 2.2.0 `.tox` Sender policy (`ExportRecovery`): `0`
    keeps the exporter; a permanent CUDA error (700, 702, 710, 714-719) closes it and stops
    exporting until `cleanup_cuda_ipc()` (restart TouchDesigner); any other code retries once per
    second, and after 3 failures opens a new exporter, one time for each fault. Before, the
    main output only counted failures (with `debug_mode`), and the preview closed and reopened
    on each failure.
  - *Async source buffers.* Blocking export stays the default (one persistent BGRA buffer per
    exporter). With `CUDALINK_EXPORT_SYNC=0`, `PackRing` keeps one buffer per ring slot (slot =
    `write_idx % num_slots`, as the 2.2.0 Sender does) and rewrites a buffer only after
    `slot_copy_done()` reports its copy complete (else `drain()`). This closes the source-buffer
    lifetime race that made async export unsafe for SDTD. `cleanup_cuda_ipc()` drains before
    `close()`.
- **2.3.1 (2026-11-28 pin bump; no protocol change from 2.0.0):** per the
  [cuda-link 2.3.0 and 2.3.1 release notes](https://github.com/forkni/cuda-link/releases/tag/v2.3.1)
  and cuda-link ADR-0018:
  - *The version stamp is a minimum, not an exact match.* The `.tox` activates any cuda-link
    install of the same major at `MIRROR_VERSION` (`2.3.1`) or newer. Another major, or an older
    install, is still refused. Two projects on different operator versions can now share one
    venv: the older operator no longer reinstalls its own wheel over a newer one. This pin is
    the minimum a fresh install gets, not a ceiling.
  - *Glue floor.* cuda-link declares the lowest `.tox` glue it supports
    (`__td_glue_min__`, `2.0.0`). An operator below it is refused with `glue_too_old`: update the
    operator, never downgrade the wheel. The operator's one-click update makes no offer then.
  - *Routine `.tox` lines print to stdout again* (2.3.1). In 2.3.0 they logged at WARNING, and
    TouchDesigner showed the stderr record as a warning or script error on healthy operators.
  - SDTD consequences: none server-side. No name `wrapper.py`, `_ipc_export.py` or
    `td_manager.py` imports changed.
- **2.3.2 (2026-11-28 pin bump; no protocol change from 2.0.0):** per the
  [cuda-link 2.3.2 release notes](https://github.com/forkni/cuda-link/releases/tag/v2.3.2), only
  `Importer` changed: it connects with a CPU-only torch, and with a CuPy that cannot reach a
  CUDA device. Its torch views and its GPU-side wait use `ImportSpec.device`. The `.tox` glue
  did not change; `MIRROR_VERSION` is `2.3.2`. SDTD consequences: none server-side. The
  backend imports `Importer`, but the backend always has a CUDA torch, so its connect path
  does not change.
- Library mode no longer depends on an environment variable. Since cuda-link 1.13.0 the
  bootstrap resolves the install from the Base Folder the operator passes in (falling back to
  the project folder, then `CUDALINK_LIB_PATH` for legacy setups, then `sys.path`), injects it
  onto `sys.path` and registers the 14 bare-name DAT aliases; without any matching install it
  stays in degraded mode with an actionable `last_error`. `CUDALINK_LIB_PATH` is retired, and
  since 2.0.0 the installer persists no cuda-link variable at all (`CUDALINK_DOORBELL` is
  gone). TouchDesigner must be restarted whenever a *newer* `cuda_link` is installed into a
  venv a running TD process already imported from.
- Do **not** re-suggest re-vendoring in future architecture reviews — this is a deliberate
  reversal of the previous approach, made after confirming that the mirror trees had zero
  runtime consumers in the Python import graph.
