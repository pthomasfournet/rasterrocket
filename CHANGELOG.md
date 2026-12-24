# Changelog

All notable changes to this project will be documented in this file.

## [2.6.1] - 2026-12-24

### Bug Fixes

- Direct3D 12 submissions on WARP run one at a time in the process
- Entries name the session's page on a page tree whose counts mislead
- Bound the parsed operators of a Type 3 glyph and of a tiling-pattern cell

### Documentation

- The sampler and gray reducer changes, with their measurements
- Transparency groups on the GPU page device
- Transparency groups on the Direct3D 12 page device, as run
- A page larger than one band is offered to the GPU page device
- Blend modes on the GPU page device
- Blend modes on the Direct3D 12 page device, as run
- The PDF pass-through print route, as run on an emulated IPP printer

### Features

- The per-page debug line of a GPU page gives its stage times
- Transparency group records in the page command stream
- The page raster's host model composites transparency groups as the CPU does
- The page raster composites transparency groups on the device
- Transparency group forms are recorded for the device page
- Blend modes and the page group in the page command stream and its host model
- The page raster blends on the device
- Pages painted under blend modes render on the GPU page device
- The PrintSchema ticket of a print job
- Choose between the GDI and PDF routes of a Windows print job
- A Windows print job as a PDF passed through to an IPP queue
- --print passes a PDF through to IPP queues on Windows

### Other

- Compile the kernels with slangc 2026.24.2
- Rust 1.101 is the minimum toolchain

### Performance

- A NEON kernel converts RGB rows to gray on aarch64
- The sampler's vertical blend walks its rows as flat samples
- The sampler's horizontal blend reads pairs of source columns

### Refactor

- The transparency group's region clamp is a function of its parameters

### Testing

- A structure decline is stale when none of its streams fails
- Assert_identical names its two renders as what they are
- The D3D12 floor-division probe holds on a WARP that miscompiles float to int64
- Grouped pages render on the GPU page device identically, and refused groups name their reason

## [2.6.0] - 2026-12-24

### Bug Fixes

- Name a D3D12 selector's adapter without creating a device
- A halftone region with one pattern decodes no bitplanes
- Decide the colour space as libjpeg-turbo does
- Mark-base searches and Khmer coeng reordering
- Honour fallback positioning feature selection
- Align exact-fit Arabic stretch tiles at signed scales
- Reset cross-stream kern pairs and flag their chains
- Feature masks, AAT ranges and tracking, fallback marks, Hangul
- Indic initial matras and vowel-constraint dotted circles
- Keep GPOS positioning flags consistent
- Simple kerx kerning alongside GPOS, no zero attachments
- Centre short-word stch tiles, cap the repeat count
- USE symbol clusters, spaces and ZWNJ word boundaries
- Default ignorables no longer bypass vowel constraints
- AAT final feature event, non-monotone cluster flag ranges
- Round scaled glyph extents outward on both axes
- Port HarfBuzz's four shaping fixes after 15.2.0
- An empty buffer is not shaped
- Charge only non-advancing AAT state-machine transitions
- Legacy Arabic nominal mappings for default variation sequences
- Feature masks after a failure, AAT feature-range ends
- Charge non-advancing AAT contextual and ligature actions
- Joiner runs and Egyptian openers matched in the grammars
- Accept a space before a variation setting's value
- Zero appended positions, retire a failed separate output
- Honour AAT table counts, resume kerx after skipped glyphs
- Subsampled chroma is up-sampled as libjpeg's fancy up-sampling
- The vendored check counts only commits the review does not reach
- Language tags read up to 255 bytes
- Stale DICT operands kept out of the CFF FontMatrix
- CFF charset lookups stop at the glyph count
- Extension lookups of mixed subtable types are malformed
- Bound Charmap::codes, unknown avar versions, variation sizes
- CINDEX and MINDEX depths checked against the stack
- DELTAP and DELTAC skip invalid operands
- Super-rounding computed in 64 bits
- MSIRP sets a twilight point's original position
- SHZ shifts every point but the phantom ones
- The obsolete AA instruction pops its operand
- Charge the links of cursive attachment chains
- A required GPOS kern replaces the legacy table
- Three Unicode 18 Arabic modifier marks
- The default shaper is recognised in every build
- Metadata limits, any APP14 transform, clearer refusals
- A component takes its quantization table at its first scan
- Damaged sequential scans are decoded as libjpeg does
- A failed allocation of a frame's buffers is an error
- Strict mode reaches the bit-plane decoder
- Packets of codestreams of 256 components and more
- Precinct positions computed directly, without overflow
- Signed palette indices are read without the level shift
- SYCC and YCCK chroma of a precision other than the luma's
- No overflow converting 31-bit CIELab components
- Component transform, wavelet and marker flags follow each tile
- Decoded samples are clamped to the range of their precision
- No overflow on a full row of 2^32 - 1 columns
- Read an aggregate's symbol IDs as fixed-length codes
- A refinement region beyond i32::MAX lies outside the page
- Form nesting is bounded per page, across pattern cells
- A page's content is executed as it is read
- The CID-keyed Type 1 reader bounds its subroutine entries and its CIDs
- The bodies of parsed stream objects are kept within a budget
- A stroke is the same in a band, a tile and the whole page
- Round caps and joins are flattened to the device tolerance
- A lossy image decodes to the same samples at every SIMD level
- The colour converter is pinned to one release
- A backslash before an ordinary character keeps the character
- Unpack_mono_row checks its buffers in release builds
- --deskew accepts a gray output profile; PDF_RASTER_BACKEND=vaapi is refused without VA-API
- GPU set-up retries failures, sizes the CUDA cache, skips VA-API under auto
- The disk image cache keeps to its budget across sessions
- NPP deskew fills its own stream context
- CUDA kernels are compiled without --use_fast_math
- The CUDA image cache waits for an upload from borrowed memory
- A lost Vulkan device keeps the Vulkan loader loaded
- ICC profiles are parsed from the tags the conversions read
- A page re-rendered after a device refusal shares its tint budget
- The driver calls of the NPP stream context are declared with it
- A dictionary value written as an indirect reference reads as its referent
- The page iterators own their arguments
- JPEG-compressed TIFF chunks are decoded with the local JPEG fork
- Derived values are held under a byte budget, and equal ICC profiles compile once
- The document font store holds fonts under a byte budget
- A DCTDecode image honours /DecodeParms /ColorTransform
- A gray ICC profile's device-to-PCS table converts its colours
- The sRGB working space uses one matrix in both directions
- A transfer function maps a shading's or pattern's colours, not the pixels it leaves uncovered
- Page-group and overprint detection inherit each resource category as the renderer does
- The rendering intents used inside tiling-pattern cells count as the page's
- Under overprint a tiling cell keeps overprint unless a knocking-out paint reaches a pixel
- An RGB profile with two equal tone curves converts each channel through its own
- Finished diagnostics carry the abort reason; set-up calls refuse to follow execution
- The nvJPEG2000 declarations are asserted against the header
- A CUDA context left unusable by a driver error is latched lost
- Take the wider of an image and its mask for the PPI hint
- Build the SIMD tiers' x86-only state only on x86-64
- State the invariant of every unsafe block in the CUDA, nvJPEG, NPP and VA-API modules
- Leave an intent whose table a source profile lacks uncompensated
- Compensate perceptual ICC colours into the v4 working space and detect blacks per intent
- Vulkan backends share one instance and open and close one at a time
- A PDF writer refuses a CMYK ICC profile
- A PDF page side is finite and at most 1 000 000 points
- A banded JPEG page reserves its samples once, fallibly
- The over-long PDF message names no printing
- A print document that cannot be completed is reported in the failure's own words
- Every --pdf failure message names the output
- The help of --pdf names everything refused with it
- A CMYK output profile under --pdf is refused for what the PDF holds
- --pdf refuses an output with no file name
- Bound the name-tree walk by a work budget
- Number outline pages as the session numbers them
- A /Dest that resolves to null falls back to the action
- Drop language tags from UTF-16BE text strings
- A failed page stops the higher pages of its window
- Refuse an unusable dpi and a raised token before writing
- Licence texts for mimalloc 3.7.3 and blake2s_simd 1.0.5
- GpuCtx::init_on uses its ordinal in a build without NVCC
- The CUDA failure messages are tested without the driver library
- The device blit and the device page tests name the gray canvas
- The Unix-only replaceable-file test imports its function itself

### Chores

- Review upstream through f9e95c6a3
- Ship the Unicode data licence notice
- Review upstream through d8a240822
- Review upstream through cf0a9e077
- Review upstream through cf0a9e077
- Review upstream through d7d15267d
- Review upstream through d07c56c6
- Review upstream through b2a41ae0e
- Review upstream through 715b154b4
- Review upstream through 715b154b4
- Review upstream through 1cdd04065
- The d3d12 backend holds clippy::undocumented_unsafe_blocks
- Wording the spelling check accepts
- Release v2.6.0

### Documentation

- Direct3D 12 start-up is level with Vulkan's
- Record the upstream review through 0.16.2
- Plan video capture (HDMI / DisplayPort) as a page input
- The vendored forks' upstream review of 2026-12-23
- Examples keep their pages, and stale claims are corrected
- The page iterators' signatures carry + use<>
- The documented git dependency pins a release tag
- Colour-managed output is outside the cross-build byte identity
- The page GPU benchmark on the RTX 5070, Vulkan and CUDA
- Vulkan's page-raster spread on the RTX 5070 is the card's idle clocks
- The packed rows' 2080 page suite runs in parallel
- Which runs leave a --pdf temporary file, and that it is safe to delete
- Outline titles drop the language tags of a UTF-16BE string
- The image PDF output (outline, information, JPEG pages, pdf_to_image_pdf, --pdf)
- Prep v2.6.0 release notes

### Features

- **breaking** Report which page budget a render exceeded as a value
- **breaking** Say which of its five outcomes refused an encrypted document
- Evaluate every ICCBased source conversion first-party
- Evaluate output-profile conversions first-party
- Evaluate soft proofs and table group spaces first-party
- The CUDA device is chosen by PDF_RASTER_CUDA_DEVICE
- Draw layered scans as their text layers alone (--text-layers-only)
- An advisory reviewed for a fork no longer fails the weekly check
- PageBuffer renders 16-bit gray into a caller buffer, deskewed or not
- Decode at 1/2, 1/4 or 1/8 of the frame's size
- --draft-jpeg decodes a JPEG drawn at a fraction of its size at that size
- **breaking** Pixels and BandBitmap are non_exhaustive
- Render device pages past the binding limit or memory in bands
- Offer a page larger than one band to the GPU page device
- Render device pages on CUDA
- Run the page GPU benchmark on CUDA
- Document information in the PDF writer, and byte-identical output as a promise
- A document outline in the PDF writer
- JPEG page images and an explicit page size in the PDF writer
- Read a document's outline (RasterSession::outline)
- A document's outline as the entries of an image PDF (outline_entries)
- One call from a PDF to an image-only PDF (pdf_to_image_pdf)
- --pdf writes the pages as one PDF of page images

### Other

- Take the semver-compatible updates
- A seven-day dependency cooldown, and Cargo's unused-dependency lint clean
- Clean under Rust 1.101's clippy
- Actions/checkout v7, actions/cache v6
- Take the updates of 2026-12-23
- Rars 0.13.4, with a stand-in for its chrono dependency
- Mimalloc 3.7.3
- A test step that runs no test fails
- The input-profile and soft-proof suites run against transicc
- Weekly fuzzing keeps its corpus and seeds the JBIG2 and CCITT targets
- The instruction-count job fails on a failed render; bench tests run
- The tag is pushed only after CI passes on the release commit
- The weekly fork check fails on an advisory, not on upstream churn
- The AV1 decoder's assembly kernels are opt-in
- The font forks' test data comes from crates.io
- Pin-project-lite moves off a yanked release
- Comic-archive input is the comic feature, on by default
- A default build targets the architecture's baseline, not the host CPU
- The vendored forks declare their upstream's minimum toolchain
- Compile and lint the Linux GPU features; run Vulkan on lavapipe
- Release binaries carry the third-party notices
- Time the 300 dpi gray output path stage by stage
- Nvcc's warnings are passed on as cargo warnings
- Take only cudarc's driver and nvrtc bindings
- Format the vector-tier test module's lint expectation
- Debug builds optimise the image decoder forks
- Merge branch 'audit-1126-hostile-input'

The dependency updates and fork reviews of 2026-12-23 meet the branch in
the JPEG fork (reduced-size block sizing with quantization tables taken at
a component's first scan), the JPEG 2000 fork (samples clamped to their
precision at the shared SIMD level) and the converter pin (moxcms =0.9.3).

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
- The release build installs no assembler
- Tempfile 3.10 is the floor, the first release with Builder::permissions
- Merge branch 'image-pdf'

### Performance

- Create one D3D12 device per adapter the choice needs
- The 4x4 IDCT uses the NEON transform on aarch64
- AC refinement folds the whole block to test for zeros
- Inline first-match paths, batch skip budget charges
- Chained format 3 coverage cache, short-run buffer setup
- Faster simple and legacy kern pair searches
- Inline glyph matching, pass rule entries to the skipper
- Binary-search user feature ranges on monotone clusters
- Charge skipped glyphs 1/32 of a work unit
- Read the arithmetic-coded data ahead and compare once per MPS
- Decode generic regions from word windows
- Decode refinement regions from word windows
- Mask only the outer words when combining bitmaps
- Each page is its own thread-pool job
- A matrix/TRC profile's black point is computed from its tags
- Store an opaque image row the clip admits whole as sampled
- Read a 1:1 image row straight from the decoded samples
- Composite an antialiased glyph a row at a time
- Stream long fills only while the canvases overflow the cache
- Reduce RGB to gray with an AVX2 kernel on every build
- Score a deskew angle by runs of equal-offset columns
- Find a packed row's colour changes 64 pixels at a time
- Pack bilevel rows from the sign bits of eight pixels
- Filter PNG rows Up or None when their neighbours predict them
- Train the PGO profile on PNG output too
- Copy a non-isolated group's backdrop only when it is read
- Reduce transparent runs of a soft mask and a page group at once
- Composite constant-alpha spans without a shape through the aa pipe
- Read dictionaries from the object cache without copying them
- Find a stream's end by substring search
- Inflate an image into the length its dictionary gives
- Undo the PNG predictor in place
- Read a stream's undecoded bytes in place
- Build annotation appearance resources once per page
- Walk a coverage row's cells without per-cell tests
- Build a glyph's composite colour vectors once
- Divide by 255 with one multiply in the AVX-512 composite
- Decide an antialiased fill's paint once
- Reuse the coverage rasteriser's vectors across fills
- Keep curve subdivision storage per thread
- Index the MQ tables without bounds checks
- Reconstruct coefficients without branches
- The CUDA context loads each PTX module once
- The CUDA blit's page buffer is lent from a pool on the context
- Render_channel renders pages ahead of its consumer
- Unpack sub-byte image samples a byte at a time
- Composite a masked image a row at a time
- Narrow the clip rectangle to the pixels a path clip passes
- Skip the samples a mask hides and store 1-bit stencil rows
- Deflate PNG output at level 2
- A simple font's fallback glyphs sit in a 256-entry table
- NvJPEG2000 decodes into one interleaved buffer
- Image resampling, sampling and ICC matrix conversion at AVX2 width
- Look a glyph up for its advance only when the code has no width
- Type 4 integer operands without a trunc call, roll without a division
- One render thread per physical core by default
- Keep the 8-bit output's vector operations inline
- No closures on the 8-bit conversion's vector path
- The page raster writes packed rows
- Size the wavelet buffers once
- Line-based inverse wavelet transform
- The 9-7 filter scales band rows as it copies them
- Dequantize code blocks at the CPU's SIMD width
- Sixteen-lane wavelet lifting at the AVX-512 level
- Eleven-bit Huffman lookahead
- Fewer copies in the TIFF and JPEG writers
- Whole-row kernels for solid gray paints
- Gray output renders on a gray canvas
- A whole-image JPEG page is coded from the bitmap's rows

### Refactor

- Remove unused public items of the colour and raster crates
- Hold a renderer's paint target as one value
- Hold a renderer's stream context as one value
- Carry a page's shared state between its renderers whole
- Name every RasterOptions field where the session is built
- CUDA driver calls of the decoders and deskew go through cudarc
- Return a typed cause from the image decoders
- Make the SIMD kernels that need only CPU features safe
- Group a renderer's GPU devices and fold child counts
- Remove the unused stroke-adjust mode
- Pass a fill's geometry as one FillShape
- Split the parsed arguments from the resolved configuration
- Take path arguments as PathBuf and OsString
- Name a canvas's samples once
- The decoder reclaim guard is a std DropGuard
- Restore the page band override with std::mem::DropGuard
- The text-string decoder moves to the parser crate
- A JPEG page's state holds its validated size
- One check that an existing output can be replaced
- Name the spool's page destination for the spool, not for printing

### Testing

- Malformed streams and unusual channel layouts
- The retained-memory test reads Ahem from tests/fixtures/fonts
- Restore the gray-table ICC tests beside the shared-profile ones
- SIMD tier tests show their skips; CI fails a skip on a CPU with the tier
- Every nvJPEG2000 structure decline fails on the device
- Media annotations in their full structure are reported
- A darkest colorant lighter than L* 50 is no black point
- Size the D3D12 view-limit pages for packed rows
- The full PDF, a tagged file's numbering, bilevel JPEG pages
- The PDF modules' unit tests share one gray bitmap helper
- --pdf page sizes under --rotate, --crop and --split-spreads, the outline of split spreads, outputs that cannot be written

## [2.5.0] - 2026-11-20

### Bug Fixes

- The NPP rotation's border follows the CPU's edge rule
- A failed PageBuffer render keeps its canvas
- Tiling cells overprint the channels painted at each pixel
- A failed nvcc or slangc reports its stdout as well as its stderr
- The shared CUDA driver bindings compile only with gpu-deskew or nvjpeg2k
- Initialise the CUDA runtime once, retrying a transient code 35
- NvJPEG2000 declines the irreversible 9-7 wavelet at 8 bits too
- An attached nvJPEG2000 decoder declines draws the CPU decodes reduced
- Find slangc in the Vulkan SDK, so the Vulkan feature builds on Windows
- The Vulkan feature passes clippy off Linux
- Comic page-selection and pool failures no longer read as a malformed archive
- --progress and --timings report comic pages too
- A refinement correction bit past a marker is a counted fill bit
- One AVX-512 gate with an opt-out; the colour kernel is an unsafe fn
- One session-wide wait for a GPU page device to open, cancellable
- Choose GPU page devices by a recent mean of their page rasters
- A DeviceHold opens the session's own GPU page device once
- Out of device memory is a page-sized failure, not a lost device
- Warn before the unbounded join of a device still opening; one allocation per pick
- One stated 16-bit NPP bound that covers the measured one; one copy of the NPP output
- Checked size arithmetic in the page raster's bounds
- A bilevel image whose bytes cannot be allocated stays bilevel and names that cause
- Image caches charge a bilevel image its bits and its byte expansion
- A bilevel stencil under /Decode [1 0] complements its two values
- Bitmap clears reset the painted-channels plane and conversions keep it
- The pattern memo charges a cell its painted-channels plane
- Refuse output-profile conflicts once, before any page renders
- Assert that no group or soft-mask canvas is swapped in when a renderer gives up its storage
- Replayed two-sided copies start each copy on a sheet of its own
- Windows --print refuses --output-profile and --depth 16
- An interrupted Windows print job is aborted and its file removed
- Every merged DEVMODE of a Windows job is checked
- Readers of a spilled PdfPage read by position
- A printer name that is not valid UTF-16 is logged
- A failed CUDA runtime initialisation is retried by a later call
- NvJPEG2000 declines a reduced draw before it decodes
- Windows prints reshaped pages unscaled-up and centres on the sheet
- Stretched Windows print bands overlap and are clipped
- Os_bench failure-path tests, diagnostics count, deskew flag conflicts
- Os_bench process rows: marker-guarded output dirs, explicit spill dir, shared RAM path, parser tests
- Os_bench summarize: rerun.tsv precedence, threads-aware file cost, narrow f64 cast, tests, docs
- Os_bench summarize: one S-version per directory, matched by group and row
- Os_bench.sh: dedicated tmpfs RAM root, THP and RUSTFLAGS checks, signal flag
- Os_bench.sh: CARGO_BUILD_RUSTFLAGS guard, HOME rewrite guard, header wrap
- Os_bench.ps1: normal-priority task, waiter end states, redaction
- Os_bench.ps1: refuse a launch over a running task, redact the machine name
- Layout helpers check their domain, and tests share the unpad walk
- Invariant violations report the sizes they compare
- Pad bytes of device buffers are zero on every backend; the cache charges the padded slab
- Floor_div divides precisely, bounds its correction and reports a fault through a status word
- Floor_div rejects a wrapped quotient; one source for its step count
- A kernel fault retires the GPU page device
- A wrapped floor_div product has its own fault code
- One predicate decides whether a page carries the status buffer
- The ICC conversion checks its width's pixel bound before staging
- A page device stays in service on DeviceLimit and OutOfMemory
- A D3D12 adapter index naming WARP is refused
- D3D12 pages keep their resources until their own fence completes
- A D3D12 page whose own fence cannot be waited on is stranded
- WARP's listed index selects it, so device indices round-trip as selectors
- The device copy's bandwidth counts the device page bytes
- ICC CLUT conversions above one dispatch convert in runs
- GPU-page refusal names Direct3D 12 on Windows only
- A lost recorder refuses pages before staging; drop leaks under doubt
- Debug-layer validation errors fail the page that raised them
- The injected validation-error test runs alone
- Decode a partial final row under a PNG predictor
- A partial final predictor row logs at debug
- A moveto after a lone moveto replaces its point
- Type 4 functions nest without a depth cap
- Report shadings whose function yields no colour
- Log a shading's real cause once, with its page
- Report scripts on parent form fields
- A gpu-deskew build opens ForceCuda sessions
- An nvjpeg2k build opens ForceCuda sessions too
- Count a banded page as declined by the GPU pages
- Count device-limit declines apart from failures
- NvJPEG2000 declines the codestreams it fails on
- An nvJPEG2000 decode failure warns once per kind
- A run cancelled by a job never reports that job
- Bound --forcenum to 1..=10 digits
- An interrupted run removes its RAM output
- Spill RAM output when its file system fills
- A late interrupt never prints a job it claimed to abort
- Free Vulkan allocator memory before the device is destroyed
- Bind the addressed range of Vulkan ICC and blit buffers
- Uncharge the host-tier entry an insert displaces
- Keep the Vulkan pipeline cache per device, replaced by rename
- Retire a Vulkan device whose work cannot be confirmed complete
- A closed one-point subpath survives curve flattening
- Cap the flatness tolerance at one device pixel
- Load faces larger than 65 535 pixels per em
- Cut segments at the fixed-point limits instead of clamping
- A segment after closepath starts at the closed subpath's start
- End a stream body without terminator at the next object
- Bound the object-stream cache and cache failed opens
- Find object-stream members by a map when the index is wrong
- Skip a leading <~ in ASCII85Decode data
- Read a malformed number token by its well-formed prefix
- Render_channel never blocks a rayon worker
- A CPU-only page keeps the thread's GPU decoders
- A panicking GPU page device opening settles as failed
- Device page counts agree with their per-device breakdown
- One GPU backend per device, however it is named
- Keep the hairline walk's column arithmetic in range
- Saturate the clip rectangle's last column and row

### Chores

- Allow DXC's -Fo and PowerShell's -ccontains; spell out a column header
- Allow JPEG 2000's Psot
- Parked D3D12 review minors
- Release v2.5.0

### Documentation

- Point the pinning example at v2.4.1 and name v2.4.0 where README said after v2.3.0
- GPU pages on several devices, and whether recording keeps them busy
- CUDA on Windows, built and tested on the RTX 2080 SUPER
- Vulkan on Windows, built and tested on the RTX 2080 SUPER
- Printing on Windows through GDI and --print-file
- Vulkan on the Intel UHD 630 under Windows, tested
- The renderer packs PageBitmap rows into a bilevel image
- State the AAT class-count bound without naming another shaper
- Describe has_omissions, the comic CLI fixes, the zune-jpeg fixes and the GPU-pages and deskew fixes
- Gray+alpha PageBuffer entry, alpha-keeping gray conversions, profile checks, bilevel memory accounting
- The Windows printing follow-ups in README, ROADMAP and the platform guide
- The Linux/Windows benchmark harness, and its RAM-disk row deferred
- Lead with what rasterrocket does, not with the libraries it does not use
- Describe the CLI and release notes on their own terms in README, CLI README and Cargo metadata
- State rrocket's own flag and CMYK behaviour without naming other tools
- Describe shipped behaviour and history without naming other tools outside measurements
- Drop a competitor name from a deferred-items note
- State the deskew design's own goals instead of a comparison that was never measured
- An OpenGL compute backend, as a nice-to-have
- GPU pages store whole-word pixels
- Intra-doc links resolve under every feature set
- The GPU outline raster reports an inexact division as a kernel fault
- The 8-bit storage entry carries the Unreleased marker; the removal test clears set features
- The word layout's API changes and its UHD 630 page limits
- Drop the 'any host' DXIL claim from the d3d12 feature note and the gate date from the UHD 630 text
- The word layout's parity and timing on the RTX 5070 and RTX 2080 SUPER
- The device-init module and page scheduler paths in the architecture notes
- The Direct3D 12 backend
- The Direct3D 12 notes name only what was measured
- Delete the stale in-repo wiki copies and link the GitHub wiki
- README opening, unreleased notes, hardware rows and competitor-name sweep
- Crate READMEs, bench README, getting-started and platform guides match the current backends and test hardware
- Cli-reference covers d3d12 refusals, env rows, --max-archive-mib; drops scratch paths and engine names
- Roadmap live sections match the code; competitor names reworded outside benchmarks; wiki links repointed
- Api-reference covers ForceD3d12 GPU pages, DeviceHold and the review's corrections
- Architecture covers the Direct3D 12 backend and PageDevice
- Architecture's GPU page queue and concurrency model match the multi-device queue
- Architecture covers soft proofing, working spaces, group spaces, the PCS and the paint trace
- Architecture's counts, SIMD tiers, feature graph, paths and tested hardware match the code
- Roadmap keeps names in measured comparisons and repairs the reworded sentences
- Roadmap bench commands run as written; hardware and history lines match the record
- README opening states the formats once; v1.5.0 headlines name what was added; measured RMSE names its reference
- --gpu-pages, platform and getting-started pages say which adapter ran which API
- Architecture names the third page-raster build, the lp fax route and the run_page clause's verb; api-reference's Auto opens nothing at start-up
- Roadmap dates cross-string shaping to v2.2.0 and fitting to v2.4.0
- Roadmap's D3D12 start-up figures follow the recorded medians (0.355 s against 0.189 s)
- Cli-reference's --gpu-devices covers Direct3D 12 adapters
- README's font-rasteriser note states the result; roadmap drops an unmeasured tool reference
- Help text describes behaviour without naming other tools
- The D3D12 debug layer has run on WARP and the RTX 5070
- The d3d12-warp CI job is no longer open; it ran green
- Drop duplicated parser hardening entries from ROADMAP
- README's unreleased notes cover everything since v2.4.1
- ROADMAP current status matches the last fixes
- References, getting started and platform guides follow master
- Architecture covers the last backend, parser and path changes
- Crate READMEs, help text and crate docs follow master
- Prep v2.5.0 release notes
- V2.5.0 notes state render_channel's memory per open channel
- README opens with the project banner
- Refresh the v2.5.0 changelog

### Features

- Count where GPU-page sessions sent each page
- Gray and alpha pages over a transparent backdrop
- GPU pages wait for the device instead of falling to the CPU
- GPU pages on several Vulkan devices (--gpu-devices)
- Build the CUDA features on Windows
- A lost Vulkan device names its likely cause, a GPU timeout on Windows
- A PdfPage reads back its image and reports its size
- --print on Windows through GDI, with --print-file
- PageDiagnostics::has_omissions
- PageBuffer::render_gray_alpha_into; gray conversions keep alpha; one gray+alpha page builder
- Os_bench, in-memory render rows for the cross-OS comparison
- Os_bench child-process rows: start-up, disk, RAM, GPU back ends
- Os_bench summarize: noise flags, env whitelist, cross-OS table
- D3D12 adapter selection and device creation
- D3D12 buffers, recorder and root signatures behind GpuBackend
- Icc_clut on D3D12, byte-identical to the CPU at 8 and 16 bits
- Blit_image and the image cache on D3D12
- The page raster on D3D12
- BackendPolicy::ForceD3d12 with ICC conversion on D3D12
- Image blits and the device image cache in D3D12 sessions
- GPU pages and --gpu-devices on D3D12 adapters
- --backend d3d12
- Page_gpu_bench times D3D12 pages
- The header survey reports packet and marker structures

### Other

- The Windows print-test step fails with cargo, not with grep
- Compile every kernel to hashed DXIL with pinned slangc and DXC, checking registers against reflection
- One kernel list for the build and the DXIL tests; registers run from 0 per class
- The status buffer's word count is a build define of the kernels
- The DXIL tools' install hint names the host it was made for
- D3D12 tests on pinned WARP on windows-latest
- The D3D12 lib tests run on the pinned WARP
- D3D12 page and ICC parity on WARP
- The D3D12 job lints, builds the CLI and installs the debug layer
- Name the device-page backend condition with a device_pages cfg

### Performance

- AVX2 tier for the opaque RGB8 AA span composite
- AVX2 + FMA tier for the bilinear row rotation
- Render comic pages on the thread pool
- SIMD rounding in decode_u8's fused 8-bit outputs
- Skip AAT subtables without completer glyphs (upstream #612)
- The page raster keeps three buffer sets, not one
- A GPU page takes the device where it expects the shortest wait
- Return the page bitmap and expand it by table (upstream #1783)
- Keep CCITT and JBIG2 images as bits and reduce them from the bits
- Refill in AC refinement only for a correction bit (upstream 2be3e47d)
- AVX-512 tier for the IDCT, YCbCr to RGB and up-sampling
- The border pass keeps a row's four spans on the stack
- Record painted channels in the composite pass instead of re-rendering the span
- AVX2 span composite builds its colour vectors by shuffle
- Evaluate a function-based shading only where it is read
- Unpad device pixels a word at a time

### Refactor

- One ordered, bounded pool driver and render pool for comic and print
- One block constant and one tier test helper for the composite tiers
- One join16 for the fused paths' 16-sample staging; no_std builds clean
- One GatherGeometry for the AVX2 and AVX-512 row kernels
- One interleave_alpha/push_with_alpha helper for RGBA and gray+alpha rows
- ImageColour::convert ends in one budget-spend epilogue
- Group the PixelFormat gray+alpha variants with the gray ones
- One helper returns a failed renderer's storage to the page buffer
- One run_tool helper for the build script's tools
- A Dc guard owns each printer context
- Device-selection failures carry their kind
- Os_bench uses PageDiagnostics::has_omissions, no wrappers
- Icc_clut reads and writes whole words, one layout for every backend
- Blit_image reads its source as words; blit sources are padded to whole words
- The Vulkan zero-tail upload takes its buffer by shared borrow
- The page raster stores whole-word pixels; read-back repacks rows
- Vulkan no longer requires 8-bit storage or 8-bit integers
- The page raster is a sealed PageDevice trait; Vulkan implements it
- The GPU page scheduler and renderer are generic over PageDevice
- The Vulkan image blit is generic over the cache backend
- BackendError moves into backend/error.rs
- One cache impl and one held page run for Vulkan and D3D12
- Split config.rs into policy, session and tests

### Testing

- Vulkan tests skip an ineligible iGPU and take a Windows absolute path
- A comic run reports progress and names no archive for an empty selection
- Well-formed degraded-font fixture, has_omissions over every field
- Os_bench read_dir S-version check on disk
- Os_bench.sh, the Linux driver of the cross-OS benchmark
- Os_bench.ps1 and the done-flag waiter for the Windows side
- Blit parity runs with the source's pad bytes zero and 0xFF
- Page read-back tests share one stride check
- The page's storage-range check is asked for the word-sized page
- Vulkan's kernel shapes match the D3D12 register tables
- The blit parity cases and their CPU reference run on any backend
- The blit parity cases tell the x and y axes apart
- Floor_div sweep on D3D12
- The generic page tests run through one wrapper per backend
- Three library tests follow the behaviour they pin
- The GPU-page refusal names d3d12 only on Windows builds
- Record the corpus evidence for judging tiles, not RMSE
- The Vulkan lost-device test takes the backend's own error
- A lost-device test on one device; two-device tests honour REQUIRE
- A cached image on a recorded GPU page matches the CPU
- Seed fuzz_parse with the parser's amplification cases
- Scale the parser's decode limits to instrumented builds

## [2.4.1] - 2026-11-17

### Bug Fixes

- A hairline's row crossings stay within its end columns

### Chores

- Release v2.4.1

### Documentation

- Prep v2.4.1 release notes

## [2.4.0] - 2026-11-17

### Bug Fixes

- Trace a Type 3 string's text state before it is shown
- Don't prefetch JPEGs that every draw reduces
- Render on disk, and decrypt pdfium's encrypted documents
- Deskew rotation honours the backend policy
- The ink-reproducing solve no longer stalls beside a bound
- The blit records a write event on its destination page
- Every kernel takes the buffers it writes by &mut
- Uploads, zero fills and device copies take their target by &mut
- Deskew only pages with a confident angle
- Record the resolution in PNG and JPEG; 1-bit PNG for --mono
- Gray profiles under absolute colorimetry keep the media white
- Bound the vertex colour conversion of mesh shadings
- A W/W* clip takes effect after the paint that ends its path
- Key a colour-key /Mask on its first 2·n entries
- Compensate to a CMYK profile's perceptual-black round trip
- A failed GPU rotation under --backend cuda is an error
- Skip a form nested past the depth bound instead of aborting the page
- Un-premultiply a /SMaskInData 2 codestream against its /Matte
- Build the image decode context under the nvjpeg2k feature
- Refuse a JPX codestream that holds no data for a tile
- A Type 3 font without /FontMatrix maps glyph space unscaled
- Read a run of leading signs in a number as its last sign
- Accept a version-less %PDF header; end a dictionary at the next object
- Count the pages a page tree holds, not its root's /Count
- Find a stream's end by keyword when its /Length is wrong
- Take an endobj-anchored endstream after any byte
- Draw the border of a Link annotation without an appearance
- Show at most /MaxLen characters of a text field value
- Subdivide a patch until it is its corner quadrilateral
- Resolve and log a face name once under concurrent pages
- The working-space messages' line breaks, and test the CLI refusals
- Convert 8-bit ICC, Lab and CMYK images at 16 bits on 16-bit canvases
- Decline the GPU Huffman decode for a draw at half size or less
- Resume Phase 2 after error-point left inputs; 1024-bit subsequences
- An Indexed image over a space of ink paints its palette's ink
- Evaluate a CMYK separation at each node's exact PCS value
- A spot colorant adds no ink where its tint is zero
- Decide the nvJPEG2000 decline before building the decoder, and report it
- Judge a JPEG 2000 codestream that ends early before the device decode
- Prefetch images drawn in forms, and nothing at an unknown scale
- Convert three-channel ICC tables without a cast at neutrals
- Convert sRGB to an output profile at 16-bit precision
- Find table profiles' black points through their tables
- Read page-tree nodes written as direct dictionaries
- Say when a misdirected object has no header in the file
- Convert CMYK ICC tables through the tabulated grid
- Read a transparency group's blending colour space
- Convert inherited colours again when the working space changes
- Blend nested transparency groups in their colour space
- Take a CMYK luminosity mask in its group's colour space
- Composite a page in its page group's colour space
- Paint a folded patch's larger parameters last
- Align the CMYK input grid with the profile's CLUT cells
- Widen an image axis shorter than a pixel to one pixel
- Blend modes inside a gray group blend in gray
- A CalRGB or CalGray luminosity mask takes the luminance Y
- Hold the ICC input grid's nodes unclipped, clip after interpolation
- Interpolate the CPU's ICC grid on the device, byte for byte
- ICC CMYK transparency groups composite in their profile's ink
- Spot colours keep their channels through additive groups on ink pages
- A 16-bit canvas never takes the 8-bit device image blit
- Fit a word split between strings or faces as the whole word
- Draw marks over the next string's letter where its fitted glyph lies
- Images and shadings of a CalRGB or ICC RGB group's space paint their components
- Overprint under a blend mode blends unpainted colorants; spots take white-preserving modes
- GPU pages open their device for the first page that may use it
- Destroy the Vulkan device when its last session drops
- Free the CUDA context when its last session drops
- Name the cause when the CUDA context fails to start
- Warn when PDF_RASTER_JPX_THRESHOLD cannot act
- Name a GPU that no CUDA rebuild can serve, and warn on skipped Vulkan devices
- Refuse a GPU below the CUDA toolkit's oldest architecture
- An empty PDF_RASTER_CACHE_DIR warns that it names no cache root
- Register only exists where GpuCtx can start (not under placeholder PTX)
- Bound the VARC scalar cache by the region list's length
- Bound glyph bitmaps by their span in ems, fill larger glyphs as outlines

### Chores

- Drop the dead nightly-sve2 feature
- Upstream reviewed through 7fd6c70b
- Untrack .clangd and the .gitkeep placeholders
- Drop the [test] table cargo never read, say how to build portably
- Mark the vendored forks for GitHub's language statistics
- Release v2.4.0

### Documentation

- The paint trace
- GPU-session fallbacks and Windows RAM output
- The per-channel tile delta, RMSE not judged, reason kinds
- The reviewed expected-failures registry
- 16-bit comic input, camera stages and deskew
- Deskew confidence, --deskew, PNG and JPEG resolution
- OCR preparation of scans
- Input ICC conversions honour the rendering intent
- Input black-point compensation and its pixel impact
- A clip takes effect after the paint that ends its path
- Soft proofing and the CMYK compensation black
- Forced-CUDA deskew, deep forms, JPX matte and truncation, Type 3 matrix
- A more lenient parser
- Link borders, /MaxLen, installed faces by name, curved patches
- The wide working space under an output profile
- Parallel-Huffman convergence and draw size
- CMYK output completes its conversions
- NvJPEG2000 declines, truncation and form-aware prefetch
- Colour conversions agree with Little CMS to its precision
- Drop the parallel-Huffman JPEG decoder from CI and the docs
- Direct page-tree nodes and the damaged-object message
- CMYK input tables on the shared grid; --preserve-black
- Transparency groups composite in their colour space
- A folded patch shows its larger parameters
- NvJPEG2000 dormant under Auto
- The CMYK input grid follows the profile's CLUT
- An image thinner than a pixel draws
- The wide working space at 8 bits
- Blend modes in gray groups, luminance of Cal masks
- Unclipped ICC grid nodes, and a GPU ICC session equal to a CPU one
- ICC CMYK groups in their profile's ink, spots through additive groups
- The GPU and SIMD paths at 16 bits
- 16-bit GPU pages and 16-bit nvJPEG2000
- Name the image modules the split created
- The image colour module is a directory
- CalRGB and non-sRGB RGB groups composite in their own space
- A word split between strings or faces is fitted as the whole word
- Images and shadings of an RGB group's own space keep their components
- Overprint and spot colorants under blend modes; groups keep painting every colorant
- Per-stage times of a GPU page; the page benchmark runs the production path
- GPU pages open their device on demand; two device slots measured and dropped
- Name the tested hardware; mark the rest untested
- GPU pages compute exact-area coverage on the device
- Two GPU pages in flight, compact outline tiles
- GPU page canvas faulted in before its device buffers
- Text on GPU pages
- Images and forms on GPU pages
- Path clips and soft masks on GPU pages
- The Vulkan device is destroyed with its sessions
- Describe GPU pages as they render on master
- GPU pages tested on an RTX 2080 SUPER and on llvmpipe
- CUDA ICC kernels tested on an RTX 2080 SUPER
- A CUDA 13 build needs driver 580 on the RTX 2080 SUPER
- NPP deskew on the RTX 2080 SUPER differs from the CPU at the page edge
- GPU contexts close with their sessions; DeviceHold and release_gpu_thread_state
- V2.4.0 release notes in the roadmap
- Rustdoc builds without broken or private intra-doc links
- Vector_antialias names exact-area coverage
- --working-space, the environment variables, current backend wording
- Working_space, preserve_black and the PageDiagnostics fields
- The i7-8700K and RTX 2080 SUPER are tested; nvJPEG2000 build paths
- The causes a --backend cuda error names
- The clip module's FOLD_DEPTH is private, so not a link
- --working-space leaves groups that declare a space in it
- What's new in v2.4.0
- Refresh month-old comments (package name, CPU JPEG 2000 fallback, stepwise release)
- OCR pointers match the refreshed wiki; the roadmap snippet uses page.dpi
- OpenAI as code in the crate docs (doc_markdown)
- Changelog lists the unreleased changes since v2.3.0
- V2.4.0 notes cover the fuzz findings, the outline fallback and the new fuzz targets
- Changelog for v2.4.0

### Features

- Paint trace of a page's operations
- Rasterrocket::dev::paint_trace and paint-trace goldens
- Paint_trace dump, diff and blame
- Read available memory on Windows, so --ram-path works there
- PDF_RASTER_JPX_THRESHOLD overrides the nvJPEG2000 area threshold
- Judge the tile delta per channel, and RMSE only on request
- 16-bit DeviceCMYK corners
- Replay the measured geometry on 16-bit samples
- Deskew 16-bit gray pages; 16-bit gray page helpers
- Decode comic pages at 16 bits per sample
- Camera stages and comic input at --depth 16
- Background normalisation
- Sauvola binarisation
- Scan border cleanup
- --deskew straightens gray pages
- --clean-borders, --clean-background and --threshold sauvola
- Compile ICC input conversions per rendering intent
- Convert colours under the graphics state's rendering intent
- Images, shadings and mattes convert under their intent
- Black-point compensation for input ICC conversions
- Read a document's and a page's output intents
- Convert a press's ink to a display as a soft proof
- Soft-proof a session's pages against their output intent
- --proof[=relative|absolute] soft-proofs against the output intent
- Draw a non-embedded font with the installed face it names
- A wide working space for pages under an output profile
- Black generation and undercolour removal in the device separation
- Separate each object under its own rendering intent
- Convert ICC CMYK of another profile to the CMYK output profile
- Preserve black in CMYK-to-CMYK conversion (--preserve-black)
- Narrow a finished 16-bit canvas to 8 bits
- Composite in the wide working space at --depth 8
- The ICC CMYK grid kernel converts to 16-bit samples
- A 16-bit page rotates through NPP under --backend cuda
- The Vulkan page raster composites 16-bit pages
- NvJPEG2000 decodes 16-bit codestreams under the 5-3 wavelet
- CalRGB and non-sRGB ICC RGB groups composite in their own space
- Render_page_timed reports the duration of each stage of a page
- Dev::device_page_commands returns a page's GPU page recording
- The page raster computes exact-area coverage on the device
- Page_gpu_bench --pdf renders a given document
- Coverage masks on the page raster
- Record glyphs for the GPU page raster
- Record cached Type 3 glyphs for the GPU page raster
- Image commands on the page raster
- Record image draws for the GPU page raster
- Record form XObjects for the GPU page raster
- Export a clip's path regions and their identities
- Path clips and soft-masked objects on the page raster
- Record path clips and soft masks for the GPU page raster
- Count the Vulkan devices the process holds open
- Release a thread's CUDA state, and drop it once its context ends
- DeviceHold keeps a configuration's GPU devices open
- Open_comic_bytes opens an archive held in memory

### Other

- CUDA_ARCH defaults to sm_75
- Libc only with the vulkan feature
- Move upload-artifact to v7, which runs on Node.js 24

### Performance

- ICC CMYK images the device does not convert take the profile transform
- Refuse unsupported JPEGs from their headers, before the entropy pre-pass
- Raise the nvJPEG2000 threshold to 2 097 152 px
- Make nvJPEG2000 dormant under Auto
- AVX-512 and NEON row kernels rotate 16-bit gray
- NEON rotation forms its footprint indices lane-wise
- Build coverage tables without byte-by-byte scans or row copies
- Stage a GPU page's table input from its arrays in place
- Two GPU pages in flight, one recorded while one rasterises
- Hold uniform backdrops and single segments in the tile items
- Leave unpainted the recording canvas the GPU page overwrites
- Fault in the page raster's destination before its device buffers

### Refactor

- One FNV-1a helper
- Split the paint trace into a directory module
- Bitmap::converted between sample depths
- Drop the border-junk area limit
- Drop the GPU parallel-Huffman JPEG wiring
- Delete the parallel-Huffman JPEG decoder
- Split image colorspace.rs into a colorspace/ directory
- Split resolution and conversion out of colorspace.rs
- Move function-based shadings into shading/type1.rs
- Move ExtGState parsing into resources/ext_gstate.rs
- Move PageResources into resources/page_resources.rs
- Move XObject lookups into page_resources/xobject.rs
- Move colour-space lookups into page_resources/color.rs
- Move pattern and shading lookups into page_resources/pattern.rs
- Move transparency groups into resources/transparency_group.rs
- Share the repeated PageResources lookups
- Move the GPU image thresholds into image/thresholds.rs
- Move the image filter helpers into image/filters.rs
- Move the image decode limits into image/limits.rs
- Build try_filled on try_with_capacity
- Move the public image types into image/types.rs
- Move resolve_image into image/resolve.rs
- Page_gpu_bench runs the production GPU page path
- The exact-area rasteriser's input as an AreaOutline
- One SplitMix64 and polygon helper for the page raster's tests
- Split the page command list along its seams
- Let-else for a recorded page's host copy
- Split clip into intersect, query and rows modules
- Split image_sampler into filter, taps, grid, inverse, mask and grid_clip
- Split image_blit into ink and composite modules

### Testing

- Re-seed the pdftoppm suite under tile<=12
- Classify the 27 pdftoppm-suite entries
- Re-register the pdfium corpus under the per-channel tile delta
- Classify the pdfium-suite entries
- Point bug_828049 at its remaining defect
- Register type3_xobject under the unscaled Type 3 matrix
- Lab and the CMYK separation from the wide space against transicc
- Run the debug-assertion packing test only where the assertion exists
- Register pdfium's shade-tensor as a spec divergence
- CMYK charts between the table nodes against transicc
- Device ICC tolerance against the simplex transform
- A shared ink map at finish holds in both profiles
- A run of leading signs in a content-stream number is its last sign
- An object over tiles on the device
- Clipped pages render on the device
- A translucent hairline as the refused recording
- Release_thread_state drops the thread's NPP rotator
- Spell dictionary in two test names
- Fit substitute widths against the compiled-in sans, not an installed face
- Targets for JPEG, JPEG 2000, comic archives and pages, ICC profiles and camera cleanup

## [2.3.0] - 2026-11-15

### Bug Fixes

- Antialiased fills, clips and strokes take exact-area coverage
- An antialiased fill draws its zero-area subpaths as faint lines
- Stroke pieces no longer overlap at joints or on retraced lines
- An antialiased fill draws the spikes of its outline as faint lines
- Clippy-clean the GPU deskew and CUDA-only test builds
- Refuse a scanner table past u32 intersections
- Keep a cached Type 3 glyph's frame inside i32
- A window of a page draws the page's pixels
- Keep a non-isolated group's union colour from wrapping
- Compare a JPEG 2000 colour key in the samples' own range
- Keep 16-bit images within the budget and their colour keys exact
- Keep spot images and their soft masks at 16 bits on the 16-bit ink canvas
- Key inline images by the depth they are decoded for
- Keep spot-table solves out of the page's reproducing cache
- Correct three comments of the 16-bit work
- Subdivide mesh shadings to a tolerance of the render's depth
- Bound the 16-bit mesh tolerance at a quarter of an 8-bit level
- Set the 16-bit mesh tolerance at one 8-bit level
- An empty clip of inverted bounds meets no mesh triangle
- Drop the stale refusal of 16-bit overprint from a test and a doc
- Keep the decoded prefix of a truncated Group 4 row (upstream #1770)
- Bound symbol dictionary export runs and empty height classes (upstream #1773, #1774, #1776, #1778)
- Limit wide collective bitmaps to 2^22 pixels across (upstream #1797)
- Stop text regions at exhausted data instead of capping instances (upstream #1372)
- Use a 2.14 multiply for MIRP twilight points (upstream #2452)
- Read a doubled sign in a Type 1 number as zero (upstream #2402)
- Stride MVAR value records by valueRecordSize (upstream #2430)
- Bound lookup variations and merge duplicate stage lookups (upstream #583)
- Charge cluster-merge walks and loop over live items only (upstream #584)
- Bound syllable look-ahead and fix shaper edge cases (upstream #587)
- Iterative cursive chains and charged GPOS walks (upstream #582)
- Charge AAT subtable passes and bound state-machine inputs (upstream #588)
- Charge skipping, rule and ligature walks to the operation limit (upstream #589)
- Leave a buffer reusable after an unwound shape (upstream #585)
- Do not truncate wide glyph ids in legacy kern classes (upstream #595)
- Merge equal-flag AAT feature ranges and budget map compilation (upstream #598)
- Ignore AAT tables with more than 1024 subtables (upstream #599)
- Charge the shaping budget per lookup pass (upstream #601)
- Zero-context matching for new-spec Indic scripts (upstream #606)
- Charge skip, skipped-record and ligature walks to the shaping budget (upstream #604)
- Syllable-bounded matching, kerx mark offsets, trak and Arabic PUA (upstream #610)
- Language matching, scaled-integer overflow and vertical advance fallbacks (upstream #611)
- Resolve negative legacy AAT state indices (upstream #602, #2455)
- Decode raw codestreams with the image dictionary's channels (upstream #1821)
- Paint the top row of a flat-top Gouraud triangle
- Round the IDCT and YCbCr conversion as libjpeg's accurate decode
- The Vulkan build compiles again
- The 16-bit --print tests run where --print exists

### Chores

- Record the upstream review through 064a610b9
- Record the upstream review through 73fab6938
- Record the upstream review through 26f5a7682
- Accept the AAT trak table name
- Release v2.3.0

### Documentation

- Exact-area coverage under Unreleased on master
- Large-format pages, the page budget and banded rendering
- --depth 16 combines with --overprint
- 16 bits per channel
- Output ICC profiles and rendering intents
- GlyphCounts and PageDiagnostics::has_visible_text
- Exact-area coverage, 16-bit and ink canvases, CMYK, output profiles, bands
- Describe the unreleased work on master
- The missing fields and items of the new API
- The ink canvas in the page budget, the 16-bit print resolution
- Getting started with colour, depth and CMYK; no SVE2 tier
- Crate READMEs for 16-bit, CMYK, output profiles and bands
- Pixels in the OCR examples, has_visible_text, no gpu-aa
- CMYK JPEG and TIFF, 16-bit TIFF, BigTIFF, CMYK profiles
- Crate docs for the new outputs, Pixels, backend order
- Misplaced and stale doc comments
- Prep v2.3.0 release notes

### Features

- Exact-area coverage rasteriser
- The page raster composites the CPU's exact-area coverage
- The page_gpu bench composites the CPU's exact-area coverage
- **breaking** A page byte budget replaces the pixel caps
- Render a page in bands
- **breaking** Row-streamed image writers
- Write BigTIFF past the 4 GiB of classic TIFF
- Render and write large pages in bands
- --print picks each page's resolution from its size
- Composite at 8 or 16 bits per sample
- Write 16-bit PNG, Netpbm, TIFF and PDF page images
- The CMYK model and luminosity at 16 bits
- Render pages on 16-bit canvases
- **breaking** Render pages at 16 bits per sample
- --depth 8|16
- Convert samples between depths
- Decode images of more than 8 bits at 16 bits for a 16-bit render
- **breaking** 16-bit ink pixels and the ink model at 16 bits
- Paint the ink canvas at 16 bits
- Overprint simulation at 16 bits
- **breaking** Embed an ICC profile in PNG, TIFF, JPEG and the PDF spool
- Track the rendering intent of marking operators
- **breaking** Convert finished pages to an output ICC profile
- --output-profile, --intent and --bpc
- Cmyk16 pixels, ink-to-CMYK rows and the ISO device CMYK conversion
- CMYK JPEG and CMYK TIFF at 8 and 16 bits
- **breaking** Canvas requests, CMYK finish of the ink canvas, device separation
- DeviceCMYK images and shadings paint their ink on an ink canvas
- **breaking** CMYK pages through RenderParams and RasterOptions, the byte budget counts ink
- Separate CMYK pages through a CMYK output profile
- --cmyk and --jpegcmyk write CMYK TIFF and CMYK JPEG
- Per-render-mode glyph counts in PageDiagnostics

### Performance

- Cheaper exact-area rows
- Shift halftone patterns while drawing them (upstream #1780)
- Keep halftone gray-scale images as bit planes (upstream #1785)
- Share exported symbols instead of copying them (upstream #1781)
- Count only new bits in IntSet::insert_range (upstream 1dacd72c)
- Cut syllables only when one reaches the length limit (upstream #603)

### Refactor

- Rasterise glyph coverage with the shared exact-area rasteriser
- Retire the dormant device AA fill
- Delete the 4x4 supersampled antialiasing
- One canvas layout for the page byte budget
- Convert 16-bit image pixels without a heap buffer each
- Dispatch the per-depth conversions through Sample::by_depth
- Share the ink-to-sRGB and Gouraud span code of the canvas kinds
- Outline AAT state-machine action handlers (upstream #596)

### Testing

- The blit tests run their cache, page and blit on one stream
- Register the pdfium corpus under exact-area coverage
- Pin digests of the 8-bit compositing results
- Check the compositor at 16 bits against 8 bits
- 16-bit gradients, consistency with 8 bits and the CLI outputs
- 16-bit images and soft masks keep their levels
- The ink canvas at 16 bits
- The 16-bit paths left without unit tests
- The output profile conversion within ΔE00 1 of transicc
- Pdfium's bug_1258968 renders
- Expect pattern colours at the pixel's top-left corner
- Tighten the registry limits of three mesh pages

## [2.2.0] - 2026-11-14

### Bug Fixes

- A function-based shading is evaluated at every device pixel
- A failed print job stops its queued pages; review fixes
- Bound a function-based shading's work, memory and area
- Count failed device fills; parity tests read the renders they compare
- Depend on rustix only where the fadvise hint is compiled
- Repair JPEG producer faults and report a partial decode
- A hairline cut by the clip's bottom ends its last row as unclipped
- Cover count-0 intersections in the aliased span walk
- Move a sloped edge's spans exactly with whole-pixel moves
- Round_half_up_i32 rounds a value just below one half down
- Div255 rounds to nearest
- Bound a rectified page's area after rounding its size
- A rewritten expectations registry keeps its permissions
- Build and test cleanly on Windows
- Decode sequential frames coded in several scans
- Race-free row and column passes in the IDCT kernel
- Bring over upstream's fixes up to ab211bb1
- Keep antialiased edges of black neutral on the ink canvas
- Apply transfer functions in ink space under overprint
- Shape a word split between show strings as one word
- Set an appearance's fallback characters in shared fonts
- Draw marks that end a right-to-left string over the next letter
- Record a document that renders as an observed pass
- Keep a failing run fatal when -U has no registry to write
- Reject NaN and infinite limits in the registry
- Report a malformed registry once, before rendering
- Keep reviewed reasons and tighten improved entries on -U
- Serialise registry updates with a lock file
- Resolve relative PGO training PDFs against the caller's directory
- Drop release-profile test executables from the CPU-only cache
- Bound an archive's total decompressed size
- Walk a TIFF's directory chain once
- Refuse empty data in decode_still before the decoder
- Bound the AVIF container's tables and the work they drive
- Bound the unsupported-feature scan by a per-scan step budget
- Report a file too large to read into memory as an I/O error
- Measure the prescan PPI hint against the unrotated page width
- Keep the ink canvas and the page group's alpha plane across PageBuffer renders
- One GPU-then-CPU rotation, an NPP size mismatch as an error
- Reduce the page rotation before adding a session rotation
- Warn when a page object is not a readable dictionary
- Count the script name tree only when it holds an entry
- Clip hairline rows without changing their pixels
- Report an arithmetic AC band without an end of band
- Count fill bits in a u64
- Draw a progressive frame past the scan limit
- Read and skip a DNL segment after the first scan
- Take a DNL-coded JPEG's height from /Height
- Count a JPEG's coefficient planes in the decode budget
- Decide the JPEG cache bypass from the frame header
- Draw device-resident images through the blit kernel on the ink canvas
- Map only the channels a colour carries through a transfer function
- Size a tiling cell raster by the canvas's bytes per pixel
- Convert image tints after the visibility checks; overprint an unslotted spot image in process ink
- Budget and memoise the ICC CMYK ink solve on the ink canvas
- Follow a band of reproducing blacks down to the thickness probe
- Finish a page with its own ink map, never an empty one
- Bound a device page's command list and refuse the page past it
- Check storage bindings against the device and stage page buffers
- Share the page budget with the CPU re-render; retire a failed device
- Refuse GPU pages without vector antialiasing at open
- Give the CPU re-render of a GPU page its own operator budget
- End shaping context with a nested content stream
- Compare the text rise of neighbouring strings
- Draw a string's trailing marks over the next letter only in its script
- Report a program the shaper cannot read once, and cut logged runs
- Log the characters an appearance sets as question marks
- Reject a disk-tier entry whose header disagrees with its length
- Pass the CLUT coordinate scale to the kernels from the host
- Draw a device image through its host copy when the blit never starts
- Compile the image decode context with the nvJPEG features
- Build CUDA JPEG decoders only where they can dispatch
- Zero only the blit box in a grown blit target
- Wait for a Vulkan transfer on its own fence, not the queue
- Offer nvJPEG2000 to masked draws the CPU decodes in full
- Reject IDCT block counts the kernels cannot address
- Reserve cache budget before the upload; touch a lost promotion race
- Measure the render-time PPI hint before rotation
- Refuse a conflicting --gpu-pages at argument validation
- The shared test helpers build outside an integration-test target
- The prune script expands an empty --keep list under bash 3.2

### Chores

- True suppression reasons, a default-members drift check, doc fixes
- Require Rust 1.100; state the forks' empty lint tables
- Vendor zune-jpeg 0.5.15 as a local fork
- Move the fork's base to upstream 9706202c
- Release v2.2.0

### Documentation

- Mark the v2.1.0 work as released
- Note the unreleased image-reduction port on master
- The Phase 12 FFI trust boundary names libraries since removed
- Record the backlog decisions; note the unreleased changes
- State why the object cache is keyed by number alone
- The RADV and llvmpipe archive byte-parity run is done
- The device image cache runs on the Vulkan backend
- Vulkan perf follow-ups measured; uncached read-back fixed
- Document rendering over a transparent background
- The cache A/B's zero differences exclude ICC-based CMYK pages
- Auto on the CPU, ICC CLUT threshold, reduced draws bypass the cache
- Auto on the CPU, start-up costs, ICC CLUT threshold measured
- Caller-owned page buffers and shared or streamed document bytes
- The extra page rotation; the clipped-hairline fix
- The property suites and the bugs they found
- The JPEG decoder fork and what it fixes
- Note that parallel pages wait for the overprint colour table
- Tell the reader to remove an XPASS entry, not tighten it
- Date "Current status" by the last entry it covers
- Name .cbr in the crate description
- Tell callers to bound an untrusted reader
- Rewrap the TIFF module doc
- List every non-exhaustive type and root render function
- State the AA composite tests' division exactly
- State the errors the HT block decoder returns
- Rewrap the rgb_to_ink documentation
- State the lint changes as required since the 1.99 toolchain
- State what the image cache and the GPU JPEG stages do
- Bring Current status up to the v2.2.0 content
- Document --gpu-pages and the in-order --print spool
- Document GPU pages, device diagnostics and the completed overprint
- Draft the v2.2.0 release notes
- Name the one changed signature in the v2.2.0 lead
- Describe the v2.2.0 content
- CI on macOS and Windows, nasm, Vulkan ICC and GPU pages
- Crate READMEs and descriptions follow the v2.2.0 code
- Head the README with the local-fork note
- Describe the v2.2.0 structure
- Correct help text and doc comments that disagree with the code
- Prep v2.2.0 release notes
- Refresh the v2.2.0 changelog

### Features

- Send a fax page longer than B4 as A4-length pieces
- Read .cbr (RAR) comic archives
- Every page of a multi-page TIFF entry
- Decode JPEG XL page images
- Select the page boundary box to render (--box)
- RasterOptions::page_box for the one-call entry points
- Run the ICC CLUT transform on the Vulkan backend
- Run the device image cache on the Vulkan backend
- Decode_still, a safe single-picture entry point
- Decode AVIF page images
- Per-phase timing bench for the Vulkan backend's kernel pages
- Finish a page group without the composite onto paper
- Render pages over a transparent background
- Write an RGB bitmap's alpha plane to TIFF
- --transparent renders pages over a transparent background
- ICC CLUT sweep in threshold_bench, per-step backend start-up bench
- Build a bitmap in the buffers of an earlier one
- PageRenderer::try_with_page_group_in renders into given buffers
- Render pages into caller-owned buffers through a PageBuffer
- Open a document from shared bytes without a copy
- Open sessions from shared bytes or a reader
- Report ignored features as typed UnsupportedFeature values
- Expose unsupported-feature diagnostics on the session and pages
- Rotation, a quarter-turn rotation added to a page's /Rotate
- SessionConfig::rotation and RasterOptions::rotation
- The session rotation turns page images
- --rotate DEG turns every page on top of its /Rotate
- Open a file by reading it into memory instead of mapping it
- Page-level GPU raster benchmark over Vulkan
- Report a JPEG as partial exactly when its stream lacks data
- Decode arithmetic-coded JPEG (SOF9, SOF10)
- Warn when a JPEG page's scan data is incomplete
- Render a whole page from a command list on Vulkan
- Record a page's solid fills and strokes for the GPU page raster
- Render qualifying pages whole on a Vulkan GPU beside the CPU workers
- Log each page the GPU page raster renders at debug
- GPU AA fill and image blit on the ink canvas
- Paint Separation and DeviceN shadings and images in their colorants' channels
- Render tiling cells on the ink canvas with the page's spot slots
- Print ICC CMYK colours as the ink reproducing the profile on the ink canvas
- Still_layout, a stream's chroma layout without decoding
- --max-archive-mib bounds a comic archive's decompressed total
- Limit the coefficients a frame holds whole

### Other

- Clear the clippy lints new in Rust 1.100
- Pdf_bridge is left out of the default members
- Rasterrocket-encode is a dev-dependency
- Moxcms 0.9.2, sevenz-rust2 0.25, vello_cpu 0.4; cargo update
- Prune test executables from Cargo 1.100's build directory layout
- Vendor rav1d as a local fork (crates/rav1d)
- Add a line-coverage report workflow
- Build a PGO + BOLT rrocket in a workflow
- Run the full CPU suites on macOS and add a Windows leg
- Leave the JPEG decoder fork out of the report
- Rewrap the coverage workflow's exclusion comment
- Drop the CUDA 12 nvJPEG2000 fallback and its comments
- Leave the zune-jpeg fork's upstream spelling alone

### Performance

- Plan an image reduction once and resample only the columns read
- --print appends pages in order as they finish, without barrier windows
- Chroma interpolation of AVIF pages without per-sample edge tests
- Convert AVIF planes straight from the decoder's buffer
- Read uncached mapped Vulkan buffers back through a device copy
- Keep JPEGs drawn below their resolution out of the image cache
- Auto renders on the CPU unless a device kernel is enabled
- Device ICC CLUT from 128 000 px, PDF_RASTER_ICC_CLUT_THRESHOLD
- Check spot-slot fit without allocating
- Pool transparency-group canvases per canvas kind
- Reconstruct HT samples without a coefficient pass
- Load HT bitstreams four bytes at a time
- Decode HT quad pairs without per-sample branches
- Read the transparent page group without the blend-mode walk

### Refactor

- Fuse the glyph advance and text-matrix translations
- Delete the dormant composite and soft-mask kernels
- Move the staged-transfer slots out of the AA fill
- Expose the geometry stages of a stroke
- Share the cache prune of test executables in one script
- Take the over-limit page count from expectations.py
- Saturate an AVIF sample without a cast suppression
- Share the RGB and alpha interleave of RGBA rows
- One refusal for deskew on a render that is not gray
- Hold the document bytes without an Arc
- Split /Rotate and UserUnit out of page_size_pts_by_id
- Bitmap::turned_cw, one quarter-turn for comic pages and fax
- Iterate scanner spans directly
- Name the row index of decode_mcu_width row
- An image's draw source and ink samples as types
- Share the multilinear corner weight and ink bytes of the CMYK solvers
- Paint a colorant's tint through the plan's shared helper
- Resolve the image XObject stream outside resolve_image
- Check a uniform tiling pattern's pixel size at compile time
- Share the stroke outline stage; check hairline rows and width
- Share the text-state updates and shaping checks with the look-ahead
- Split show_text into layout and glyph painting
- Pool blit and CLUT scratch on the backend, staged in one page
- Share the benchmark fixtures and reject bad bench arguments

### Testing

- GPU fill parity fails when the device fill falls back to the CPU
- The non-embedded CJK test observes the CID → Unicode route
- Shared isolated font-directory helpers; reproducible CJK test face
- Run the cache render parity tests on Vulkan too
- Property suites for the object parser and stream filters
- Property suites for path fills and clips
- Property suite for the conversions and rounding helpers
- Property suite reading every encoder's output back
- Property suite for crop, split, bounding rectangle and rectify
- Keep the proptest seeds of the failures found
- The ICC CLUT grid nodes span the byte range at every size
- An expected-results registry for the reference harnesses
- Classify both reference harnesses against the registry
- Write the expectations registry one entry a line
- Seed the expectations registry for the corpus fixtures
- Seed the registry for pdfium's test corpus
- Reach the scanner's re-anchor rows under translation
- Check the ink union against its defining formula
- Give the bounding-rect property negative infinity
- Draw bilevel pages at the black threshold
- Write objects without separators where delimiters allow
- Reach the filter decoders' defaults and end forms
- Share the property suites' runner configuration
- Find the Windows fallback font under the system root
- Build the device-test helpers only with a device feature
- Honour the Vulkan device selector in the device tests
- The Japanese serif preference is asserted only when a serif face is installed
- A font directory of its own for every font_dir call

## [2.1.0] - 2026-11-04

### Bug Fixes

- Clear the clippy findings only non-Linux targets compile
- Clamp -l to the page count for the pdfium reference
- Index installed faces by their English family name
- Read the English family name from Macintosh Roman records
- Prefer the macOS CJK, Arabic and Thai system families
- Rank a CID's code points by character class, not value
- Route the simple pipe's solid fill through the per-arch dispatch
- Read available memory on macOS; refuse --ram without /dev/shm
- An image whose mask fails to decode is a failed image
- Resolve image masks once; remember failed image decodes
- Harden RAM output and page-file writes after review
- Match listed families as whole designs; keep placeholders out
- Fence the movdir64b fills; build the page bitmap once
- Choose script faces that carry the script, listed designs first
- Read fixed-width byte groups with as_chunks in the font forks
- Uploads return once the source buffer is no longer read
- Harden synthesised annotation text against hostile markup and fonts
- Blocking downloads; remove the transfer-fence API
- Keep the serif class first in per-character fallback
- Find installed Liberation in any distribution's font directory
- --invert=auto turns only pages reversed out of a flat ground
- Hardening pass over the TIFF writer and fax encoder
- Hardening pass over fax, tone and page writing
- Run whole pages on a shared backend; one AA-fill page sequence
- Hardening pass over shaping and bidi
- Draw vertical forms a substitute lacks from its horizontal glyphs
- Resolve embedded TrueType names the cmap misses through post
- Re-index installed fonts when their directories change
- Vertical-form fallback classes per review
- Keep post-name lookup to non-symbolic TrueType fonts
- Substitute searches make a font library stale too
- Box-constrained inverse nodes and lookup-only rgb_to_cmyk
- Overprint inside a non-isolated group keeps the composited colour
- Overprint solve accounts for a translucent group backdrop
- Ink canvas transfer functions, K-only greys, mask in sRGB
- Spot slots are taken only by colours that fit
- Soft masks render against their own backdrop
- CFF custom encoding codes stop at the glyph count
- Allocate the row's colour changes fallibly
- Bound the inverse's black by the slice's corner hull
- Composite unpainted overprint channels per CompatibleOverprint
- Overprint and coverage of translucent strokes, indexed ink
- Scan page resources to the renderer's form depth
- One font-directory walk per library, deduplicated stamps
- Bundled-font script fails loudly; Indic punctuation in the subsets
- CFF charset glyph lookups stop at the glyph count
- An MMR allocation failure is an error, not a blank region
- Soft masks cover the whole of filled glyph bitmaps
- A page bitmap the allocator refuses is an error
- Linearization found by position; page count from the tree
- A zero-width filled rectangle fills its pixel column
- Bilevel and planar TIFF pages decode; review of the output path
- Linear xref index growth; /Count bounded; linearization read in place
- Private print spool on lp's stdin; review of --print
- Document image store keys, failures and charges; review
- Curve-ended subpaths no longer merge; 48.16 scanline stepping; review
- HT failures lenient, lengths bounded to 32 bits, mixed mode refused early; review
- Stroked-glyph cache bounds and keys; charset iteration; review
- Windowed reduction decided on the whole draw; ink page conversion fallible; review
- Find the macOS Vulkan loader; portability enumeration and subset; enable shaderInt64
- Bound a page's decode by a cumulative memory and work budget
- Bring over upstream robustness and shaping fixes; first upstream review
- Refused group, soft-mask and coverage bitmaps stop the page
- A document image store serves one document; session image budget
- Sample image draws whose Q32 table terms saturate exactly
- Anchor the scanner's edge accumulator at the segment's first row
- Compute a region's device coordinates in the page's space
- Serialise Vulkan instance creation and teardown
- Close safe-code races on in-flight copies and mapped buffers
- A/B scripts never wipe caller paths or pass on no output
- A Vulkan selector that matches no device fails under Auto
- Anchor the page box at the bitmap's top-left corner
- Bound tint-transform work per image with a lattice
- Charge every symbol instance and share the aggregate allowance
- Fail the page on an exhausted budget in lenient mode
- Place a collective bitmap's AT pixel at -HDPW for wide patterns
- Store each function's cost at construction
- Bound Type 4 runs by fuel, not by token count
- Count nested tint transforms in a space's conversion cost
- Cost a Type 0 evaluation by the sample bits it reads
- Bound the tint-transform work of a page's images together
- Bind the document font store to one document
- Compute the render-time PPI hint over the page width in points
- Place a NaN lattice position at the first node
- Warn when an image's colours are interpolated in a lattice
- Keep a decode its page's tint budget curtailed off the document store
- Bound a sloped edge's fixed-point drift by re-anchoring
- Charge kept forms for the heap behind their operands
- Stop the page when a canvas snapshot is refused
- Build pattern-cell and Type 3 child renderers fallibly
- Key kept forms and inline decodes on their colour-space dictionary
- State the knockout coverage rectangle's i32 invariant
- A refused tiling-pattern screen stops the page
- Ab_archive.sh fails when no page was compared
- Build no Huffman decoder while its kernel is disabled
- Point a refused print job at the queues, not a missing lp
- Find the default printer without reading lpstat's wording
- --list-printers writes through a fallible stdout
- Draw ab_archive.sh's sample the same way in every locale
- Count a render failure once and accept a reused LIST
- Key inheriting pattern cells on the resources' own identity
- Stage Vulkan downloads through host-cached memory
- Hold the Vulkan recorder lock across mapped host access
- Place host-read device buffers in host-cached memory on iGPUs
- Order Vulkan zero-fills after earlier dispatches of the page
- Make one-shot Vulkan transfers visible to the host
- Leave the Vulkan recorder Idle after a failed or panicking page
- Skip Vulkan devices lacking a required feature
- One copy-length check for every Vulkan transfer
- Ignore a relative VULKAN_SDK and report each loader failure
- Abandon a failed page on every backend through one run_page chain
- Bound AA scratch growth and reject a zero-length slot loudly
- Keep the AA fill scratch with its backend, across pages
- Reject CUDA page calls outside a page, as the trait documents
- Place the JPEG decoder's host-read buffers in read-back memory
- Treat a shaping run that exhausts the shaper's limits as unshaped
- Release a program's spare vector capacity before caching it
- Ignore vertical forms that name no glyph of the program
- The archive sample is opt-in through AB_ARCHIVE
- INPUT "-" reads the PDF from standard input

### Chores

- Drop the Tamil Supplement range from the bundled build
- Tighten the inverse tests and docs
- Lockfile lists the harfrust fork
- Lockfile lists log for the render crate
- Lockfile lists log for the render crate
- Release v2.1.0

### Documentation

- A guide per operating system, linked from the top of the README
- Fix broken intra-doc links
- State what CI and the font search actually cover
- Phase 14 on master; CUDA inventory closed
- --jpeg and --jpegopt
- Bundled fallback scripts, substitution follow-ups, overprint status
- Overprint simulation, in-place gray, font discovery on master
- Latency work, stroked-text glyph cache and the page allocation error
- Credit OpenHTJ2K for the HT segment reader
- Printing and fax in the READMEs, the platform guides and the architecture
- The 2026-11-04 review pass
- Results come from one A-series Mac; M-series untested
- Vulkan through MoltenVK
- Record the font fork rebase
- Defer banded image decoding on measurement
- Reflow the combine entry of CHANGES.md
- Describe what the fold-depth clip test checks
- PageAllocationFailed covers every bitmap a page render needs
- State exactly when auto opens Vulkan and where queue names come from
- Correct stale and narrative Vulkan backend comments
- State the CUDA allocation invariant once and share its body
- Say which dependents the font-fork patch reaches
- Record the font forks' remaining local deltas
- Vulkan runs on the Apple GPU; only an absolute VULKAN_SDK is used
- Input is a file, never stdin; bounds on tint, Type 4 and JBIG2 work
- Every bitmap behind PageAllocationFailed; the font store's document binding
- --printer names a queue --list-printers lists
- Current status to 2026-11-04, the second review pass of the day
- Phase 14 names the harfrust rebase
- Prep v2.1.0 release notes

### Features

- Add --version / -V
- Document::is_undefined for references to absent objects
- Leader lines and captions on synthesised Line annotations
- Turn synthesised free text by its /Rotate
- Style synthesised text from rich text and default style strings
- Draw any script in synthesised text through Unicode block fonts
- Set field text in Identity-H fonts through their embedded program
- Shape non-embedded text in complex scripts
- Lay out synthesised text in visual order
- --jpeg output with --jpegopt; fix --mono --png
- Baseline TIFF writer
- Group 3 and Group 4 encoder in the ccitt fork
- CCITT Group 3 and Group 4 TIFF compression
- --tiff output with --tiffcompression
- --invert[=always|auto|never]
- --dither halftone for --mono
- --fax writes one TIFF Class F document
- --fax-to NUMBER [--fax-queue NAME]
- Bundle Bengali, Tamil, Armenian, Georgian and Ethiopic fallbacks
- RGB to CMYK inverse and ink-to-RGB conversion
- Per-paint channel mask for overprint
- Parse OP, op and OPM; overprint page prescan
- Rgb_to_ink prints neutrals in black alone
- Colorant masks and spot slots for the ink canvas
- Rgb_to_ink inverts the four-ink model with grey-component replacement
- Simulate overprint on the ink canvas
- --overprint
- HTJ2K code-blocks decode
- --print through the system's print service
- --list-printers lists the CUPS queues

### Other

- Build the fuzz targets for the glibc target explicitly
- Lock the fuzz crate to the 2.0.0 workspace crates
- Run clippy on aarch64 Linux and macOS
- Lint every platform from one job; fail on a stale fuzz lock
- Require Rust 1.99 in every crate
- Build the scheduled fuzz runs for the glibc target
- Update 13 dependencies within their semver ranges
- Check the declared Rust 1.99 floor
- Vendor harfrust 0.12.0 as a local fork
- Merge branch 'overprint'
- Clippy gates the vendored forks
- Rebase the read-fonts, skrifa and harfrust forks
- Pin the auto traits of DecoderContext and Globals
- Format the curtailed-decode test
- Keep the fork out of cargo release, like the other forks
- Parenthesise the BitsPerSample packing in the TIFF test builder
- The fuzz lock file follows the font fork rebase; typos skips the harfrust fork

### Performance

- Write page files through a 64 KiB buffer
- Initialise the page bitmap once
- Resample unrotated images a row at a time
- One 32-bit access per pixel in composite and soft mask
- Convert RGB to gray in place
- Write packed PGM data in 64 KiB slices
- Share hinting across transformed faces; map only vertical fallbacks
- RGB PPM written from the bitmap's rows; one netpbm row writer
- Comic pages decode into one buffer from codec to writer
- --mono thresholds in the luma buffer; gray page doc
- Image XObjects drawn on several pages decode once
- Cross-reference entries indexed by object number
- Fills skip closed subpaths lying wholly outside the clip
- Subpath culling costs a fill nothing when nothing is outside
- Curves flatten against the chord, not its midpoint
- Stroked glyphs drawn from cached coverage
- A run of text-showing operators looks its face up once
- CFF built-in encodings resolve through one charset walk
- Image reduction limited to the pixels a draw can paint
- Share a clip's path-clip list across saves
- Keep the parsed content of a repeated form XObject
- Convert multi-component image tuples without per-pixel allocation
- One device submission per AA fill, scratch buffers reused
- Map shared memory instead of staging on integrated GPUs
- Auto initialises Vulkan only when one of its kernels is enabled
- Fold a clip's path scanners into one past eight

### Refactor

- Harden the image sampler and blit after review
- Run the CUDA fill on the backend recorder
- Gouraud triangle spans apart from compositing
- Page canvas over RGB or ink pixels
- Soft-mask luminosity reads an RGB bitmap
- Overprint review follow-ups
- **breaking** Overprint canvas chosen at construction; session for comics
- One source of paint parameters; overprint test cleanups
- Font-descriptor flags in one place, descriptor resolved once
- Share one fallible-reserve helper
- Rename clipped_rows to clipped_span
- Construct every decode budget explicitly
- Derive the per-pixel image inverse from the table one
- Move the lattice interpolation helper out of shading
- One memo helper for the Vulkan backend and selector caches
- Share the A/B scripts' argument and limiter set-up
- Record every Vulkan barrier through one scope helper
- Share Vulkan instance setup between init and check_selector
- Decode each Vulkan kernel's SPIR-V once per compile
- Abort_page waits on the recorded last submission
- Use cudarc's PinnedHostSlice for CUDA host buffers
- Share the AA fill's pixel-index, invariant and host-view helpers
- Share the GSUB single-substitution arms through add_forms
- Split program.rs into charmap, vertical and pens modules
- Share TableId's lengths with the length-first check

### Testing

- Skip the glyph checks that need an installed face on hosts without one
- Do not tie the block-font test to one face's tatweel width
- Compare rgb_to_cmyk against a brute-force nearest
- Overprint option changes gray output
- A/B render scripts for backend and build comparisons
- Pin which quadrilaterals fill adjustment snaps
- Pin the text, dictionary and refinement budget charges
- Share the image colour-conversion test helpers
- Fail, not skip, when integrated-GPU selection breaks

## [2.0.0] - 2026-10-31

### Bug Fixes

- Recover an object whose xref entry does not lead to it
- Derive the tricky-font family name as FreeType does
- Inherit /Resources from the page tree for every category
- Composite images through the transparency pipe
- Resolve simple-font codes through the built-in encoding
- Report no built-in encoding for CID-keyed Type 1 programs
- Resolve a non-embedded font's encoding on the substitute face
- Convert multi-colorant DeviceN and Indexed colours
- Area-average an image drawn below half its resolution
- Sort the Adobe Glyph List table so every name resolves
- Sample axial and radial shading functions across the range
- Evaluate function-based shadings at both coordinates
- Colour mesh shadings through their Function
- Read mesh shading records as the specification frames them
- Coverage-average stencils and masks drawn below resolution
- Resolve symbolic TrueType codes through the (1,0) subtable
- Leave the points outside a shading's extent unpainted
- Place tiling patterns in the parent stream's default space
- Let tiling pattern cells show the backdrop where unpainted
- Fill text with the pattern when the fill colour is a pattern
- Evaluate axial and radial shadings in shading space
- Paint raw stencil samples of 0, as the specification says
- Read an image mask without /BitsPerComponent as 1 bit
- Area-average images drawn below resolution onto device pixels
- Convert RGB output to gray with the DeviceRGB → DeviceGray weights
- Select fonts by dictionary identity at Tf, resolving each once per page
- Apply ICCBased gray and RGB matrix/TRC profiles
- Ship the licence texts instead of dangling symlinks
- Read /XRefStm before /Prev and record free xref entries
- Never return another object for an xref entry that misses
- Parse object streams per object, by number, on demand
- Reconstruct object-stream members and XRef-stream trailers
- Draw non-embedded Symbol and ZapfDingbats with their own faces and encodings
- Paint tiling patterns at their device cell size, never the fill colour
- Repeat tiling cells on the pattern lattice, not on device axes
- Composite non-isolated groups as their own colour and alpha
- Take the group backdrop before borrowing the image cache state
- Decode image masks through the shared filter dispatch
- Draw the decoded rows of a truncated raw image
- Compare colour-key masks on stored image samples
- Remove the soft-mask matte from pre-blended images
- Interpret JPX codestreams through the image dictionary
- End inline image data at its declared length
- Cap array and dictionary nesting in the content tokenizer
- Read xref offsets relative to the header when bytes precede it
- Drop only the key whose dictionary value does not parse
- Lex malformed content-stream numbers as operands
- Descend into an interior kid on the flat page-tree path
- Undo TIFF predictor 2 for 1-, 2-, 4- and 16-bit components
- Render the decodable content streams of a page
- Recover unlisted and misplaced compressed objects, and never nest object streams
- Exponentiate the Domain-clipped input in Type 2 functions
- Evaluate one-input Type 0 functions at every sample depth
- Convert unusable ICCBased fill colours through /Alternate
- Convert CalGray and CalRGB fill colours through their CIE parameters
- Paint nothing in a Separation or DeviceN space of /None colorants
- Accept inline tint transforms and Indexed lookup strings in colour spaces
- Select DefaultGray, DefaultRGB and DefaultCMYK for device colours
- Apply ExtGState transfer functions to painted colours and images
- Apply word spacing to a one-byte code 32 in composite fonts
- Apply horizontal scaling to glyph shapes, not only advances
- Paint d1 Type 3 glyphs in the fill colour and under every mode but 3
- Run Type 3 CharProcs in the font's resources with base-encoded names
- Advance the pen through invisible text
- Draw the FontFile2 program of a Type 1 dictionary
- Read codes as glyph indices in a TrueType subset with no cmap and no names
- Draw text whose font resource is missing in Helvetica
- Draw a substitute when the embedded font program does not parse
- Draw nothing for a known glyph name the substitute lacks
- Leave a gap for a code a substitute face cannot draw
- Fit substitute glyphs to the advances the document specifies
- Draw a non-embedded composite font of no known collection through its ToUnicode map
- Draw the substitutes of the standard families unfitted
- Construct PipeState with the group backdrop field
- Close one marked-content sequence per EMC and scope them per content stream
- Honour annotation flags, fit appearances per Algorithm 8.1, and accept direct annotations
- Skip a form XObject that invokes itself instead of aborting the page
- Keep a hybrid file's XRefStm dictionary out of the trailer
- Let an image's own /SMask replace the graphics-state soft mask
- Widen strokes thinner than one device pixel
- Stroke solid for degenerate dash patterns and reduce phase over the full cycle
- Paint the fill pattern through stencil masks
- Antialias path clips at glyph edges
- Let a translucent stroke knock out its own fill
- Clip form XObject content to its BBox
- Compose a nested group's backdrop back to its isolated ancestor
- Stroke with mesh shading patterns
- Mask path-filled glyphs of one text run as one object
- Keep a tiling lattice's sub-pixel origin
- Place tiling cells at quarter-pixel phases
- End a truncated dictionary at the end of the data
- Reserve the JBIG2 page buffer only once the decoder emits
- Build the fuzz crate against the renamed packages
- Bring upstream robustness fixes into the read-fonts and skrifa forks
- Convert image samples through the fill path's colour spaces
- Apply a Lab space's WhitePoint and Range
- Compare a bilevel codec's colour key with its one-bit samples
- Read a soft mask as its own stream describes it
- Size an inline image through a colour space named from the resources
- Refuse an image over a 1 GiB decode budget before allocating
- Area-average a cached image for a reduced draw like a host image
- Remove the --overprint, --thinlinemode and --jpegopt flags
- Decode cross-reference streams through the filter chain
- Decode BrotliDecode images through the stream filter set
- Apply /Rotate to a page with no readable page box
- Port upstream symbol and page size limits
- Classify page-tree nodes by one rule in every walker
- Rebase the linearization hint offset by the header base
- End-of-dictionary keyword check in constant time
- Name a failed image once in its diagnostic
- Resolve a cmap-less TrueType subset by post name, else glyph index
- Read kerx format 2 class values as byte offsets
- Draw the vertical-form CIDs of a non-embedded CJK font
- Paint no colour image inside a d1 Type 3 glyph
- Report a pattern cell's diagnostics once per page
- Let a pattern without resources inherit the resources in effect
- Draw annotations with the initial graphics state
- Give shadings and patterns /None, default spaces and the transfer function
- Set the initial colour of a colour space selected by cs or CS
- Give an uncoloured pattern's underlying space the default space
- Select Off when a widget's field value names no appearance state
- **breaking** Scale the initial CTM by /UserUnit
- Build on platforms without posix_fadvise
- Write bare-stem output to disk where /dev/shm does not exist
- Keep pdfium corpus runs alive through reference timeouts
- Report unreadable inputs in the latency scripts
- Fail the vendored-crate check instead of truncating
- Make the font and CMap vendoring scripts fail loudly
- Fail a stream decode whose /Filter is not a name
- Bound object-stream nesting reached through stream filters
- Derive the file key length from the security handler revision
- Compare password-derived hashes in constant time
- End the endstream scan at the next object
- Evaluate a shared visibility subexpression once
- Bound the zigzag of a synthesised Squiggly annotation
- Wrap synthesised text in time linear in its length
- Keep non-finite numbers out of synthesised appearances
- Choose the fallback collection order once per text
- Do not encode a character through a ligature's code
- Resolve rich text character references in linear time
- Decode the PDFDocEncoding spacing accents 0x18-0x1F
- Give a synthesised font name one font in every appearance
- Inherit field attributes through the whole /Parent chain
- Look up a list box's selected options in constant time
- Refuse an image whose colour space is Pattern
- Budget an image by the size of its converted samples
- Hold codec-reported image dimensions to the decode budget
- Stop a CCITT decode at the image's height
- Exit 1 on a missing PDF argument; -h prints the header only
- Keep target-cpu=native in the PGO build and profile BOLT
- Report what the latency run skipped instead of discarding it
- Budget the GPU parallel-Huffman decode by the JPEG frame header
- Clip a text object to the union of its glyphs at ET
- Advance the pen through runs no face draws, and honour Tz 0
- Render cached Type 3 glyphs in the resources in effect
- Parse an inheriting pattern cell per resource context
- Read a luminosity soft mask's backdrop in its group's space
- Interpolate bytes exactly in lerp_u8
- Keep a black backdrop black under ColorDodge
- Round Gouraud positions toward −∞ and reject non-finite vertices
- **breaking** Drop Rgba8 and share one RGB row conversion for PPM and PNG
- Stroke solid when a dash pattern would cut the path into more than 2^20 dashes
- Read font widths through indirect references and as reals
- Keep Differences names on their codes
- Bound and bisect the per-CID W and W2 metrics
- Draw the bullet for unassigned WinAnsi codes
- Cap the mappings and size of a CMap stream
- Parse each Type 3 CharProc once and bound their total size
- Try every installed substitute candidate until one parses
- Keep a region located beyond i32::MAX off the page
- Stop bitmap decoding once the arithmetic decoder is exhausted
- Bound CID-keyed Type 1 decoding by the data section
- Bound the allocations a codestream header can ask for
- Fail on palettes the decoder cannot apply instead of panicking
- Order a tile's packets after its precincts are bounded
- Validate Type 4 programs at parse time and follow PostScript operator semantics
- Compile each referenced sub-function once per function
- Bound the triangles a mesh shading decodes to
- Size Type 5 mesh rows by the stream, not VerticesPerRow
- Give a tall mesh triangle one row-index entry
- Continue a patch from the flagged corner of the previous one
- Skip a Type 1 shading whose function evaluates nowhere
- Report a malformed shading function once, not per evaluation
- **breaking** Chain InterpError to its parser error and drop dead variants
- Read page boxes, UserUnit and Rotate through references and reals
- Take sc/scn components from the top of the operand stack
- Decode #xx escapes in content-stream names
- End inline-image parameters only at a whole ID keyword
- Walk each form once in the page prescan
- Read a tiling pattern's PaintType as an enum and say why one is skipped
- **breaking** Report a prefetch thread that cannot start instead of panicking
- Read an indirect /NeedsRendering and tidy the lexer and example
- Balance q/Q within nested content streams and bound q depth
- Draw annotations in the page's vector antialiasing mode
- Stroke a negative line width as its magnitude
- Warn when PDF_RASTER_AA_FILL_THRESHOLD does not parse
- Start annotation appearances without the page's text clip
- Print an oversized-page error once and name tiled rendering
- Match the face index when reusing an in-memory program
- Select the coverage subtable with the program's own rule
- Report the coverage of a format 0 Unicode subtable
- Validate the ICC, composite and soft-mask records
- Bound blit source and page buffers before launch
- Return errors for malformed CMYK input to GpuCtx::icc_cmyk_to_rgb
- Reject invalid flags instead of benchmarking the defaults
- Refuse an existing --ram-path instead of deleting it on exit
- Return from main instead of process::exit so the RAM dir is removed
- Refuse --jpeg, --jpegcmyk and --tiff at startup
- Write --singlefile output without a page number
- **breaking** Decode archive pages lazily instead of all before returning
- Read free memory on the first RAM spill check
- Build the fuzz targets against the narrowed and non-exhaustive API
- **breaking** Report a page's resolution once, as pixels per physical inch

### Chores

- Clear clippy lints in the test modules
- Clear the clippy 1.99 lints in test targets
- Drop the benchmark scripts of the retired package name
- Drop package.homepage from the manifests
- Add a typos configuration for PDF and font terms
- Drop duplicate .gitignore entries and correct a deny.toml note
- Release v2.0.0

### Documentation

- Describe the parser crate and the JBIG2/CCITT forks
- Describe font resolution — substitutes, bundled faces, CMaps, scripts, vertical writing
- Current interp module tree, groups, soft masks, tiling lattice
- Describe the parser's recovery, header base, filters and page-tree probing
- List PageDiagnostics::missing_fonts in the API reference
- Unreleased block for the next major release
- Colour spaces, ICC compilation, transfer functions and compiled PDF functions
- Optional content, annotations and the render purpose in the unreleased block
- List the Lab colour space module
- Open each fork README with its provenance
- Mark the bench results and the Huffman post-mortem historical
- Bring the API reference in line with the current crate
- Correct the CLI reference against the clap definitions
- Document the page raster and image decode size limits
- Fix build and install advice, add the session API
- Mark every Benchmarks table historical and fix its claims
- Summarise unreleased work and correct the build and GPU notes
- Feed Tesseract raw pixels through set_frame
- Encode LLM-vision pages with encode_for_gcv
- Add READMEs for the public crates and fix two descriptions
- Complete the v2.0.0 notes and plan print and fax
- Plan text shaping for substituted fonts
- Describe the newly synthesised annotation appearances
- List the build, run-time and comparison dependencies
- Drop the knockout-group known issue
- Close moot phase items and correct stale phase claims
- Describe the page-tree descent without the removed hint stub
- Correct the benchmarking commands
- Describe the per-document font store and glyph cache
- List knockout groups, name every C dependency, drop cargo install
- Name the current page-renderer constructor
- Correct the Dictionary, EncryptedDocument and trailer docs
- State the image module's comments as mechanism
- Correct backend, feature and error statements against the code
- State the pattern, text and sampler invariants plainly
- State mechanism instead of the third-party sources in comments
- State what embeds the bundled fonts and CMaps
- State the encoding tables and text state without narration
- State the size limits on Image::new
- Correct the glyph cache and CFF charset comments
- State the Slang CLUT kernel's rounding accurately
- Repair intra-doc links broken by the render.rs split
- Describe the CMYK CLUT layout instead of naming an interp function
- State the path and scanner invariants without a reference renderer
- Keep public docs from linking private or feature-gated items
- Name the crate correctly in the crate-level example
- State InterpError, the interp types and the PageSet surface as they are
- RAM directory removal on failure, error chains and resource bounds
- Pin to v2.0.0 and state behaviour without release history
- Bring crate, module and SIMD descriptions in line with the code
- Present the v2.0.0 changes as the current release
- State ComicPages::len and list render_page_gray
- State that the JPEG and TIFF flags are refused at startup
- Record v2.0.0 in the release history
- Prep v2.0.0 release notes

### Features

- Grid-fit the TrueType programs whose glyphs need it
- Read CID-keyed Type 1 fonts
- Render CID-keyed Type 1 programs
- Draw a non-embedded font with a substitute of its class
- Add a process-ink DeviceCMYK → sRGB model
- Convert DeviceCMYK through the process-ink model everywhere
- Match the CUDA profile-free CMYK kernel to color::cmyk
- Stroke glyph outlines in text render modes 1, 2, 5 and 6
- Honour ExtGState soft masks
- Paint shading patterns, with Background, as fills and strokes
- Honour a shading pattern's ExtGState
- Compile the base-14 substitute faces into the binary
- Predefined CJK CMaps, mixed-width codespaces, usecmap and byte-oriented CMap streams
- Substitute installed CJK, Arabic and Thai faces by script, and map CIDs through Unicode
- Vertical writing mode for composite fonts
- Interpolate magnified and rotated images bilinearly
- Accept abbreviated filter names on every stream and decode BrotliDecode
- Report skipped content streams in PageDiagnostics and fail them under strict
- Search the directories RROCKET_FONT_DIR names for fonts
- Place glyph bitmaps to a quarter pixel horizontally
- Implement the optional content model and a render purpose
- Report a document's form type and warn on dynamic XFA
- Synthesise appearances for markup annotations without /AP /N
- Synthesise form field widget appearances
- Decrypt Standard-security-handler documents in process
- Convert a JPX image through the ICC profile of its colr box
- Report an image drawn from a short stream as a partial failure
- Name HTJ2K in the diagnostic of a refused CAP codestream
- Page geometry query, region render and cancellation
- Make --hide-annotations hide annotations
- Make --aa and --aaVector switch antialiasing
- Render at separate horizontal and vertical scales
- Make the crop and scale-to flags work
- **breaking** Make the public types non-exhaustive
- Report content streams that decode only in part
- Draw characters a substitute lacks from any installed face
- Add SessionConfig::font_dirs and per-library font caches
- Bundle Noto fallback faces for non-CJK scripts
- Composite each object of a knockout group with its initial backdrop
- Paint a page that can blend as an isolated page group
- Draw /LE line endings on synthesised Line and PolyLine
- Synthesise FreeText appearances
- Draw pop-ups only when open, synthesising open ones
- Turn synthesised widget appearances by /MK /R
- Show the rich text value /RV of a synthesised text field
- Set synthesised appearance text through the /DA font's encoding
- **breaking** Mark ComicOptions and ComicError non-exhaustive
- Read the array destination form of bfrange
- **breaking** Mark the resource and token types non-exhaustive
- **breaking** Make PageView non-exhaustive
- Cancel the batch entry points through RasterOptions::cancel
- **breaking** Give BackendPolicy's FromStr a real error type
- **breaking** Make OpenOptions non-exhaustive with a constructor

### Other

- Group the pattern import with the other imports
- Vendor hayro-ccitt as a local fork in crates/ccitt
- Vendor hayro-jbig2 as a local fork in crates/jbig2
- Run the integration suites, vendored decoder suites and bench check
- Run cargo deny on dependency changes and weekly
- Track instruction counts against the last release weekly
- Configure ruff, pylint and mypy for the repository scripts
- Test and lint the colour, encode and comic crates; check spelling
- Share the fuzz build cache's flags; compare a release against its predecessor
- Drop the unused colour dependency of font and pdf_bridge
- Update log to 0.4.35 and rustix to 1.1.6
- Update fearless_simd to 1.2.0 for the JBIG2 and JPEG 2000 forks
- Turn off clippy's redundant_pub_crate in favour of rustc's unreachable_pub

### Performance

- Borrow function dictionaries instead of cloning them
- Resolve each resource category once per resource context
- List post-table glyph names in linear time
- Resolve each font once per document, not once per page
- Share glyph bitmaps across the pages of a document
- Decode each JBIG2Globals stream once per document
- Parse a program's outline tables once, not once per glyph
- Decide transfer identity once per paint, not per span
- Snapshot only the painted object under a soft mask
- Bound a transparency group to its region and reuse its bitmap
- Decode each image XObject once per page
- Apply /Decode through a 256-entry table per component
- Compile PDF functions once and evaluate by arithmetic
- Compile ICCBased fill conversions once per document
- Resolve each page-tree node's /Kids once in get_pages
- Check page and annotation JavaScript per rendered page, not at open
- Parse each Type 3 CharProc once
- Resolve shadings and tiling cells once per page
- Decode a repeated inline image once per page
- Port upstream SIMD sample conversion and logging removal
- Cache the coverage of d1 Type 3 glyphs
- Visit only the mesh triangles that can meet a fill
- Resolve optional-content group states once per document
- Read short raw image data without a padded input copy
- Composite a transparency group back in runs, not pixel by pixel
- Test marked-content visibility in constant time
- Composite image rows in runs, not sample by sample
- Borrow the font name of a text-show operator instead of copying it
- **breaking** Resolve an object without copying it
- Move a decoded tar or 7z entry out instead of copying it
- Name a failed image only when a failure is recorded
- Classify a prescanned image's filter without owning its name
- **breaking** Borrow a font resource entry instead of copying it
- Look up fallback glyphs without per-call allocations
- Borrow CFF and Type 1 glyph names instead of copying them
- **breaking** Share the font and pattern names across saved graphics states
- **breaking** Borrow content-stream operands from the stream

### Refactor

- Move the CID-keyed Type 1 tests to src/tests
- Simplify the shading-pattern, tiling and image-reduction changes
- Drop the pipe's soft-mask plane and knockout state
- Keep the GPU CMYK CLUT with the profile's conversion
- Delete the unused raster::image module
- Delete the unused band-parallel fill
- Delete the unused GraphicsState and StateStack
- Use the shared luminosity helper for soft masks
- Hold the group's backdrop and knockout flag together
- Gather annotation appearance code into one module
- Share tool invocation and one-page PDF assembly
- Share the fixture font scaffolding in the generator
- Share the hex-digit decoder between hex strings and ASCIIHexDecode
- Remove the unused advise_willneed hint
- **breaking** Return linearization hints as an Option
- Share the array, opacity and markup-text readers
- Parse an image's filter chain once per decode
- Split the image codecs into one module per codec
- Share the CCITT/JBIG2 dimension parsing and PDF assembly
- Advance Type 3 text through the shared text helpers
- Share the image memo's budgeted insert
- **breaking** Remove the unused overprint fields of PipeState
- **breaking** Remove the unused soft-mask extraction from transparency groups
- Composite every span through one bitmap-span helper and one clip-run walk
- **breaking** Take an Rgb8 bitmap in gouraud_triangle_fill
- Drop flatten_path's unused matrix and fill alpha with slice::fill
- Parse the embedded font program once, into the descriptor
- Drop dead font-encoding state and share dictionary lookups
- Split the code → glyph resolution out of the font cache
- Split resources::font by font type
- Build the embedded CMap and Noto tables with a macro
- Split mesh-stream decoding out of the shading module
- Resolve Type 0 interval arrays once at compile time
- Drop the unused ICCBased depth argument and correct colour-space notes
- Keep the CMYK CLUT bake with the ICC conversion it serves
- Share the numeric and form readers of the resource layer
- Resolve /Annots and inherited /Resources through the shared helpers
- Make the operator dispatch exhaustive
- Share the page renderer's rectangle, clip and scale helpers
- Split the page renderer into focused modules
- Split render.rs into focused modules
- Mask the glyph x-fraction with a typed constant
- Drop RasterSession's unread vaapi_device field
- **breaking** Name the saturating rounding helpers by what they do
- Take the clip rectangle through one renderer helper
- **breaking** Narrow public surface that nothing outside its crate reaches

### Testing

- Synthetic hint-assembled TrueType and CID-keyed Type 1 fixtures
- Render hint-assembled TrueType and CID-keyed Type 1 end to end
- Images honour the constant fill alpha
- Follow the process-ink K corner in DeviceN tests; clear new lints
- Inline image colour spaces and image blend modes end to end
- Add pdfium as a reference renderer
- Render ICCBased gamma-1.8 images end to end
- Per-page latency against pdfium, measured like for like
- Replace the dormant golden harness with an end-to-end suite
- Add parser, filter, decrypt, content, image, font, CMap and function targets
- Score localized loss, report size mismatches, sweep directories
- Run pdfium's test corpus as QA input
- Pin the one-pixel hairline of a zero-width rectangle
- Add a parse-only target for the cross-reference reader
- Pin the palette of one-bit Indexed bilevel images
- Cover the synthesised push-button caption
- Share the render, sampling and page-tree helpers; tighten weak assertions
- Expect the decoder's sample limit to refuse an oversized JPX codestream
- Use a last-byte mismatch the spell checker accepts

## [1.5.0] - 2026-10-24

### Bug Fixes

- Composite transparency groups at their own device position
- Evaluate a shading Function given as an array of functions
- Convert shading colours through the resolved colour space
- Interpret the line width and dash array in user space
- Place WinAnsi 0x80-0x9F glyphs in Unicode-cmap TrueType fonts
- Clear the clippy --tests debt in render, interp and rasterrocket
- Paint every intersection's own cells in the AA scanline walk
- Antialias image blits along path-clip edges
- Resolve an inline image's /CS name through the ColorSpace resources
- Check JPEG page dimensions before decoding
- Tokenize << >> dictionaries in content streams as operands
- Reject xref stream /W widths that are negative or wider than u64
- Keep the xref cursor in bounds when a table ends mid-entry
- Drop xref entries whose fields overflow their type
- Bound array and dictionary nesting depth
- Reject inf/NaN spellings and saturate out-of-range reals
- Decode images whose filter chain ends in LZW, ASCII85, ASCIIHex or RunLength
- Apply /Decode to JBIG2 and CCITT samples and to soft masks
- Re-read a Group 4 CCITT stream byte-aligned when unaligned stops short
- Double-buffer the synthetic Phase 2 sync kernel
- Load Type 1 programs with unknown encodings or headers
- Keep outlines of fonts that lack horizontal metrics
- Keep a Type 1 procedure's closing brace after a one-byte token
- Crop to the pixels whose centres the page quad spans
- Walk AA spans like the CPU scanline walk in the aa_fill kernel

### Chores

- Drop the nvjpeg-gpu feature, which no cfg reads
- Inherit the workspace lints and clear every finding
- Vendor read-fonts 0.41.0 and skrifa 0.44.0 as local forks
- Release v1.5.0

### Documentation

- Bring README, ARCHITECTURE, ROADMAP and API reference up to v1.4.1
- State why the crate allows unsafe code
- Camera-capture cleanup in README, API, CLI and architecture
- Document rasterrocket-camera and the CLI cleanup flags
- Prep v1.5.0 release notes

### Features

- Skip an undecodable image instead of failing its page
- Select the Vulkan device with --vulkan-device
- Rank equally typed devices by memory, then PCI address
- Probe render nodes for JPEG decode instead of assuming renderD128
- Snap lone axis-aligned quadrilateral fills to pixel boundaries
- Page-quad rectification, spread split and dewarp stages
- RasterOptions::camera and RenderedPage::spread_half
- --rectify, --dewarp and --split-spreads
- Parse font programs with the read-fonts/skrifa forks and rasterise glyphs in-crate
- Extract the camera stages into rasterrocket-camera

### Other

- Build for a generic CPU so cached artifacts work on every runner
- Check the vendored JPEG 2000 fork against upstream weekly
- Interleave nvJPEG2000 RGB planes through as_chunks_mut
- Expect too_many_arguments on decode_dct for every feature set that trips it
- Gate Resources::image's argument-count expectation exactly
- Rustfmt the AA top-edge regression test
- Lint and test the parser crate
- Clear the clippy findings in the staging tests
- Ci, docs: drop FreeType from CI and documentation

No job installs libfreetype6-dev any more, and the aarch64 cross-check
builds rasterrocket without the removed `bundled` feature or
LIBZ_SYS_STATIC (the cross C toolchain stays for vendored libdeflate).
CI now runs the font crate tests, its clippy (lib and tests), and the
upstream suites of the vendored read-fonts / skrifa forks.

README's security notes, ARCHITECTURE's font crate section (plus a
section on the new forks), the InterpError listing in the API reference
and the deny.toml advisory note describe the pure-Rust font path.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Rustfmt the staging test pattern
- Test and lint rasterrocket-camera

### Performance

- Write each blit output pixel with one 32-bit store
- Queue GPU work on a per-thread stream
- Download page-buffer rows and fill coverage through pinned staging
- Keep the NPP rotate device buffers across rotations
- Copy device ranges of 256 KiB or less straight to pageable memory
- Deinterleave NEON CMYK pixels in registers
- Vectorise the NEON rotate bilinear blend
- Composite short AA spans as one masked AVX-512 block
- Read files under 256 KiB into memory instead of mapping them
- Reduce masked JPX images and sample masks at their own resolution
- Fuse the DC level shift into the u8 conversion for one component
- Record JPEG Phase 1 in the first Phase 2 page
- Converge JPEG Phase 2 on workgroup boundaries; cap its passes
- Resolve JPEG Phase 2 in lane order from an exact re-decode memo
- Bound JPEG Phase 2 re-decodes per workgroup with CPU fallback
- Use a constant 512-bit JPEG subsequence size
- Run single-threaded with no dependencies

### Refactor

- Move BackendPolicy and SessionConfig into a config module
- Move the huffman dispatch tests into their own files
- Pass image decoders through one ImageDecodeCtx
- Drive the in-crate font engine; renderer construction is infallible
- Move camera cleanup out of the rasterrocket API into the CLI

### Testing

- Synthetic camera captures of real fixture pages
- Benchmark the parallel-Huffman decode against the CPU walk
- No input panics any stage

## [1.4.1] - 2026-10-23

### Bug Fixes

- Decode YCCK JPEGs, read CMYK JPEG samples as ink, honour /Decode
- Resolve indirect /Filter and /DecodeParms when loading a stream

### Chores

- Release v1.4.1

### Documentation

- Prep v1.4.1 release notes

### Features

- Decode JPXDecode in pure Rust, at the resolution it is drawn

### Other

- October sweep (hayro-ccitt 0.4, zip 9, sevenz-rust2 0.24, vello_cpu 0.3)
- Vendor hayro-jpeg2000 as a local fork in crates/jpeg2000
- Keep the vendored crate out of cargo-release

### Performance

- Cut memory passes in the IDWT, MCT and coefficient reset
- Hand a whole-image IDWT output to the channel without copying
- Fuse inverse MCT into 8-bit output; keep masked JPX at full size

### Refactor

- Decode every CCITT mode through hayro-ccitt; honour DecodeParms

### Testing

- Skip the JPEG decoder's CUDA tests when no device is present

## [1.4.0] - 2026-10-22

### Bug Fixes

- Clear the clippy lints CI checks but the hook did not
- Apply the tint transform to Separation images
- Honour the clip region when blitting images
- Skip GPU Huffman dispatch for multi-component JPEG streams
- Clear pedantic clippy findings under gpu-jpeg-huffman,vulkan --tests
- Intersect AA fill coverage with path clips
- Terminate the AA span walk on a row that ends inside
- Clear the clippy lints new in Rust 1.99
- Make GPU fills byte-identical to the CPU rasteriser

### Chores

- Release v1.4.0

### Documentation

- Describe the current CMYK matrix kernel
- Fix package name and add gpu-jpeg-huffman pointer to parity test header
- Remove stale plan/version references from feature doc comments
- Describe what gpu-jpeg-huffman actually does
- Prep v1.4.0 release notes

### Features

- Log the chosen Vulkan device and the Auto backend outcome

### Other

- Run gpu-jpeg-huffman tests and clippy in CI

### Performance

- Propagate JPEG Phase 2 to a fixpoint per workgroup on-device
- Replace the pre-VBMI SIMD idioms on four CPU hot paths
- Ship the GPU AA fill dormant

### Refactor

- Remove stale plan references from parallel-Huffman kernel comments
- Rename HUFFMAN_PHASE1_THREADS to HUFFMAN_THREADS
- Remove stale plan references from huffman dispatch comments
- Remove stale plan references from the adversarial-corpus doc
- Expose the AA fill's geometry and compositing stages

### Testing

- Accept byte bodies in make_doc_with_objects
- Pin the mixed-codeword-length Phase 2 outcome
- Add a pdf-oxide reference and render pdftoppm's CropBox

## [1.3.0] - 2026-09-15

### Bug Fixes

- Pass a pixel-space row to render_aa_line in the AA fill loop
- Emit tile records to every column left of the segment
- Stop saturating Exclusion's product and preserve white under ColorBurn
- Pre-fill the NPP rotate destination with white
- Repair fixture paths that broke the gpu-validation test build
- Correct the IDCT colour kernel's transform, dequant indexing, and precision
- Make the AA fast path's div255 exact, matching the general path
- Test antialiased path clips in the space the scanner was built in
- Clip GPU coverage spans to the active clip region
- Clamp the composite blend before the narrowing cast
- Correct mono glyph blitting on clipped, short, and aarch64 inputs
- Validate CLUT table length at the icc_cmyk_to_rgb_cpu boundary
- Clamp the bilinear footprint to the image edge in deskew rotate
- Pack the quantisation tables JPEG components actually reference
- Round the CLUT output like the CPU fallback
- Repair doctest imports broken by the package rename
- Pack the MCU schedule with dispatch-codebook indices
- Keep the oracle's boundary snapshot across decode errors
- Skip Huffman codeword bits when rebuilding coefficients from GPU symbols
- Sync JPEG Phase 2 by re-decode propagation instead of symbol advance
- Compute tile_fill edge coverage as the exact clipped-trapezoid integral
- Implement TIFF predictor 2; fail loudly on out-of-cap predictor params
- Harden the JPEG walkers against truncation, restarts, and hostile symbols
- Correct the even-odd coverage fold; validate tile_fill inputs
- Detect stalled Phase 2 chains; dedupe the JPEG dispatch pipeline
- Make cache-feature CUDA renders byte-identical to the CPU path
- Clear the clippy lints the 1.98 toolchain added

### Chores

- Update semver-compatible dependencies
- Delete the dead simd-avx512 feature flag
- Gate the two publishable crates with publish = false
- Release v1.3.0

### Documentation

- Record the dependency sweep and two findings it surfaced in ROADMAP
- Glyph cache is wired up; record the measured result
- Record the JPEG Phase 2 propagation rework in the roadmap
- Correct stale claims across the documentation set
- State the real CUDA version range instead of "CUDA 12 or 13"
- Record the cache-feature render divergence in the open-items list
- Prep v1.3.0 release notes

### Features

- CPU oracle for JPEG Phase 2 re-decode propagation

### Other

- Upgrade png 0.17 -> 0.18
- Pin cudarc to the CUDA 13.3 driver-API binding
- Upgrade weezl 0.1 -> 0.2 and quick_cache 0.6 -> 0.7
- Upgrade fax 0.2 -> 0.3 and drop the u16 CCITT dimension ceiling
- Upgrade vello_cpu 0.0.7 -> 0.0.9
- Monthly sweep — moxcms 0.9, base64 0.23, zip 8, vello_cpu 0.2
- Drop three dependencies no crate actually uses
- Bump flate2, libdeflater, log, clap, and moxcms

### Performance

- Pick the PNG row filter adaptively instead of always Paeth
- Consult the glyph cache instead of re-rasterizing every glyph
- Narrow the AA buffer clear and stop bypassing the SIMD tiers
- 15-bit fixed-point luma + SSE4.1 tier for rgb_to_gray
- Vector interleave in aa_coverage_span; reuse the AA shape scratch
- Dispatch the PNG predictor per row instead of per byte
- Splice clean runs in JPEG byte-unstuffing
- Stop uploading zero-filled output buffers over PCIe

### Refactor

- Narrow unreachable pub items to pub(crate) and enforce the lint
- Harden the gray kernel gates; share the coverage interleave tail

### Testing

- Pin tile-fill right-edge boundary and solid-pixel parity vs aa_fill_cpu
- Exercise non-zero byte_x0 in every SIMD coverage tier
- Call the AVX-512 CMYK kernel directly with random chunks
- Execute the NEON deskew rotate kernel in CI with a scalar parity pin
- Ignore the multi-component phase-4 tests pending robust phase-2 sync
- Point the bench harnesses at the binary that actually exists

## [1.2.0] - 2026-06-07

### Bug Fixes

- Guard image dimensions before codec allocation (decode-bomb)
- Cap per-entry decompressed size (decompression bomb)
- Comic path exits non-zero on partial failure; spill + upfront format reject
- Clean errors for encrypted/empty embedded PDFs and Windows-path entries
- Guard TIFF dimensions before decode; doc open_session_from_bytes

### Chores

- Release v1.2.0

### Documentation

- Document comic-archive input + raster_pdf_from_bytes (v1.2.0)
- Regenerate CHANGELOG.md for v1.2.0

### Features

- Scaffold rasterrocket-comic crate
- ComicError, ComicOptions, and public skeleton
- Natural-sort page ordering + image-file filter
- Image decode front door (JPEG/PNG/WebP/TIFF) -> grayscale
- Archive trait + ZIP/7z/TAR impls + .cbr error dispatch
- In-memory PDF render entry points (raster_pdf_from_bytes)
- Wire open_comic with image + embedded-PDF content routing
- Dispatch comic archives (.cbz/.cb7/.cbt) to the comic path

### Other

- Comic-archive (.cbz/.cb7/.cbt) OCR-input pipeline

### Refactor

- Extract shared RenderedPage constructor + dimension guard

## [1.1.1] - 2026-05-25

### Bug Fixes

- Correct page /Rotate 90/180/270 to not horizontally mirror

### Chores

- Default publish=false (GitHub-only distribution)
- Add deny.toml — pin the cargo-deny license allow-list
- Release v1.1.1

### Documentation

- Prep v1.1.1 release notes

### Refactor

- Drop the --cropbox flag

## [1.1.0] - 2026-05-18

### Chores

- Release v1.1.0

### Documentation

- Wire wiki + ROADMAP to the built-in GCV helper
- Prep v1.1.0 release notes
- Scrub machine-specific path from lazy_session comment

### Features

- Add jpeg_gray L8 JPEG codec
- GcvBudget/GcvImage/GcvError types
- Deterministic encode_for_gcv fitting algorithm
- Re-export encode_for_gcv at crate root

### Other

- Reject empty bitmaps in jpeg_gray; drop lossy as-casts
- Treat oversized-side candidates as Unfittable, not codec error
- Fix inaccurate crate-doc paragraph and pre-existing broken intra-doc link
- Fix GCV setup deps, clarify intro snippet, note page_to_base64_jpeg origin
- Tighten proxy test residue coverage and unify fixture byte
- Drop redundant full-raster copies on the encode hot path

### Testing

- Lock base64_len proxy == actual encoded length
- Close mutation-testing gaps in downscale + stride dispatch

## [1.0.3] - 2026-05-16

### Bug Fixes

- Guard destination bounds in axis-aligned image blit
- Surface image-decode failures instead of silent blank pages
- Consume JBIG2/CCITT SMask samples as direct alpha (no stencil invert)
- Dedupe unsupported-operator warnings per page
- Cap aggregate decompressed page-content size; fix tokenizer infinite loop
- Isolate per-page panics; correct render_channel contract docs
- Wire GPU features to the internal rasterrocket-gpu crate
- Correct CTM concatenation order for cm and form-XObject matrix
- Apply page-box origin to the initial CTM
- Reclaim GPU decoders via RAII guard so unwind doesn't leak them
- Inherit MediaBox/CropBox/Rotate; clamp CropBox to MediaBox
- Correct 1-bpc raw stencil mask polarity so dense JBIG2 DeviceGray pages aren't inverted
- Scan for endstream when /Length is indirect so text/vector PDFs aren't silently blank
- Index CIDFont glyphs by resolved GID so PDF 1.5 CFF text isn't blank
- Expand /Contents indirect-ref-to-array so pages aren't blank
- Select Mac/Symbol cmap for symbolic TrueType subsets so scanned-book deep pages aren't blank
- Resolve explicit /Mask (§8.9.6.3/§8.9.6.4) so JPXDecode pages with /Mask aren't dark/inverted
- Decode chained image filters so ASCII85+CCITTFax scanned pages aren't blank
- Evaluate Type-4 PostScript calculator functions so Separation-tint pages aren't blank
- Resolve simple Type1/CFF glyphs by name via font charset, not code-identity/Unicode-cmap
- Resolve indirect /W and /DW in CIDFont width extraction
- Accurate diagnostics + xref repair for empty/non-PDF/truncated input
- Render JavaScript-bearing PDFs with a warning instead of refusing to open
- Parse inline-image DecodeParms dictionary so CCITTFax G3-1D ImageMask pages render
- Decode CMYK JPEG2000 via raw components so JPX-CMYK pages render

### Chores

- Gitignore /qa/ alongside /audit/ for private QA artifacts
- Fix stale flate_bench example crate path
- Release v1.0.3

### Documentation

- Document hardening posture + native-FFI trust boundary
- Refresh README/ROADMAP/api-reference for the v1.0.2 remediation
- Regenerate CHANGELOG.md for v1.0.3

### Features

- Per-page work watchdog (op budget + deadline + form-depth cap)
- Qpdf-assisted decryption of owned encrypted PDFs, with liability gate

### Other

- Exclude qa/ from cargo workspace (private QA driver)
- Image blit — authoritative stride, dedup guard, general-path parity
- Blit_image — surface decoded-but-unrenderable images as decode errors
- Smask bitonal arms — fail loudly on short CCITT/JBIG2 SMask
- Unknown-op dedup — bound the warned-set against adversarial input
- Tokenizer skip paths loop, not recurse — kill residual stack-overflow DoS
- Close render_channel setup-panic silent-loss; fix stale AssertUnwindSafe doc
- Replace irrefutable if-let with expect_err in panic-isolation test
- Ctm form-XObject — restore §8.10.1 premultiply order
- Page-box-origin initial-CTM — testable helper + loud malformed-box recovery
- Decoder-reclaim lend window — close FIX-07c partial-move leak
- Page-box-inherit DoS+overflow — loud cyclic/Parent, finite box, Rotate warn
- Watchdog tiling-pattern escape — share the per-page budget across child renderers
- Stencil-mask polarity — honest WHY + dedup + loud bpc/Decode
- Endstream-scan false-match + DoS bound — anchor on EOL+endobj, fail loud
- Cid-gid by-gid path — hostile OOB-CID guard + dispatch test
- Page-contents array — loud-skip non-stream elements + §7.8.2 separator robustness
- Symbolic-cmap test region — clippy --tests clean by fixing, not suppressing
- Explicit-mask edge cases — loud-graceful min>max, release-safe Mask guard, no silent GPU skip
- Decrypt qpdf-spawn — abs-path arg-injection fix, single-open hot path, empty-output guard, 0600 temp test
- Chained-filter DoS — bound chain length, aggregate size, LZW bomb
- Type4-fn evaluator — cap parse/exec recursion, operand stack, and reject non-finite output
- Name-gid base-encoding tables — restore 17 PDF App. D.2 slots dropped to .notdef
- Cid-widths inner-W indirect refs — resolve every /W element + cap range expansion
- Xref-recovery synthetic-root — last-written /Catalog wins, not HashMap-order
- Js-detect AA accuracy — flag /AA only on a genuine /S /JavaScript sub-action
- Clippy-clean test code (interp + pdf_raster --tests)
- Cap total raster area to close within-per-side-limit alloc DoS
- Cargo fmt (post-H4.5 raster-cap + fuzz-harness)
- Detect page-level and annotation JavaScript entry points
- Align gpu-validation JPEG-oracle dispatch gate with its consumers
- Pin resolve_image backend type in the prefetch leaf call

### Refactor

- Simplify rasterrocket-parser (pdf) crate
- Simplify rasterrocket-interp crate
- Simplify rasterrocket-font crate
- Simplify rasterrocket (pdf_raster) crate

### Testing

- Bounded decoder property/fuzz harness for malformed-input invariant
- Skip lazy_session tests cleanly when private corpus absent

## [1.0.2] - 2026-05-13

### Bug Fixes

- Correct JBIG2 pixel-buffer overrun and smask alpha blending
- ImageMask Decode=[1,0] inversion, DCT SMask support, CMYK accuracy test
- JPX embedded alpha preserved, non-mask Decode array applied
- Fix gray SMask blend reads wrong dst channels; extract blend_u8 helper
- Harden decode_smask_dct and correct test reference values
- Harden parse_decode and apply_decode; avoid 8-bpc copy on identity

### Chores

- Release v1.0.2

### Documentation

- Prep v1.0.2 release notes

## [1.0.1] - 2026-05-13

### Bug Fixes

- Add version = "1.0" to optional gpu path deps in rasterrocket-interp and rasterrocket
- Resolve clippy warnings in args.rs (match wildcard, clone_from)
- Remove version from optional gpu dep (publish = false; not on crates.io)
- Remove self-referential dev-deps that block crates.io upload
- Update gpu:: → rasterrocket_gpu:: in bin and integration tests

### Chores

- Rename repo to rasterrocket, enable crates.io publish
- Rename to rasterrocket-color, add crates.io metadata
- Rename to rasterrocket-render, add crates.io metadata
- Rename to rasterrocket-encode, add crates.io metadata
- Rename to rasterrocket-font, add crates.io metadata
- Rename to rasterrocket-parser, add crates.io metadata
- Rename to rasterrocket-interp, update dep aliases
- Rename to rasterrocket, update dep aliases
- Rename to rasterrocket-cli, binary name rasterrocket
- Mark gpu, pdf_bridge, bench as publish = false
- Rename pdf-raster → rasterrocket in source comments and string literals
- Sweep all stale pdf_raster / pdf_interp / pdf-raster name references
- Rename CLI binary from rasterrocket to rrocket
- Rename gpu crate to rasterrocket-gpu; fix CI package names; add GPU feature stubs
- Update Cargo.lock after removing self-referential dev-deps
- Mark internal crates publish = false; yank from crates.io
- Release v1.0.1

### Documentation

- Update ARCHITECTURE.md for v1.0.0 — pdf crate, libdeflate, session API, module paths
- Rename pdf-raster → rasterrocket throughout all documentation
- Rename pdf-raster → rasterrocket
- Clarify two-crate public surface; update README crate map and descriptions
- Prep v1.0.1 release notes

## [1.0.0] - 2026-05-13

### Bug Fixes

- Apply tint to PaintType 2 tiling patterns
- Hoist samples.len() i64 conversion in test helper
- Make Phase 1+2 `n` per-region, not per-walk
- Phase 4 binding-slot mismatch + cross-stage barrier
- Hardening pass on B5/B6/B7 — qtable indexing, subsampling gate, loud errors
- Second hardening pass — CUDA kernel stub, quant-selector gate, overflow, test accuracy
- Multi-pass review — threshold, grayscale cs, failed-init sentinel, kernel guards, wire-value pin, luma-table selection, bench fixes
- Snapshot block_in_mcu/z_in_block post-rotation, not pre-rotation
- Guard and widen block_idx arithmetic against u32 overflow
- Require nxt decoded at least one symbol before accepting sync
- Prevent signed i32 overflow in idct_1d fixed-point multiplications
- Vulkan implies gpu-jpeg-huffman in pdf_interp + pdf_raster
- Avoid SIGPIPE under pipefail in Vulkan ICD detection
- Restore missing #[test] on raster_options_with_pages_none_is_valid
- Make deskew::detect and deskew::rotate pub(crate) to stop leaking raster::Bitmap
- Gate BackendPolicy::ForceVaapi on #[cfg(feature="vaapi")]
- Mark SessionConfig #[non_exhaustive] to handle feature-gated prefetch field
- Suppress unnecessary_wraps on rotate_inplace, pub(crate) → pub on rotate_cpu in private module

### Chores

- Commit bench data, wiki pages, ignore __pycache__
- Release v1.0.0

### Documentation

- Replace stale Phase 1/2 refs in build_adjusts
- Cross-reference §8.9.6 in blit_image Mask arms
- Refresh module + variant docs post-ICC/Separation
- Pin TransferSet.device_n shape rationale
- Reframe scale-kernel deferral as Phase 10 task 4
- Note Phase 8 Phase A shipped as OSS artifact
- Update Vulkan docs — parallel-Huffman JPEG wired in, not CPU-fallback
- Fix ocr_from_frame footgun in README snippet, add OCR wiki links
- Replace ocr_from_frame footgun with wiki link in crate doc
- Expand release_gpu_decoders doc with pool.broadcast example, no-op note, and Panics
- Update api-reference.md for all pre-1.0 API cleanup changes
- Move benchmarks to GitHub wiki
- Update README for v1.0.0 — version tag, What's new, bench table
- Update getting-started for v1.0.0 — tags, RasterOptions, suggested_dpi fix
- Fix api-reference — move suggested_dpi to PageDiagnostics, remove stale RenderedPage method
- Update Benchmarks wiki — v1.0.0 tool version, v0.9.1 five-mode results, extended regression history
- Add v1.0.0 release section to ROADMAP
- Fix suggested_dpi prose in getting-started; add parallel-Huffman post-mortem wiki page
- Prep v1.0.0 release notes

### Features

- Decode Type 0 sample streams, clip to Range
- Add ColorSpace taxonomy for gstate tracking
- Add fill/stroke_color_space slots
- Plumb cs/CS operators into gstate color_space slots
- ColorSpace::convert_to_rgb tint → sRGB
- Route uncoloured-pattern tints through ColorSpace
- Store lookup_id on Indexed variant
- Wire ICC CLUT through IccBased convert_to_rgb
- Wire eval_function into Separation tint
- Scaffold module + error taxonomy behind gpu-jpeg-huffman
- 32-bit BE bitstream packer
- 2-tier quick+full codetable builder
- Scalar CPU reference decoder
- Implement upload_async + download_async on the trait
- ScanParams + record_scan trait method (API-only)
- Blelloch exclusive scan kernel + CUDA dispatch
- Record_scan + cross-backend bit-identity tests
- Phase 1 intra-sequence-sync kernel + CUDA dispatcher
- Record_huffman + cross-backend Phase 1 parity tests
- Phase 2 inter-sync kernel + CUDA + Vulkan dispatchers
- Phase 3 wires Blelloch scan over symbol counts
- Phase 4 re-decode + write; end-to-end on CUDA + Vulkan
- Phase 4 typed decode_status surface
- JpegPreparedInput wraps CPU pre-pass for GPU dispatch
- Retain DC codebooks for the on-GPU bitstream walker
- CPU oracle for the JPEG-framed symbol stream
- JPEG-framed HuffmanPhase variants + params surface
- Slang jpeg_phase1_intra_sync with real JPEG framing
- CUDA jpeg_phase1_intra_sync mirror + expanded Phase4FailureKind
- B2d — JPEG Phase 1 dispatch + oracle parity on real JPEG
- B2e — JpegPhase2InterSync kernel + host dispatcher + parity tests
- B2f — JpegPhase4Redecode kernel + full 4-phase JPEG dispatcher + parity tests
- B3 — quality-aware subsequence size from qtable magnitude
- B4 — idct_dequant_colour Slang kernel (IDCT + dequant + YCbCr→RGB)
- B5/B6 — JpegGpuDecoder + IdctParams + IDCT kernel wiring
- Wire parallel-Huffman JPEG decoder into pdf_interp + pdf_raster
- Gpu-jpeg-huffman gate harness + aggregator
- Generic JpegGpuInit<T> + Vulkan TLS slot + ensure_jpeg_vk_huffman
- Add jpeg_vk field + set/take_jpeg_vk to PageRenderer
- Route lend/reclaim_decoders to Vulkan JPEG decoder when active
- V0.9.0 four-mode bench harness — CPU / nvJPEG / CUDA-Huffman / Vulkan-Huffman
- V0.9.1 five-mode bench harness + PDF_RASTER_HUFFMAN_THRESHOLD env override
- Impl Default for RasterOptions (dpi=300, all pages, no deskew)
- Add prescan_session; hide doc()/resolve_page()/prescan_page to stop leaking pdf::Document
- Add pub mod session grouping open_session/render_page_rgb/prescan_session
- Wire GPU Phases 1-4 parallel-Huffman into production decode path

### Other

- Remove unsafe get_unchecked from blit_image hot loop
- Pin PDF §8.9.6 mask-no-smask invariant in blit_image
- Tighten eval_sampled smell pass
- Cap tiling-pattern recursion depth
- Extract check_image_bytes_len for unit testability
- Clippy --fix sweep on test modules
- Kill remaining structural clippy lints on --tests
- Tighten clippy expects + AA_GAMMA test derivation
- Tighten pattern-tint test smells
- Wire DeviceN N=1 through tint fn
- Unify ICC-test tolerance + add blue + neutrality
- Tighten fast-path corpus + idioms
- Pre-existing clippy + idiom sweep
- Rename JpegGpuError::BackendError to ::Dispatch
- Tighten contract + 5 new edge-case tests
- Drop unused _is_ac param + tighten loop invariant
- Drop cargo-cult wrapping_sub + document caller contract
- Test-only module + 4 peek16 boundary tests
- Scan dedup + compile-time kernel-slot drift guard
- Simplify pass on A7 — dedup, derive, fail-modes, dead-code
- A7 hardening pass — overflow guard, fixture dedup, dead code
- A7b hardening pass — lift PHASE1_THREADS to backend::params
- A8 hardening pass — drop redundant guard + dead binding
- A9 hardening — dedup Phase 2 outcome + retry bound
- A11 hardening — dedup scan oracle + pin Phase 1+2 first
- A12 hardening — bounds-check writes + dedup decode + dedup scan
- RAII guard — accurate doc + #[must_use]
- Visitor pre-check + assert; lift validate_canonical_table
- A13 — defensive max_iters; drop unused Phase 4 arg; idiomatic vec_04
- Typed error mapping + SOS/SOF guard + drop ScanClass
- ZRL overflow, AC size cap, error context, dedup mcu_count
- Hard asserts on shift invariants + overflow-safe refill
- Dedup HuffmanParams validate helpers; clarify per-field docs
- JPEG kernel — cap DC category and AC size; pipeline structural tests
- Pin Phase4FailureKind discriminants at build time
- B2d hardening pass
- Baseline A/D/H results — Vulkan skipped (no ICD on bench machine)
- Full five-mode results — CUDA Huffman beats nvJPEG on 7/10, Vulkan Huffman flat vs CPU JPEG

### Refactor

- Collapse per-arg let-_ on kernel launch builders
- Use TransferLut::IDENTITY in test LUTs
- Share empty_doc helper across test modules
- Add TransferLut::INVERTED const, dedup test LUTs
- Thread Document through convert_to_rgb
- RAII guard for dispatcher device buffers
- Extract visit_canonical_codes; collapse 3 call sites
- Lift BitReader into shared `jpeg::bitreader` module
- Genericise decode_dct over B: GpuBackend

### Testing

- Unblock 4 inline-image decode tests
- Restore stitching wrong-bounds fallback test
- Use static INV instead of Box::leak in transfer test
- Make stitching fallback test actually pin fns[0]
- Add make_doc_with_stream helper for ICC/stream tests
- ICC sRGB-profile happy-path round-trip
- Pin fast-path vs general-path within 1 LSB
- Synthetic Huffman encoder oracle
- Phase 1 CPU oracle — validates kernel spec
- Phase 2 inter-sync CPU oracle
- A13 corpus + Phase 1 boundary-snapshot semantics
- B5 — DRI ∈ {1,8,64} correctness tests
- B7 — IEEE 1180 pixel-diff parity tests vs zune-jpeg
- Add YCbCr 4:4:4 parity tests for blocks_per_mcu=3

## [0.9.2] - 2026-05-11

### Bug Fixes

- U32 overflow in three scale_mask kernels + golden tests
- 14 pre-existing clippy lints under --features ...,vaapi --tests
- Clean clippy --tests (40 → 0 warnings)
- Use PDF font dict Widths for simple fonts (PDF §9.2.4)

### Chores

- Release v0.9.2

### Documentation

- Document alloc_device_zeroed compute-queue contention
- Prep v0.9.2 release notes

### Features

- GpuBackend::record_zero_buffer on CUDA + Vulkan

### Other

- PageCursor over PageSet, fix sparse iteration hang
- Simplify PageCursor on top of 041465a
- Drop dead public helpers + downgrade clip255 to private
- NaN regression-pins + drop clip255 + 2x #[expect] removed
- Collapse cmyk_to_rgb to chained u8::saturating_sub
- Unreachable! over debug_assert, cs_to_rgb invariants
- Kill per-call Vec alloc in SVE2 + rename popcnt → aa_coverage
- State-first validation + shared fill_size helper
- Saturate PDF width casts via pdf_width_to_i32

### Refactor

- Route ppm + shading helpers through color::convert
- Delete dead popcnt_aa_row + all 5 tier impls
- Unify 8 scale kernels behind one ImageSource path

### Testing

- Pin both branches of is_identity_rgb gate
- Structural rotate_gpu pin + clippy clean under gpu-deskew
- CPU rotation invariants kill 17 cargo-mutants survivors

## [0.9.1] - 2026-05-11

### Chores

- Release v0.9.1

### Documentation

- Prep v0.9.1 release notes

### Other

- Backend trait + Vulkan hardening + cleanups (#1)
- Drop dead C++-era code, tighten visibility, kill -1.0 sentinel
- Hardening + simplify review on top of 3c2804c
- Delete dead RenderedPage::suggested_dpi delegate
- Use {f64,u16}::midpoint in shading/patch.rs tests
- Delete dead StateFlags accessors and GraphicsState delegates
- Delete more dead methods surfaced by mutants partial
- Delete dead PrefetchHandle API surfaced by mutants
- Finish the PrefetchStats deletion 0bb5f87 deferred
- Extract bounds-check helpers, fix stale doc ref
- Collapse single-bit StateFlags wrapper to plain bool
- Use u8::midpoint directly + From for u8→i16
- Simplify-pass fixes on 0711af1 scope
- Fail-loud-and-gracefully on all open/parse paths
- Reframe mutant-driven test names to describe behaviour

## [0.9.0] - 2026-05-09

### Bug Fixes

- Async disk writer + opt-in tier + cold-start lookup
- Review pass — page_h to f32, doc accuracy, IccClut clut required
- Move cuda_backend_smoke imports inside cfg-gated fn
- Silence underscore-binding lint on cuCtxGetApiVersion probe
- Clear -D warnings clippy across feature matrix
- Clear -D warnings clippy across feature matrix
- Probe CUDA + nvjpeg2k locations instead of pinning cuda-12.8
- Hardening pass on Phase 10 task 2
- Hardening pass on Vulkan backend
- Scope dead_code expect to non-test builds in madvise.rs
- Preserve flate2's partial-decompression tolerance under libdeflate

### Chores

- Drop stale CUDA-12.8 path pins after driver/toolkit bump
- Audit init paths — already lazy, no change needed
- Add PGO + BOLT release build script
- Release v0.9.0

### Documentation

- Backfill v0.7.0 release notes
- Document why DevicePageBuffer / DeviceImageCache stay un-generified
- Mark Phase 10 task 1 partial — trait + CudaBackend shipped
- Phase 10 Task 3 follow-ups + scrub stale comments
- Phase 10 Task 4 — renderer migration + bench gate
- Prep v0.8.0 release notes
- Rewrite Phase 11 around the million-page-archive contest
- Drop internal-doc paths from public ROADMAP
- Phase 11 v0.9.0 release notes + contest results
- Full E1-E4 vs mutool, post-mortem, mutool defaults only
- Prep v0.9.0 release notes

### Features

- Scaffold GpuBackend trait + Params
- CudaBackend init + alloc + budget; record_* stubbed
- Wire CudaBackend record_* + submit_page/wait_page
- Phase 10 task 2 — Slang port of all kernels
- Phase 10 task 3 — Vulkan compute backend
- Aa_fill 2D dispatch + blit_image push-constant inv_ctm
- Persist VkPipelineCache to disk across runs
- Reusable staging buffer in Vulkan TransferContext
- Plumb BackendPolicy::ForceVulkan + --backend vulkan
- ForceVulkan errors loudly until renderer migration lands
- Wire VulkanBackend through the renderer + nvcc-probe build fix
- Add Document::get_page (O(log)) and page_count_fast (O(1))
- /Linearized detection + LinearizationHints API
- Posix_fadvise hints on Document mmap
- Contest_v11 binary skeleton + qpdf-based archive builder
- Contest_v11 four-event runners + competitor wrappers
- Apples-to-apples contest harness — disk write, mutool flags, dedup-defeating archive builder
- Vulkan-default Auto, env-var override, process-static GPU init

### Other

- Add image-cache matrix driver
- Auto-probe CUDA + nvjpeg2k library paths
- Treat nvjpeg2k as optional, not gating
- Full matrix on both reference machines — gate FAILS
- Re-bench after disk-tier rework — gate goes from 14× → 1.1-1.9× regression
- Trait surface — zero-size rejection, VramBudget invariant, state-machine docs
- BlitParams::validate enforces NaN/Inf/zero-dim invariants
- Aa_fill_gpu early-returns on n_pixels == 0
- Drop stale phase/task refs from doc + panic msg
- Cuda_backend_smoke — actionable expect/assert messages
- Reject Mask layout in BlitParams::validate, use be() helper, drop task ref
- BackendError::msg constructor, demote StringError to private
- Merge phase 10 task 1 — GpuBackend trait + CudaBackend skeleton

Brings in the in-progress Phase 10 work from the phase10-vulkan-backend
worktree:

- GpuBackend trait + *Params structs with state-machine + invariant docs
- CudaBackend: init, alloc, budget, record_* + submit_page / wait_page
- 5 existing kernels extracted into lib_kernels::{composite, soft_mask,
  aa, tile, icc} submodules; blit re-exported for symmetry
- BackendError::msg constructor; cuda_backend_smoke test
- gpu/cache mod.rs split into budget / eviction / promotion submodules
- Docstring on DevicePageBuffer / DeviceImageCache explaining why they
  stay un-generified until the trait grows an upload/download surface
  (task 1.10 blocked by 3.6 — see project memory)

No renderer migration yet; pdf_interp::renderer::page::gpu_ops still
talks to cudarc directly. Task 2 (Slang ports) and task 3 (Vulkan
backend) not started.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
- Phase 10 task 4 step 4 — bench gate, all measurable criteria PASS
- Collapse path-noise import + add u32::MAX edge-case test
- Drop dead linearization stub, idiomatic try_from, 3-level test
- Simplify-skill cleanup pass on page-tree descent
- Consolidate page-resolve paths, drop dead shading wrapper
- Drop redundant page-id cache, plumb single resolution
- Linearization cleanup + Object::{as_u32,as_u64} helpers
- Tighten as_u32/as_u64, drop xref obj_to_u32, lin fast path
- Minor tidy on madvise.rs (rustix import, test helper)
- Fix temp_file_with doc-comment
- Fix zlib decompression bomb in flate2 paths
- Libdeflater error uses Display, not Debug
- Fix E4 off-by-one, polite missing-arg UX, narrow pdftoppm cleanup
- Drop redundant install probes, tighten cleanup, fix target_bytes UX
- GPU-features re-bench across CUDA-cache, CUDA-nocache, Vulkan
- Plumb resolved policy, gate ForceCuda-without-features, tighten warnings

### Performance

- Libdeflate backend for FlateDecode (1.4-2.4x speedup)

### Refactor

- Extract composite_rgba8 into lib_kernels::composite
- Extract apply_soft_mask into lib_kernels::soft_mask
- Extract aa_fill + aa_fill_gpu into lib_kernels::aa
- Extract tile_fill into lib_kernels::tile
- Extract icc_cmyk_to_rgb into lib_kernels::icc
- Re-export blit under lib_kernels for symmetry
- Split mod.rs into budget/eviction/promotion submodules
- Simplify pass on Vulkan backend
- Hardening + simplify pass on the ForceVulkan surface
- Hardening + simplify pass on Vulkan dispatch and build.rs
- Lazy page resolution via O(log) descent

### Testing

- Scaffolding for logarithmic page-tree descent

## [0.7.0] - 2026-05-07

### Bug Fixes

- Set LD_LIBRARY_PATH for any nvjpeg-linked binary
- Drop VA-API from v0.6.0 matrix
- Correct corrupted JITTER_Y Halton(3) values
- Disk tier — split callback errors by side
- RST handling + scaffolding cleanup pass

### Chores

- Scaffold v0.6.0 GPU baseline output directory
- Add clangd config for the CUDA kernels
- Release v0.7.0

### Documentation

- Close Phase 7 bench gate, open Phase 8 (custom on-GPU JPEG)
- Defer Phase 8, open Phase 9 (active) and Phase 10 (planned)
- Update Phase 9 task status through task 4 GPU side
- Mark Phase 9 task 4 done; remaining tasks 5+6
- Explain CUDA_ARCH selection + add cache/feature-flag table

### Features

- Add v0.6.0 baseline aggregation script
- V0.6.0 baseline driver — pre-flight checks
- V0.6.0 baseline driver — build phase
- V0.6.0 baseline driver — bench phase + aggregation
- Jpeg pipeline Phase 0 — CPU pre-pass for self-synchronizing decoder
- Introduce ImageData enum (Phase 9 task 1)
- Phase 9 task 2 — VRAM tier of the device image cache
- Phase 9 task 3 — pinned host RAM demotion tier
- Phase 9 task 4 (GPU side) — image blit kernel + DevicePageBuffer
- Phase 9 task 4 — renderer integration (cache + GPU image blit)
- Phase 9 task 5 — disk tier
- Image-cache prefetcher

### Other

- V0.6.0 GPU baseline matrix — raw results
- Security + correctness pass on Phase 0 CPU pre-pass
- Simplify(gpu/jpeg): apply review findings — Option-typed quant tables,
shared MCU formula, marker constants, fail-fast on progressive JPEG

Three-agent simplifier review surfaced cleanups across the Phase 0 module
and the VA-API adapter.  This commit applies the findings the reviewers
agreed were clear wins; perf-only suggestions (codebook pooling, fused
peek+lookup+consume, #[inline(always)] on the bit reader) are deferred
until the bench gate is actually measured.

## Cleanups

- **Option-typed quant tables.**  Replace
  `quant_tables: [JpegQuantTable; 4]` + parallel `quant_present: [bool; 4]`
  with `quant_tables: [Option<JpegQuantTable>; 4]`.  Drops the
  presence-mask leak; `Option` carries the same one-bit signal in the
  type system.  Same shape applied in `CpuPrepassOutput`.  VA-API
  adapter still flattens to its own `[u8; 64] + [bool; 4]` shape (which
  is what the FFI buffers actually want).

- **Shared MCU formula.**  The MCU-count arithmetic appeared in
  `JpegHeaders::num_mcus` and was about to be duplicated again in
  `CpuPrepassOutput`.  Extracted to free function
  `headers::mcu_count(width, height, frame_components) -> u32`; both
  call sites delegate.  Replaces the redundant `num_mcus: u32` cache
  field on `CpuPrepassOutput` with a method.

- **`Display` for `DhtClass`.**  Dropped three triplicated
  `match class { Dc => "DC", Ac => "AC" }` blocks (in `dc_chain.rs`,
  `headers.rs`, `prepass.rs`) in favour of `impl Display for DhtClass`
  + a `pub const fn name(self) -> &'static str` accessor.

- **Marker-byte constants.**  `0xC0` (SOF0), `0xC4` (DHT), `0xDA` (SOS),
  `0xDB` (DQT), `0xDD` (DRI) appeared ~25 times across `headers.rs`.
  Promoted to module-level `const MARKER_*` so match arms and error
  variants name their markers per JPEG spec (Annex B) rather than
  requiring a hex-to-mnemonic mental lookup.

- **Fail-fast on progressive JPEG.**  The shared parser's contract was
  documented as "non-baseline streams are detected via `jpeg_sof_type`
  before calling parse" but nothing enforced it: callers got
  `MissingSof0` or `Truncated`, both unhelpful for routing.  The parser
  now calls `jpeg_sof_type` itself at the front door and returns a new
  `JpegHeaderError::NotBaseline` for `JpegVariant::Progressive`, which
  is unambiguous and actionable.  `JpegVariant::Other` (covering both
  unsupported SOFs and truncated-before-SOF) is intentionally not
  rejected here — those fall through to the existing
  truncation/missing-SOF0 paths.

- **Flatten the RST-boundary loop.**  `while let Some(&&rst) = peek()
  { if cond { ... } else { break } }` becomes
  `while peek().is_some_and(|&&r| cond) { let rst = next().expect(...); ... }`.
  One nesting level less; the exit condition is in the `while`.

- **Comment hygiene.**  Stripped commit-message-flavoured text from
  module headers (mod.rs's "in a later commit", canonical.rs's gpuhd /
  GPUJPEG provenance, prepass.rs's Phase-1 narration).  Kept WHY
  comments documenting non-obvious invariants (32-bit-host trap in
  the MAX_SAFE_MCUS check, RST byte-alignment, EXTEND wire format).

- **Fix "256 KB" → "128 KB" docstring drift.**  The codebook table is
  65 536 × 2 bytes = 128 KB, not 256 KB.  Comment was wrong since the
  table-format change went in.

## Behaviour-preserving (for callers)

- `CpuPrepassOutput::num_mcus()` is now a method (was a field).
- `CpuPrepassOutput::quant_tables[i]` is now `Option<JpegQuantTable>`
  (was `JpegQuantTable` with a parallel `quant_present[i]: bool`).
- `JpegHeaders::quant_tables[i]` similarly.
- New `JpegHeaderError::NotBaseline` variant; progressive JPEG now
  returns it instead of `MissingSof0`.

The VA-API adapter compensates internally — it still exposes the same
`(quant_tables: [[u8;64];4], quant_present: [bool;4])` shape to the
VA-API FFI buffers because that's what the parameter buffers want.

## Test status

- 84 jpeg::* tests pass (was 84; one progressive test re-pinned
  against the new `NotBaseline` error variant).
- 101 lib tests pass with `--features vaapi` (was 100; the VA-API
  adapter test was rewritten to verify the routable error message
  rather than the negation pattern that no longer applies).
- `cargo clippy -p gpu --no-deps`: 0 warnings.
- `cargo clippy -p gpu --features vaapi --no-deps`: 0 warnings.
- `cargo clippy --workspace --exclude pdf_bridge --no-deps`: 0 warnings.
- `cargo fmt --check` clean.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
- Review pass on ImageData; restore unused_results lint
- Apply review findings on the ImageData hardening pass
- Hardening pass on Phase 9 task 2
- Apply review findings on the hardening pass
- Hardening pass on Phase 9 task 3
- Apply review findings on the host-tier hardening pass
- Review pass on Phase 9 task 4 (GPU side)
- Tighten page_h debug_assert to exact equality
- Review pass on Phase 9 task 4 renderer integration
- Disk tier review pass — single-copy promotes, sharper docs
- Prefetcher review pass
- Prefetcher polish + roadmap close-out

### Performance

- Disable nvJPEG dispatch on consumer Blackwell

### Refactor

- Simplifier sweep across remaining crates (color, raster, font, encode, gpu, pdf_raster, bench)
- V0.6.0 driver as thin wrapper around tests/bench_corpus.sh

## [0.6.0] - 2026-05-07

### Bug Fixes

- Update Send safety comment and fix doc tense in CachedCtx
- Correct misleading comments in create_surface_and_context and test
- Destroy cached context+surface in Drop
- Correct misleading comment in drop_impl_compiles_with_cached_ctx
- Include is_gray in cache key to prevent YUV400/YUV420 mismatch
- Replace pool.install+rayon::scope with pool.scope to fix deadlock
- Spawn n_threads-1 consumers so W0 is free to produce
- Drop tx inside pool.scope to unblock consumers
- Make count_filter const fn to satisfy clippy nursery lint
- Add trailing newline to awk printf to satisfy set -e
- Hardening pass on lazy parser — xref streams, DOS caps, overflow
- Post-rip-out review fixes
- Post-review fixes for --ram (drop dead code, warn on stale dirs)
- PageIter now resolves indirect /Kids references

### Chores

- Untrack ROADMAP_INTEL.md (gitignored)
- Add .worktrees/ to .gitignore
- Release v0.6.0

### Documentation

- Update VapiJpegDecoder and decode_sync docs to reflect context reuse
- Clarify capacity arithmetic in PageQueue doc example
- Update Phase 7 and v0.4.0 with CLI refactor and Rayon hardening
- Audit and update all documentation to v0.5.1
- Mark affinity dispatch complete in Phase 7 work items
- Add version regression history table and bench_versions.sh
- Fix stale lopdf reference in fuzz_ccitt comment
- Update for v0.6.0 (lopdf rip-out, RAM-default output, new bench numbers)
- Regenerate CHANGELOG for v0.6.0

### Features

- Add CachedCtx struct and field to VapiJpegDecoder
- Route JPEG decodes through a single-threaded DecodeQueue
- Bounded work-stealing page queue replaces par_iter
- PageDiagnostics pre-scan pass wires RoutingHint
- Wire affinity dispatch — CpuOnly pages skip GPU decoder init
- Add lazy zero-copy PDF parser crate to replace lopdf
- Wrap dict in Dictionary newtype; add Object::enum_variant
- Rip lopdf out of pdf_interp + pdf_raster, switch to in-tree pdf crate
- Add --ram mode — write output to /dev/shm with dynamic spill-to-disk
- RAM output by default for bare-stem prefixes; --no-ram opts out

### Other

- Wrap long log::warn! line to satisfy rustfmt
- Merge feat/vaapi-decode-queue: VA-API JPEG decode queue

Routes all VA-API JPEG decodes through a single worker thread to eliminate
Mesa VCN driver mutex contention across Rayon workers.  See the feature
commit for full details.
- Address all 10-pass review findings
- Fix pool.scope docs, capacity bug, ETA guard, dedup error chain
- Hardening pass on page_queue and main
- Hardening pass — debug_assert, accurate expect reasons, real capacity tests, clearer comments

### Performance

- Reuse VAContext+VASurface across same-dimension decodes
- Gate prescan behind GPU feature flags; no-op on CPU-only builds
- Switch global allocator to mimalloc; add --timings flag
- Pin lopdf to fix commit; add profiling build profile
- Axis-aligned fast path in blit_image inner loop
- Eliminate probe decode in decode_dct CPU path

### Refactor

- Extract create_surface_and_context helper
- Extract DEFAULT_VAAPI_DEVICE const, remove duplicate literals
- Extract diagnostics module from main.rs
- Move build_page_list into Args method, return Result with warnings vec
- Move routing_hint_from_diag+report_progress into page_queue; remove serial prescan
- Extract count_filter+update_max_ppi helpers, remove duplicate PPI code
- Replace PageQueue with par_iter; prescan inline per render thread
- Skip pdftoppm by default; add -R flag to include it
- Split pdftoppm comparison into bench_compare.sh
- Simplify hardened parser — extract dup helpers, normalize accessors
- Simplify --ram wiring (extract encode helper, normalise error style)

### Testing

- Upgrade bench_corpus.sh with hyperfine + mpstat/iostat monitoring

## [0.5.1] - 2026-05-02

### Bug Fixes

- Escalate GPU unexpected-component log to warn

### Chores

- Release v0.5.1

### Documentation

- Mark Phase 7 SOF detection + dispatch refactor complete
- Audit and correct all Phase 7 documentation

### Features

- Add JpegVariant + jpeg_sof_type() peek — shared SOF detection
- Content-aware JPEG dispatch — skip VA-API for progressive JPEG

### Other

- Bump actions/checkout v4 → v6 (Node.js 24)
- Bump actions/cache v4 → v5 (Node.js 24)
- Jpeg_sof — fix None/Other contract, SOS guard, 0xFF prefix check, TEM marker, test coverage
- Jpeg_parser — fix 16-bit DQT, DHT truncation, range validation, SOS/EOI bounds, truncation error

### Refactor

- Remove SOF2 rejection from jpeg_parser — caller owns routing
- Collapse decode_dct_gpu+vaapi into generic decode_dct_gpu_path

### Testing

- Mark sparse-page integration tests #[ignore]

## [0.5.0] - 2026-05-02

### Bug Fixes

- Fix u32 overflow in PageIter; extract should_render; harden render_channel

### Chores

- Fmt and clippy fixes for PageSet feature
- Release v0.5.0

### Documentation

- Update all version references to v0.4.0; add v0.4.0 release entry
- Add render_channel streaming and PageSet sparse-selection examples
- Fix streaming example — remove rayon::scope deadlock risk

### Features

- Add PageSet validated sparse-page-set type
- Add pages field to RasterOptions
- Wire PageSet sparse filtering into render_pages and render_channel

### Refactor

- Harden PageSet — PartialEq/Eq, IntoIterator, safer first/last, edge-case tests
- Harden RasterOptions::pages field — test coverage and comment accuracy

## [0.4.0] - 2026-05-02

### Bug Fixes

- Hardening pass on backend flag implementation
- Resolve clippy warnings under vaapi feature
- Evict PDF from page cache before each timed run
- PTX compilation never triggered on gpu-aa/gpu-icc builds
- Replace infallible expect in col_to_byte with saturating cast
- Remove ncomps param from draw_image/blit_image; derive from P::BYTES
- Propagate FreeType init error instead of panicking
- Correct AA_GAMMA table values and add exhaustive test
- Harden general pipe compositing — 5 bugs, 4 safety assertions
- TJ kern ignores Tz; log path-builder failures
- Minor hardening and log-level fixes

### Chores

- Add plugin runtime directories
- Release v0.4.0

### Documentation

- Add benchmarks.md with full methodology and CPU-only results
- Add VA-API iGPU results + Intel CPU 08 + corpus 09 regression note
- Update all tables with fresh clean-build measurements
- Fresh CPU benchmarks (both machines) + Phase 7 roadmap
- Fresh VA-API corpora 01-05 (uncontested run)
- Add storage type to hardware table, note cold-cache methodology
- Intel GPU results (RTX 2080 Super, Turing sm_75)
- Complete fresh VA-API table (corpora 06-10)

### Features

- Add --backend auto|cpu|cuda|vaapi flag
- Expose vaapi feature flag on CLI crate; correct VA-API benchmark data
- Add --corpus-dir flag for alternate PDF location

### Other

- Fix missing system deps — libfreetype6-dev + bundled FreeType for aarch64
- Install libc6-dev-arm64-cross + LIBZ_SYS_STATIC for cross-compile

### Refactor

- Extract compute_a_src helper; eliminate duplicated alpha logic
- Split page/mod.rs into focused sub-modules
- Simplify pass over review-session changed files
- Extract finish_pixel helper; clarify push_glyph comment

### Testing

- Add hardened corpus benchmark script

## [0.3.0] - 2026-05-01

### Bug Fixes

- Fix three CI failures — rustfmt, SVE2 unsafe blocks, aarch64 dead_code
- Hardening pass on image submodules — 17 bugs fixed
- Hardening pass round 2 — 8 bugs fixed
- Hardening pass — 6 bugs fixed
- 3 correctness bugs + bench hardening

### Chores

- Cargo fmt --all
- Remove unused smallvec dependency
- Remove unused proptest/tempfile dependencies; fix golden tempdir
- Update CHANGELOG.md for v0.3.0
- Release v0.3.0

### Documentation

- Update all docs for v0.2.0 — ARM/aarch64 and VA-API now supported
- Add proptest testing strategy section
- Pre-release documentation update for v0.3.0

### Features

- Add cargo-fuzz targets for CCITTFaxDecode and JBIG2Decode
- Name rayon workers and increase stack size to 8 MiB

### Other

- Cargo fmt

### Performance

- Use Compression::Fast for PNG output
- Cache baked CMYK CLUT tables per page render
- Panic=abort, inline(always) on transfer hot path, black_box bench

### Refactor

- Replace match-with-return-arm with let-else
- Replace #[allow] with #[expect] throughout
- Replace DashMap+lru with quick_cache for glyph cache
- Split 1500-line image/mod.rs into focused submodules

## [0.2.0] - 2026-05-01

### Bug Fixes

- Fix nvJPEG segfault on process exit — eager decoder teardown
- Guard PTX compilation behind GPU feature flags
- Hardening pass — bounds checks, SAFETY docs, dead-code removal
- Correct release.toml schema for cargo-release 1.x

### Chores

- Set GitHub URL and strip email from Cargo metadata
- Set author to Tom in Cargo metadata
- Add versioning tooling — cargo-release + git-cliff
- Gitignore ROADMAP_INTEL.md
- Cargo fmt
- Update CHANGELOG.md and release config for v0.2.0
- Release v0.2.0

### Documentation

- Update performance table with full 10-corpus benchmark results
- Add ARCHITECTURE.md
- Update ROADMAP_INTEL.md for AMD iGPU VA-API discovery
- Mark C2 complete, sync checklist with implemented state

### Features

- Add ARM NEON acceleration for AA popcount paths
- Add NEON for CMYK→RGB and glyph unpack; fix AVX-512 dispatch bug
- Add NEON solid fill for RGB and gray (E6)
- Add NEON bilinear deskew rotation (E7)
- Add AVX2 AA popcount tier (A2)
- Add AVX2 ICC CMYK→RGB tier (A4)
- Add CPU-only CI workflow and fix PTX placeholder generation (D)
- Add SVE2 popcount tier and aarch64 CI job (E5)
- GPU decoder traits + inline image GPU dispatch
- VA-API JPEG decoder for AMD/Intel iGPU on Linux

### Refactor

- Hardening pass on popcnt.rs
- Hardening pass on NEON CMYK, glyph unpack, and popcnt
- Hardening pass on blend.rs
- Hardening pass on cmyk.rs
- Hardening pass on CI workflow and build.rs
- Hardening pass on SVE2 tier and CI fixes
- Hardening pass on traits.rs
- Remove dead hardware_backend field and fix doc accuracy
- Hardening pass on nvjpeg.rs

### Testing

- Add rotate_cpu 8.4 MP timing smoke-test (A6)

## [0.1.0] - 2026-04-30

### CLI

- Add -P/--progress flag for live page-completion feedback
- Wire native renderer behind --native flag
- Hardening pass on native render path
- Remove --native flag; native Rust renderer is now the only path
- Wire GpuCtx into renderer; validate GPU AA quality
- Hardening pass on GPU wiring and error handling
- Cli, encode: implement --gray and --mono output flags

--gray: converts the rendered RGB bitmap to grayscale (BT.709 integer
coefficients: 2126·R + 7152·G + 722·B) and writes:
  - .pgm (P5 Netpbm) for PPM output mode
  - .png (gray color type) for PNG output mode

--mono: additionally thresholds the gray bitmap at 128 (< 128 → black,
≥ 128 → white, matching pdftoppm convention) and writes:
  - .pbm (P4 Netpbm, 1-bit MSB-packed) for PPM output mode
  - .png (gray PNG, values 0/255) for PNG output mode

New encode::write_pbm (P4 encoder) added with 6 unit tests covering:
header format, all-white/all-black rows, alternating checkerboard,
row padding for non-multiple-of-8 widths, and unsupported-mode rejection.

OutputFormat::extension() replaced by extension_with_mode(gray, mono) so
the file extension correctly reflects the actual output content; the startup
warning is removed.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Wire nvJPEG and nvJPEG2000 decoders per rayon thread
- Hardening pass — fix init-retry spam, DecoderInit state machine, doc fixes
- Remove stale Option<T> thread_local statics left over from hardening pass
- Thin wrapper over pdf_raster; add RasterSession + render_page_rgb
- Use contains() for UserUnit range check
- Fix all workspace warnings

### Chores

- Cargo fmt
- Add Cargo metadata and LICENSE for git dependency use
- Sanitize .gitignore for public GitHub
- Remove private fixture PDFs and sanitize all references
- Sanitize source comments for public release

### Color

- Color, pdf_interp/image, gpu: extract cmyk_to_rgb_reflectance to color::convert

Move the reflectance formula R=(255−C)*(255−K)/255 from image.rs and
gpu::cmyk_to_rgb_pixel_scalar into color::convert::cmyk_to_rgb_reflectance.
Both callers used identical arithmetic; gpu already depends on color.
Other cmyk_to_rgb variants use different formulas and are left unchanged
with documented distinctions.  Tests for the reflectance formula migrate to
color::convert; icc_clut.cu comment updated.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Color, pdf_interp/renderer: promote gray_to_u8/rgb_to_bytes/cmyk_to_rgb_bytes to color::convert

Move three f64→u8 normalised-value converters out of renderer/color.rs into
color::convert where all colour arithmetic lives.  renderer/color.rs becomes
a thin adapter: re-exports from color, exposes RasterColor.  Tests for pure
conversion functions migrate to color::convert; RasterColor struct tests stay.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Hardening pass on cmyk_to_rgb_reflectance and gray_to_u8

### Documentation

- Update ROADMAP and CLAUDE.md with calibrated thresholds
- Update ROADMAP and CLAUDE.md with Phase 3 follow-on completions
- Mark Type 1 shading complete in ROADMAP
- Update stale /Rotate gap and deskew doc
- Add production documentation (README, getting-started, API ref, CLI ref)
- Add hardware compatibility section to all three docs
- Add planned platform support roadmap to hardware compatibility sections

### Encode

- Review pass — rename PngEncoder, improve docs and CMYK notes
- Hardening pass — API consistency, overflow guards, exhaustive matches

### Font

- Implement Type 3 paint-procedure fonts; hardening pass across pdf_interp

### GPU

- Gpu/nvjpeg + pdf_interp: GPU-accelerated JPEG decoding via nvJPEG (Phase 4 item 1)

gpu crate:
- New module gpu::nvjpeg (feature-gated: `gpu/nvjpeg`).
- Minimal raw FFI surface: nvjpegCreateSimple, nvjpegDestroy,
  nvjpegJpegStateCreate/Destroy, nvjpegGetImageInfo, nvjpegDecode — only
  what we use; no bindgen dependency.
- NvJpeg: reusable context (handle + state); decode() enqueues async GPU
  work on a caller-supplied CUstream; supports 1-component (Y) and
  3-component (RGBI) JPEG; rejects CMYK (4-component) cleanly.
- NvJpegDecoder: safe public wrapper that owns the CUstream pointer;
  decode_sync() does decode + cuStreamSynchronize so callers in
  pdf_interp (unsafe_code = "deny") get fully-synchronous semantics with
  no unsafe blocks on their side.
- build.rs: emit rustc-link-lib=dylib=nvjpeg and rustc-link-search for
  CUDA 12 install directory, only when CARGO_FEATURE_NVJPEG is set.
- Tests: new_does_not_panic, decode_gray_1x1, decode_empty_returns_error —
  all skip gracefully on machines without a GPU.

pdf_interp crate:
- Feature `nvjpeg` pulls in gpu/nvjpeg.
- decode_dct: new #[cfg(feature="nvjpeg")] fast path that calls
  decode_dct_gpu before zune-jpeg; falls back to CPU on any GPU error.
- decode_dct_gpu: calls NvJpegDecoder::decode_sync (fully safe), converts
  DecodedJpeg → ImageDescriptor, logs dimension mismatches.
- GPU_JPEG_THRESHOLD_PX = 262 144 (512×512): below this the PCIe transfer
  overhead exceeds zune-jpeg's decode time; above it nvJPEG at ~10 GB/s
  wins by 10-20×.
- Inline images always use the CPU path (typically small, not worth GPU
  dispatch overhead).
- resolve_image / PageResources::image / decode_inline_image: all updated
  with #[cfg(feature="nvjpeg")] NvJpegDecoder parameter using
  cfg-argument syntax to remain zero-overhead when the feature is off.
- PageRenderer: nvjpeg: Option<NvJpegDecoder> field + set_nvjpeg() setter
  so the CLI can attach a GPU decoder at startup.
- No unsafe code added to pdf_interp (unsafe_code = "deny" maintained).

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Gpu/nvjpeg + pdf_interp: hardening pass on nvJPEG commit

#[allow] → #[expect] with reason strings on all 5 FFI type aliases.
Width/height casts replaced with try_from().expect() to catch sign-loss
at runtime. Null stream guard added to NvJpegDecoder::new. Updated stale
doc on NvJpeg::new (Returns None → Returns Err). Renamed subsampling →
_subsampling with corrected comment. Extracted try_cuda_stream() test
helper to deduplicate CUDA init across two unit tests. Removed redundant
rerun-if-env-changed line in build.rs; added warning when no CUDA lib dir
is found. decode_dct_gpu now distinguishes UnsupportedComponents (expected
CMYK path, debug) from other CUDA failures (warn). Doc comment added to
NvJpegDecoder re-export in resources/mod.rs.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Research-driven overhaul — hardware backend, pinned memory, raw CUDA driver API
- Hardening pass — safety, correctness, and documentation
- GPU supersampled AA fill via 64-sample warp-ballot CUDA kernel
- Tile-parallel analytical fill kernel + ROADMAP update
- Fix three correctness bugs found in tile_fill review pass
- ICC CMYK→RGB kernel + pdf_interp wiring (matrix path)
- Review pass on ICC CMYK→RGB kernel and baking code
- Validate GPU AA fill parity against CPU reference
- Harden AA parity tests — shared GpuCtx, cleaner geometry, better failure messages
- AVX-512 CMYK→RGB for icc_cmyk_to_rgb_cpu clut=None path
- Harden AVX-512 CMYK path — remove dead code, fix test, clean idioms
- Calibrate dispatch thresholds; add threshold_bench binary
- Hardening pass on threshold calibration code
- Add nvJPEG2000 decoder for JPXDecode GPU fast path
- Hardening pass — sub-sampling guard, OOM cap, #[expect] casts, build.rs dedup
- Hardening pass 2 — status codes, SubSampledComponents, edition-2024 idioms
- Fix 'terminate called recursively' crash on malformed J2K
- Hardening pass — shim destroy fns, build env override, error surfacing
- Implement rotate_gpu via nppiRotate_8u_C1R_Ctx
- Extract shared CUDA driver init into gpu::cuda module
- Review fixes — shared DeviceBuf, context cleanup, checked arithmetic
- Fmt + clean all remaining clippy warnings
- Extract CMYK conversion, CPU compositing, and tile/fill helpers into submodules
- Hardening pass — fix HALTON3 table, NaN propagation, and dead code

### Other

- Phase 1: color + raster foundation crates

Pure Rust foundation for the Splash rasterizer port. No rendering yet —
only the types, math primitives, pixel buffers, path geometry, edge tables,
clip, halftone screen, and graphics state that every later phase builds on.

Crate `color`: shared arithmetic (div255, lerp_u8, over_u8, premul/unpremul,
cmyk_to_rgb, byte_to_col, splash_floor/ceil/round), all pixel types (Rgb8,
Rgba8, Gray8, Cmyk8, DeviceN8) via bytemuck::Pod, and TransferLut.

Crate `raster`: Bitmap<P> with bytemuck row access and 1-bit AaBuf; Path /
PathBuilder state machine; De Casteljau curve flattening (MAX_CURVE_SPLITS=1024);
stroke-adjust snapping; XPath flat edge table with y0≤y1 invariant and aa_scale;
XPathScanner flat SoA intersection table (no per-row Vec); ScanIterator span
coalescing; Clip with Arc-shared path scanners; HalftoneScreen (Bayer/clustered/
stochastic); GraphicsState Vec-based save/restore stack.

All 69 unit tests pass; zero clippy warnings (-D warnings).

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Modernise to edition 2024; fix all pedantic clippy warnings

- Switch both crates to edition = "2024"
- Replace all `#[inline(always)]` with `#[inline]` (pedantic lint)
- Replace lossy `as` casts with `u32::from()`, `f32::from()`, `u8::try_from()` etc.
- Add `#[must_use]` to all pure functions and constructors
- Add `# Errors` / `# Panics` doc sections where required
- Fix `many_single_char_names`: rename r/g/b/k locals to red/green/blue/black etc.
- Use `f64::midpoint` / `i32::midpoint` for De Casteljau subdivision
- Use `f64::mul_add` for fused multiply-add in pixel and geometry math
- Group `GraphicsState`'s many bool fields into a `StateFlags` bitflags struct
- Make pure query methods `const fn` throughout
- Replace `unsafe` f64→i32 casts in splash_floor/ceil with `to_int_unchecked`
  (with documented safety invariant) and i32::try_from for saturation
- Zero clippy warnings under -W clippy::all -W clippy::pedantic -W clippy::nursery
- All 69 tests pass; no `#[allow]` / `#[expect]` suppressions anywhere

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Hardening pass: zero pedantic clippy warnings, no unsafe, #[expect] for bounded float casts

- color::pixel: replace unsafe to_int_unchecked with const fn f32_to_u8 using
  #[expect(cast_possible_truncation)] — known false-positive for clamped values
- color::pixel: extract f32_to_u8 and rgb_to_cmyk_channel helpers, eliminating
  12+ duplicated call-site expressions; compile-time size assertions for all types
- color::convert: replace all `as f64`/`as i32` lossless casts with From::from
  in tests; fix doc backtick; add edge-case tests
- color::transfer: replace usize→u8 casts in test LUTs with std::array::from_fn
  + u8::try_from; remove redundant iter patterns
- color::mode: exhaustive match for bytes_per_pixel, pixel_count_to_bytes, from_u8
- raster::screen: replace unsafe to_int_unchecked with #[expect] for bounded cast
- raster::path: remove redundant clone in append test
- raster::scanner::iter: replace needless collect with .next().is_none()
- raster::state: fix float_cmp in tests; u8::try_from for LUT construction
- raster::xpath: doc backtick fix, const fn empty(), float_cmp fixes in tests

All 104 tests pass. Zero clippy warnings (--all -W pedantic -W nursery).

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Hardening pass: edge-case guards, bug fix, docs, DRY across all modules

- Fix double-count bug in ScanIterator::next() coalescing logic
- Add debug_assert! guards for division-by-zero, overflow, and bounds
  in screen.rs (bayer_index, build_clustered, torus_dist, build_SCD),
  xpath.rs (dxdy division, aa_scale non-finite), state.rs (zero dims),
  bitmap.rs (row bounds with descriptive messages)
- Extract shared helpers: clamp_min_one (screen), aa_coords (clip),
  count_crossings (scanner), u32_to_usize with compile-time assertion
- Replace all #[allow] with #[expect(reason=...)] throughout; zero lazy suppressions
- Add missing /// doc comments on all pub items (fields, variants, constants)
  across pixel.rs, bitmap.rs, clip.rs, scanner, xpath, state, types
- Add # Panics sections to all methods that can panic
- checked_mul/checked_add for AA coordinate arithmetic in clip.rs
- ScreenParams::validate() made const fn; StateFlags bit-position table added
- 30+ new tests covering edge cases, invariants, and the iterator bug fix

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Hardening pass 2: eliminate false unwrap_or sentinels, fix empty-range signal, dedup

- Replace every unwrap_or(u32::MAX / 255 / 0) after a debug_assert!(...is_ok())
  with .expect("reason") so invariant violations fail loudly in release too
- Fix render_aa_line empty-range: set *x0=0, *x1=-1 instead of *x0=0, *x1=0
  (zero-width range was ambiguous with a valid single-pixel span at x=0)
- Remove dead `let _aa = ...` computation in clip_aa_line (no side effects)
- Guard Path::append / PathBuilder::close with debug_assert! on length invariants
- Add debug_assert!(P::BYTES > 0) before chunks_exact_mut in Bitmap::clear
- Guard build_adjusts reserved params (adjust_lines / line_pos_i) with debug_assert!
- Refactor detect_rect to single-pass collection (no iterator clone / double-filter)
- Remove two unfulfilled #[expect(cast_sign_loss)] on rem_euclid-to-usize casts
  (clippy does not fire for this pattern; annotations were noise)

All 143 tests pass; cargo clippy -D warnings clean.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Phase 2 step 1: raster::pipe compositing pipeline

Implements the full SplashPipe replacement:
- pipe/blend.rs: all 16 PDF blend modes (separable + non-separable RGB/CMYK)
- pipe/simple.rs: fast path for opaque solid fills (a_input=255, Normal, no shape)
- pipe/aa.rs: AA path for shape-coverage compositing (Porter-Duff over with per-pixel shape)
- pipe/general.rs: full PDF §11.3 compositing (soft mask, non-isolated groups, knockout, overprint, blend modes)
- pipe/mod.rs: PipeSrc, Pattern trait, PipeState, render_span<P> dispatcher
- state.rs: TransferSet<'a> borrowed view of transfer LUTs; transfer_set() method
- types.rs: BlendMode enum (16 variants, derives Default=Normal)

Zero clippy warnings under -D warnings + pedantic + nursery. 147 tests passing.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Phase 2 step 2: raster::fill — filled-path rasterization

Implements fill/eo_fill entry points (replaces Splash::fillWithPattern):
- Non-AA path: XPath → XPathScanner → ScanIterator span walk → clip → render_span
- AA path: XPath aa_scale → scanner in 4× coords → render_aa_line → clip_aa_line
  → draw_aa_line with AA_GAMMA table (splashAAGamma=1.5 precomputed)
- Bitmap::row_and_alpha_mut added to avoid split-borrow conflict on pixel+alpha rows
- Hard-coded AA_GAMMA[17] matches C++ aaGamma[] for splashAASize=4
- 5 unit tests; full suite now 185 tests, zero clippy warnings

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Phase 2 step 3: raster::stroke — stroke rasterization

Implements the full stroke pipeline (replaces Splash::stroke and friends):
- flatten_path: curve→line flattening via path::flatten::flatten_curve
- make_dashed_path: dash pattern application along subpath segments
- make_stroke_path: full stroke expansion — butt/round/projecting caps,
  miter/round/bevel joins, stroke-adjust hint emission
- stroke_narrow: hairline rendering — walks XPath segments scanline by scanline
- stroke_wide: make_stroke_path + fill (non-zero winding)
- stroke: top-level dispatcher — flatten → dash → narrow vs wide selection
- StrokeParams: groups all stroke state (lineWidth, lineCap, lineJoin, etc.)
- PathBuilder::pts_len() added for index tracking in makeStrokePath

Zero clippy warnings. 190 tests passing.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Phase 2 step 4: raster::glyph — glyph bitmap blitting

Implements GlyphBitmap + blit_glyph/fill_glyph (replaces Splash::fillGlyph2):
- AA mode: per-byte coverage → run-batched render_span_aa calls
- Mono mode: MSB-first 1-bit packed → per-row run detection → render_span_simple
- Both modes: clip_all_inside fast path (no per-pixel test) or per-pixel Clip::test
- fill_glyph: clip bbox test + blit_glyph convenience wrapper
- 7 unit tests covering AA paint, zero coverage, mono set bits, clip exclusion

Zero clippy warnings. 197 tests passing.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Hardening pass on all five modules
- Fix semicolon_if_nothing_returned and too_many_lines
- Hardening pass — fix transfer bug, deduplicate, rename, cleanup
- Add raster::transparency — PDF transparency group compositing

Implements begin_group/paint_group/discard_group and extract_soft_mask,
replacing Splash::beginTransparencyGroup / endTransparencyGroup /
paintTransparencyGroup.  Also adds Copy+Clone to TransferSet and
PipeState (all fields are reference types), alpha_plane/alpha_plane_mut
to Bitmap, and declares the module in lib.rs.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Hardening, logic, and correctness pass
- Add encode crate — PPM, PGM, and PNG bitmap writers

Adds a new `encode` workspace crate with three output format modules:
- `ppm`: Netpbm P6 binary writer for Rgb8/Bgr8/Xbgr8/Cmyk8/DeviceN8;
  CMYK→RGB via naïve ink-density subtraction matching pdftoppm.
- `pgm`: Netpbm P5 binary writer for Gray8; excludes stride padding.
- `png`: PNG writer via the `png` crate; Rgb8, Gray8 (via Mono8 mode),
  and Rgba8 (via Xbgr8 mode); Rgb8 bitmaps with an alpha plane are
  automatically promoted to RGBA PNG.

EncodeError unifies Io, Png, and UnsupportedMode variants with
std::error::Error impl and From conversions.  13 tests cover
roundtrips, CMYK conversion, clamping, stride-padding exclusion,
and unsupported-mode guards.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Add font crate — FreeType bridge, glyph cache, outline decomposition

Ports SplashFTFont / SplashFTFontEngine to safe Rust:
- engine: FontEngine owns FT_Library, assigns monotonic FaceId, loads faces
  from bytes or file path via freetype-rs 0.38
- face: FontFace owns FT_Face per instance (not thread-shared), rasterizes
  glyphs via make_glyph(), decomposes outlines via glyph_path(), reports
  advance via glyph_advance()
- hinting: load_flags() encodes the same hinting-mode decision tree as the
  C++ SplashFTFont constructor
- outline: decompose_outline() walks FreeType contour iterators and converts
  conic Béziers to cubics via degree-elevation (matching glyphPathConicTo)
- cache: GlyphCache wraps DashMap<FaceId, LruCache<GlyphKey, Arc<GlyphBitmap>>>
  for concurrent, per-face glyph caching across threads
- t3_cache: Type3Cache is an 8-slot MRU cache for Type 3 per-instance glyphs
- key: FaceId + GlyphKey (with 2-bit sub-pixel x-fraction, matching
  splashFontFractionBits=2)
- bitmap: GlyphBitmap owns rasterized pixel data (AA or mono packed)
- raster/path: add PathBuilder::cur_pt() needed by conic decomposition

35 unit tests + 1 doctest, clippy -D warnings clean.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Add pdf_bridge and cli crates — Phase 2 complete

pdf_bridge: C++ shim wrapping poppler-cpp for safe Rust FFI; exposes
Document, Page, RenderedPage, and format/render-params types.

cli: pdf-raster binary mirroring all pdftoppm flags; renders pages in
parallel via rayon with PPM/PGM or PNG output.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Pdf_bridge + cli: hardening and correctness pass

pdf_bridge:
- build.rs: use dpkg-architecture for portable multiarch lib path;
  assert clearly when versioned .so is missing; collapse nested if
- poppler_shim.cc: null-guard set_data_dir; add explicit SHIM_FORMAT_RGB24
  case to format switch so the fallback is intentional, not silent
- lib.rs: propagate DataTooLarge error instead of silently clamping
  oversized from_bytes buffers; unify repeated i32→u32 cast into
  nonneg_i32_to_u32 helper; add pts_to_pixels helper with edge-case
  handling (zero/negative pts, non-finite/zero dpi, overflow clamp);
  row() returns Option<&[u8]> instead of panicking; error source()
  chain wired for all variants; add 3 new unit tests

cli/render.rs: replace two identical stride-copy loops with generic
  rendered_to_bitmap<P, BPP>; report JPEG/TIFF as UnsupportedFormat
  error instead of unreachable!; wire error source() chain

cli/main.rs: warn (don't silently clamp) when requested page range
  exceeds document; empty page-set after filter is a hard error;
  sort errors by page number; print full error cause chain

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Phase 3: SIMD acceleration — blend, composite, popcnt, glyph unpack

raster/simd/blend.rs:
- blend_solid_rgb8: AVX2 path tiles 96-byte (LCM of 3 and 32) pattern,
  writes three 256-bit stores per 32-pixel chunk; scalar tail
- blend_solid_gray8: AVX2 set1_epi8 + 32-byte stores; scalar uses fill()
- Runtime dispatch via is_x86_feature_detected!("avx2")

raster/simd/composite.rs:
- composite_aa_rgb8: scalar Porter-Duff source-over with per-pixel shape;
  identical logic to pipe/aa.rs but callable from outside the pipe

raster/simd/popcnt.rs:
- popcnt_aa_row: three tiers — AVX-512 VPOPCNTDQ (64 bytes/iter),
  popcnt64 (8 bytes/iter), scalar; runtime dispatch

raster/simd/glyph_unpack.rs:
- unpack_mono_row: SSE4.1 path broadcasts each source byte into __m128i,
  ANDs with bit-isolation mask, cmpeq-with-zero gives 0xFF/0x00 per pixel;
  16 bytes output per iteration; scalar tail

pipe/simple.rs: dispatch to simd::blend_solid_{rgb8,gray8} for ncomps=3/1
  under cfg(all(target_arch = "x86_64", feature = "simd-avx2"))

glyph.rs: byte-aligned mono blit uses simd::unpack_mono_row; strided path
  retains scalar bit-extraction

Features: default = ["simd-avx2"], simd-avx512 = ["simd-avx2"]
Tests: 342 total (226 in raster, +41 new SIMD scalar+runtime tests)

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Phase 4: tile-level rayon parallelism for fill (item 28)

raster/Cargo.toml: add `rayon = ["dep:rayon"]` optional feature.

bitmap.rs: add `BitmapBand<'bmp, P>` — a borrowed mutable view into a
  horizontal strip of a `Bitmap<P>`, with absolute-y row access.
  Add `Bitmap::bands_mut(n_bands)` which splits data/alpha planes into N
  disjoint `BitmapBand`s via `split_at_mut` (no unsafe, no copies).

fill.rs: under `#[cfg(feature = "rayon")]`:
- `PARALLEL_FILL_MIN_HEIGHT = 256` — threshold below which sequential fill
  is faster than rayon thread spawning
- `fill_parallel` / `eo_fill_parallel` — public entry points matching the
  existing API plus an `n_bands` argument
- Falls back to sequential for AA mode (shared AaBuf), single-band, or
  small fills below the height threshold
- Non-AA path: builds XPath + XPathScanner once (read-only, shared),
  splits bitmap into bands, dispatches via rayon par_iter
- 3 new tests: parallel matches sequential pixel-for-pixel (n_bands=4),
  single-band matches sequential, eo variant matches

Test counts: 226 (default) / 229 (--features rayon); 0 failures.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Phase 4: GPU acceleration — composite_rgba8 and apply_soft_mask (items 29-30)

New crate crates/gpu/:
- build.rs: compiles CUDA kernels to PTX via nvcc (-arch=sm_120, -O3,
  --use_fast_math); nvcc path discovered from env var or standard paths
- kernels/composite_rgba8.cu: Porter-Duff source-over for RGBA8 pixels;
  early-out for fully transparent/opaque source; correct alpha-blending
- kernels/apply_soft_mask.cu: per-pixel alpha × mask multiply saturate
- src/lib.rs: GpuCtx holding Arc<CudaStream> and compiled CudaFunction
  handles; threshold-gated dispatch (GPU only above 500k pixels); CPU
  fallbacks composite_rgba8_cpu / apply_soft_mask_cpu always available;
  GpuCtx::init() returns Err gracefully when no CUDA device is present
- 8 tests: 6 CPU-only (always run) + 2 GPU round-trip tests that compare
  GPU output to CPU fallback and skip if no CUDA device

Workspace: added crates/gpu to members.

Tests: 351 total (8 new in gpu, all passing including GPU tests on RTX 5070).

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Harden SIMD and GPU: replace lazy allows, add precondition checks

- Replace all `#![allow(unsafe_code)]` blanket module allows in simd/
  with a single `#[expect]` on simd/mod.rs, annotated with reason
- Add `debug_assert!` precondition bounds checks to the two scalar
  blend functions that had none (rgb8 and gray8)
- Replace every `#[allow(...)]` in gpu/src/lib.rs with `#[expect(...)]`
  plus a why-reason so stale suppression is caught at compile time
- Replace `#[allow(unused_results)]` builder chains with explicit
  `let _ = builder.arg(...)` which is clearer and lint-clean without an allow

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- D65609f hardening: AVX2 preconditions, cfg idiom, run_shape alloc, composite doc

- blend.rs: add debug_assert! bounds checks at entry of both AVX2 fns;
  the SAFETY comments claimed "by construction" but nothing enforced it
- blend.rs: collapse two-line #[cfg] pairs in dispatch fns into
  #[cfg(all(target_arch, feature))] — consistent with the AVX2 fn defs above
- glyph.rs: hoist run_shape Vec above the row loop in blit_aa; it was
  re-allocated (Vec::new) on every row and immediately cleared, causing
  repeated heap allocations per glyph; now allocated once and cleared per row
- composite.rs: replace "same logic as pipe/aa.rs" comment with an explanation
  of why it is intentionally a standalone copy (different call signature,
  no PipeState dependency needed for transparency group callers)

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- 4febab0 hardening: remove dead guard, drop unused param from fill_band

- fill_band: remove the dead `y < 0 || y >= band.y_start + band.height`
  guard inside the row loop — y is produced from
  scanner.y_min.max(y_band_min)..=scanner.y_max.min(y_band_max) where
  y_band_min >= 0 (band.y_start is u32), so the condition is always false
  and the #[expect(cast_sign_loss)] that went with it was hiding a dead branch
- fill_band: remove the _vector_antialias: bool parameter — the caller
  already falls back to sequential fill_impl for AA mode before calling
  fill_band, so the parameter was always false and never read; dropped the
  leading underscore suppress-trick and removed it from the call site too

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- 0816b13 hardening: fix unused_results, configurable CUDA arch, build.rs cleanup

lib.rs:
- builder.launch(cfg)? returns Result<Option<timing_events>, _>; the ?
  propagates errors but the Ok payload (timing events) was silently dropped,
  triggering the -D unused-results workspace lint. Fix: let _ = unsafe {
  builder.launch(cfg) }? to discard the timing events intentionally
- Remove two false #[expect(cast_possible_truncation)] on .min(255) as u8
  casts — clippy sees the bound and does not warn, so #[expect] was unfulfilled

build.rs:
- Remove dead #![allow(missing_docs)]: build.rs is a binary, missing_docs
  never fires there; the allow was suppressing nothing
- Hardcoded -arch=sm_120 (Blackwell-only) replaced with an env-configurable
  CUDA_ARCH variable defaulting to sm_80, which runs on Ampere/Ada/Hopper/
  Blackwell; add cargo:rerun-if-env-changed=CUDA_ARCH
- .unwrap() on path conversions replaced with .expect("...non-UTF-8") so
  failures name the actual problem
- nvcc name included in panic message so users know which binary failed

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- 85c8100 hardening: FaceId wrap guard, bottom-up bitmap guard, trim error source

engine.rs:
- alloc_id: was const fn with wrapping_add and a doc comment claiming FaceIds
  are never reused — wrapping would silently reuse them at 2^32 loads; add
  debug_assert!(next_id < u32::MAX) that fires before the wrap, make fn non-const
  (debug_assert is not const), and correct the comment to "wrap-around never
  occurs in practice" rather than "never reused"
- LoadError: remove the explicit source() { None } impl body — the default
  impl inherited from std::error::Error already returns None; freetype::Error
  does not implement std::error::Error so cannot be chained regardless

face.rs make_glyph:
- ft_bmp.pitch() is negative for bottom-up FreeType bitmaps; previously this
  was silently taken as unsigned_abs() and used as row stride, producing
  corrupted glyph data (row indexing goes backwards); now: if pitch < 0 return
  None (treated as a render failure, matching how other FT errors are handled)
- Add #[expect(cast_sign_loss)] on the now-guarded cast with reason

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Add comparison and benchmark test suite

tests/compare/compare.sh: renders the same pages with pdftoppm and
pdf-raster at a given DPI, diffs each page via ImageMagick RMSE, and
reports per-page pass/fail against a configurable threshold.

tests/bench/bench.sh: uses hyperfine to measure wall-clock throughput
of both binaries across the five fixture PDFs and multiple DPIs, then
emits a combined JSON result file with a pages/second summary table.

Fixtures (tests/fixtures/): five PDFs spanning 7–576 pages and 116KB–
50MB covering text-only, mixed, and image-heavy documents.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Hardening pass on golden.rs and generate.sh
- Eliminate per-span heap allocations in hot paths
- Hardening pass on allocation-fix commit
- Silence poppler stderr; route diagnostics to log crate
- Harden log callback — atomic fn ptr, correct safety docs, lossy UTF-8
- Add synthetic fill benchmark comparing vello_cpu vs pdf-raster
- Add PDF content stream tokenizer and operator decoder
- Hardening pass on tokenizer, operator decoder, and lib
- Wire font pipeline for text showing (Tj TJ ' ")
- Hardening pass — correctness, security, and idiom fixes
- Implement image XObject rendering (CCITTFaxDecode / FlateDecode)
- Hardening pass on image XObject pipeline
- Fix font rendering: correct pixel size and charmap resolution

Three bugs prevented text from appearing:

1. FreeType pixel size never set — `FontFace::new` now calls
   `set_pixel_sizes(0, size_px)` so FreeType rasterizes at the
   correct scale instead of an arbitrary internal default.

2. Glyph charmap bypass — `resolve_gid` fell back to `char_code`
   directly as a GID, skipping FreeType's charmap.  Now falls through
   to `face.get_char_index()` for standard encodings (WinAnsi,
   MacRoman, Standard) where byte values in the printable ASCII range
   equal their Unicode codepoints.

3. Font loaded at wrong size — the cache passed `font_size` (the Tf
   operand, often 1.0 in PDF) to FreeType.  The real render size is
   `font_size × Tm[2×2] × CTM[2×2]` (the text rendering matrix).
   `FontCache::get_or_load` now takes `trm: [f64; 4]` (the full Trm
   2×2 submatrix) as the size descriptor, keyed by all four f64 bits.
   `show_text` computes Trm via the new `mat2x2_mul` helper in gstate.

Result: fixture-a.pdf page 1 now matches poppler at 2496/2498 dark pixels
(1.2% total pixel diff); fixture-b.pdf at 1.8% diff.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Hardening pass: font rendering correctness, safety, and clarity

face.rs:
- Guard NaN/Inf in size_f before u16 cast (was UB for NaN inputs)
- Change text_scale degenerate check from == 0.0 to < EPSILON
  to catch subnormal inputs; apply same fix in glyph_path
- resolve_gid: fallback on charmap miss returns GID 0 (.notdef)
  instead of char_code, which was wrong for Type1 fonts
- Add pitch < row_bytes guard to prevent slice-bounds panic on
  corrupt FreeType bitmaps (adversarial font data)
- Use checked_mul + ? for row*pitch to prevent overflow on
  pathologically large glyphs

font_cache.rs:
- Recover from poisoned mutex rather than panicking, so one bad
  thread doesn't kill all subsequent page renders
- Comment explaining why entry API cannot be used here
- Extract trm_pixel_size_valid() shared helper (mirrors face.rs check)
  so the pre-flight validation threshold stays in one place

gstate.rs:
- Expand mat2x2_mul doc to show which indices are used/dropped and
  the row-major 2x2 product layout
- Add three unit tests for mat2x2_mul: identity, scaling, and 90°
  rotation (regression guard for the Trm computation correctness)

page.rs:
- Remove spurious .clone() in MoveNextLineShow / MoveNextLineShowSpaced:
  bytes/text are &Vec<u8> from &Operator, not from self
- Add comment: trm is stable across the glyph loop (translation
  components don't affect the 2×2 submatrix)
- Add comment: pen advance applies even when make_glyph returns None
  (PDF §9.4.4 requirement)
- Fix render mode comment: modes 4-6 would paint + clip, not invisible;
  note this as a known limitation since clip accumulation is not yet impl
- Log debug when Tz 0 % override fires (silent before)
- Guard blit_image against zero-size images and non-finite CTM corners

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Implement DCTDecode (JPEG) and JPXDecode (JPEG 2000) image decoding

- DCTDecode via zune-jpeg: handles Luma (grayscale), RGB, and CMYK
  JPEGs; CMYK is converted to RGB via complement inversion
- JPXDecode via jpeg2k/OpenJPEG: handles all bit depths (8/16) and
  channel counts (L, La, RGB, RGBA), downscaling 16-bit to 8-bit via
  high-byte extraction
- Both decoders log a debug message when PDF dict dimensions differ from
  the decoded image dimensions and use the image's own dims as authoritative
- Stale do_xobject comment updated to reflect new filter support

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Hardening pass — logic, duplication, and idioms
- Eliminate duplication, extract shared helpers, split god files
- Hardening pass on refactor commit

dict_ext: drop Object import; use as_bool() instead of manual match for
get_bool (consistent with get_name/get_i64); downgrade trait from pub to
pub (redundant_pub_crate inside a pub(crate) module)

text_ops: GlyphRecord fields use plain pub on a pub(super) struct —
redundant pub(super) per-field removed (idiomatic)

testutil: rect_path uses .expect() with per-step messages instead of
.unwrap() so test failures identify which builder call failed

fill/parallel: strip redundant per-item #[cfg(feature = "rayon")]
attributes — the module is only compiled when the feature is set, making
all per-item cfg attrs dead weight; replace stale type-layout comment
with a concise aliasing-safety note

stroke/path: guard make_dashed_path against subnormal line_dash_total
(< f64::EPSILON instead of == 0.0) to prevent splash_floor overflow on
phase / line_dash_total with tiny non-zero totals

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Fix image SMask — skip images whose soft mask can't be decoded
- Harden SMask decoding — validation, overflow safety, correct defaults
- Implement Form XObject recursive execution
- Implement Encoding/Differences array for Type 1 / TrueType fonts
- Implement ExtGState opacity and graphics parameter overrides
- Refuse to open PDFs containing JavaScript
- Implement W/W* clip path operators
- Harden clip path implementation
- Add ROADMAP.md

Replaces the memory-only tracking with a proper in-repo roadmap.
Phase 1 (native interpreter) lists what's done and what's next.
Phases 2–4 cover raster perf, coverage completeness, and GPU work.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Split Phase 1 into blocking/nice-to-have/parking-lot, ordered by priority
- Add hardware context to Phase 2/4; corpus note on image decode dominance
- ICCBased/Indexed/CMYK colour spaces + fmt cleanup
- Hardening pass on colour space decoding
- Wire ExtGState blend modes (BM key)
- CCITTFaxDecode Group 3 1D (K=0) support
- Inline images (BI ID EI) + RunLengthDecode filter
- Shading (sh) — axial and radial gradients wired through
- Mark Phase 1 complete; update preamble to reflect native-only CLI
- Hardening pass: shading, inline image, and run-length decode

- shading/eval_stitching: validate bounds.len() == num_fns-1; log::warn
  and fall back to first sub-function on malformed Type 3 function dicts
  instead of panicking or silently accessing out-of-bounds index
- shading/eval_stitching: clamp idx to num_fns-1 as a second safety net
- shading/resolve_axial, resolve_radial: reject non-finite Coords before
  and after CTM transform (log::warn + return None)
- shading/ctm_scale: fall back to 1.0 on non-finite CTM (NaN/Inf)
- shading: upgrade ShadingType unsupported log from debug → warn so it
  surfaces in normal usage
- renderer/do_shading: upgrade missing-shading log from debug → warn
- image/decode_run_length: cap output at 256 MiB to prevent adversarial
  OOM from a crafted RunLengthDecode stream
- Tests: eval_stitching_wrong_bounds_count_falls_back,
  ctm_scale_nan_falls_back_to_one, ctm_scale_inf_falls_back_to_one,
  run_length_truncates_at_max_output (104 tests total, all passing)

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Phase 2: FDot16 fixed-point edge stepping in scanner

Add `dxdy_fp: i32` (16.16 fixed-point) to `XPathSeg`, computed as
`(dxdy * 65536.0).round()` with i32-range saturation.

The scanner's sloped-segment inner loop now steps the right-edge
accumulator as `xx1_fp += dxdy_fp` (integer add per scanline) rather
than the previous `f64` add `xx1 += dxdy`.  The accumulator is still
initialised from `f64` for the first row to preserve accuracy; the
per-row hot path is integer-only.

Benefits:
- Eliminates f64 dependency chains in the scan-conversion inner loop
- Integer arithmetic is trivially vectorizable; f64 is not
- 1/65536 ≈ 1.5e-5 px/row precision — error accumulates to at most
  one pixel per ~65k scanlines, far beyond any real page height

Also mark Phase 2 items 1–3 complete in ROADMAP; only sparse tile
rasterisation remains.

4 new tests: dxdy_fp_matches_dxdy_for_slope_one, _half_slope,
_zero_for_horizontal, _zero_for_vertical (235 raster tests total).

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Phase 2 complete; expand Phase 4 GPU strategy
- Add Phase 2.5 AVX-512 specialisation items
- Mark Phase 4 item 1 (nvJPEG) complete
- Mark Phase 4 nvJPEG complete, expand implementation notes
- Phase 2.5 — mark implemented CPU/SIMD features as complete
- API correctness pass against current stable docs
- Hardening pass + ROADMAP API audit notes
- Type 0 / CIDFont support + OOM safeguards
- Hardening + fmt pass on Type 0 / CIDFont code
- Implement PatternType 1 tiling patterns (scn/SCN)
- Implement text render modes 4–7 (text-as-clip)
- Exact inverse-affine image sampling for rotated/sheared images
- Implement Type 4/5 Gouraud mesh; fix OOM test
- Hardening pass on Type 4/5 mesh and BitReader
- Implement Types 6/7 (Coons patch / tensor-product patch mesh)
- Hardening pass on Types 6/7 implementation
- Implement JBIG2Decode via hayro-jbig2
- Implement Optional Content Group (OCG / layer) support
- Implement annotation appearance rendering (PDF §12.5)
- Mark Phase 1 parking lot complete
- Implement PDF transparency groups (§11.6.6)
- Defer halftone screens (print RIP only), Phase 3 effectively complete
- Fix annotation BBox bug, transparency group hardening, serial test execution

Annotation rendering fix (critical):
- render_one_annotation was calling read_rect() (looks for Rect key) on an
  appearance stream dict that has BBox, not Rect — silently returning None
  and skipping all annotations.  Now uses form.bbox which form_from_stream_id
  already populated correctly.  Removes the redundant second doc.get_object()
  call entirely.

Transparency group hardening:
- Use and_then instead of map so a non-finite BBox/CTM falls back to rendering
  without a group rather than casting NaN to i32 (UB on some platforms).
- Capture parent fill_alpha and blend_mode before gstate.save() so the group
  is composited using the invoking context's opacity, not the form's final state.

Shared helper:
- Extract read_f64_n<const N> (pub(crate)) in resources/mod.rs; rewrite
  read_bbox and read_matrix as one-liners on top of it.  read_rect in
  page/mod.rs also delegates to it, eliminating duplicate parsing loops.
- read_bbox now normalises inverted axes (same as read_rect), preventing
  the debug_assert panic in begin_group on malformed PDFs.

Serial test execution:
- Add [test] test-threads = 1 to .cargo/config.toml.  Concurrent tests with
  multi-hundred-MiB working sets OOM the machine under cargo test --lib.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Cargo fmt

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Wire GPU tile fill into fill_path dispatch + refactor
- Mark Phase 4 item 3 fully complete
- Review pass on GPU fill helpers
- Bake ICCBased CMYK CLUT from moxcms for accurate colour conversion
- Add CLAUDE.md — crate map, build/test commands, OOM rules, GPU context

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Cargo fmt

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Mark Phase 2.5 complete; Phase 4 ICC item complete
- Implement bpc 2, 4, 16 image decoding
- Harden bpc 2/4/16 image decoding
- Implement CCITTFaxDecode K>0 (Group 3 mixed 2D / T.4 MR)
- Hardening pass: --gray/--mono and CCITTFax K>0

cli/render.rs:
- rgb_to_gray: replace manual x*3 indexing with chunks_exact(3) iterator
  to eliminate the implicit bounds-arithmetic; document the stride/width
  relationship; add width-cast comment
- gray_to_mono: slice to [..w] explicitly before zipping; document the
  50%-midpoint threshold convention matching pdftoppm
- collapse duplicate intermediate binding in mono path: gray_to_mono(&rgb_to_gray(&rgb))
- shorten identical unreachable! messages (same text three times)

encode/pbm.rs:
- remove spurious #[expect(cast_possible_truncation)] on u32→usize (clippy
  does not fire this lint for that cast); replace with brief inline comment

pdf_interp/src/resources/image.rs — HayroCcittCollector:
- finish() / next_line(): replace `(width - col) as usize` with
  `usize::try_from(…).unwrap_or(0)` so the intent is explicit and the
  safe-subtraction invariant is documented
- decode_ccitt_g3_2d: fix truncation bug — a malformed stream that emits
  more pixels than p.capacity would leave data_out.len() > p.capacity;
  the previous `resize` only extended, never truncated. Now:
  truncate first if over-long, then resize-with-white if short.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Implement Type 1 (function-based) shading via pre-sampled grid
- Hardening pass — BBox intersection, casts, mul_add, dedup
- Record Apr 2026 benchmark results and /Rotate gap
- Fix /Rotate and CropBox page geometry
- Phase 0 complete, Phase 5 deskew algorithm decided
- New library crate — raster_pdf API + deskew foundation
- Review pass: hardening, logic, idioms, edge cases, docs

gpu/nvjpeg2k.rs:
- Add NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED constant (was magic 9 in comments)
- Remove redundant debug_assert_eq! on structurally-guaranteed comp_infos.len()
- Promote debug_assert_eq! in copy_and_interleave to assert! — cheap per-decode,
  guards against silent data corruption from future refactoring
- swap_remove(0) instead of remove(0) for Gray plane (no-op perf, correct idiom)
- Tighten NvJpeg2k::Drop comment: null checks are defence-in-depth only

gpu/shim/nvjpeg2k_shim.cpp:
- Drop magic number "(9)" from header comment; constant name is self-documenting

pdf_raster/render.rs:
- Replace PageIter sentinel hack (Deskew(String::new()) placeholder) with
  Option<Result<RenderState, RasterError>> — exhaustion and error yield are
  now structurally distinct, not distinguished by a never-read sentinel value
- Add InvalidOptions error variant: validate dpi > 0, first_page >= 1,
  first_page <= last_page before opening the document; callers get a clear
  error message instead of silent empty output or a confusing downstream panic
- Cache doc.get_pages() in RenderState (built once): eliminates O(n²) cost
  from calling it per-page on multi-page documents

pdf_raster/lib.rs:
- Document dpi > 0, first_page >= 1, last_page >= first_page constraints
- Doc example: replace .expect() with match to show proper error handling
- Add InvalidOptions to raster_pdf # Errors list

pdf_raster/deskew/rotate.rs:
- Inline bilinear() into rotate_cpu(): removes per-pixel function-call overhead
  and allows the compiler to eliminate the redundant w/h loads from Bitmap
- Precompute sx_max/sy_max bounds from w/h once per frame instead of per-pixel
- Fix bounds check: x0 > sx_max (where sx_max = w-2) is semantically identical
  to the old x0+1 >= w but avoids the addition and clarifies the 2×2 requirement
- Update module doc: note the 2×2 neighbourhood constraint on the last valid origin

pdf_raster/deskew/detect.rs:
- assert!(factor > 0) in downsample() — factor=0 would divide by zero; the
  constant DOWNSAMPLE=4 can never trigger this but explicit is better than silent

ROADMAP.md: mark completed work items, add remaining GPU rotation TODO

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Mark CLI thin-wrapper item complete
- Review pass 2: harden render pipeline and CLI output safety

- render_page_rgb: reject non-finite/non-positive scale before any page I/O
- open_session: log GPU init failure with actionable hint instead of silently
  dropping it
- PageIter::next Err arm: remove tautological .expect; use take()?.map()
- bitmap_to_vec: remove unused h variable
- lib.rs: correct # Panics doc (GPU driver bugs, not normal operation);
  fix doc example unwrap() → expect()
- CLI render_page: extract MONO_THRESHOLD const (128) and reference it in
  gray_to_mono; write to .tmp then rename atomically so a failed encode never
  leaves a partial output file at the final path
- ROADMAP: mark second review pass complete

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Review pass 3: correctness, idioms, and hardening across library and CLI

render.rs (library):
- open_session: derive total_pages from the pages map (was calling get_pages twice)
- render_page_rgb: invalid scale returns InvalidOptions, not PageDegenerate
- PageIter::next Err arm: replace map(|_|unreachable!()) with explicit match
- Sync assertion: compile-time const fn verifies RasterSession: Sync
- #[expect] reasons corrected: remove erroneous cast_sign_loss on f64→f32

deskew/detect.rs:
- rayon import moved to module level
- Coarse sweep: eliminate two intermediate Vec allocations; use par_iter reduce
- SWEEP_STEPS >= 2 compile-time assert (infinite loop guard)
- n_rows - skip: saturating_sub + debug_assert guard
- assert! → debug_assert! in private downsample
- Remove false AVX-512 auto-vec claim (scatter writes are not vectorisable)
- #[expect] cast_sign_loss removed for f32→i32 (lint does not apply to this cast)
- Rename misleading test; fix refine/binary-search terminology in doc

deskew/rotate.rs:
- Correct "CCW positive" → "CW positive" throughout (the matrix is CW-positive;
  two matching sign conventions made deskew work correctly but docs were wrong)
- Fix Vec OOM comment: panics, not aborts

cli/args.rs:
- #[allow] → #[expect] on struct_excessive_bools with reason
- DPI args (−r, −−rx, −−ry): validated ≥ 1 at the CLI boundary
- jpeg_quality: validated in range 0..=100
- OutputFormat implements Display; error messages use {} not {:?}
- Remove 13 redundant default_value_t = false on bool fields

cli/main.rs:
- --odd and --even mutual exclusion enforced with early exit
- open_session error now walks the full source chain (was printing top level only)

cli/render.rs:
- fs::rename failure path also removes the temp file

lib.rs:
- deskew field doc: note GPU rotation is not yet implemented (was stated as done)

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Mark GPU deskew rotation complete
- Hardening, idiom, and logic review pass
- Close Phase 5, open Phase 6
- Implement UserUnit scaling and effective_dpi
- Review pass: harden UserUnit, dedup page-ID lookup, fix docs

- Extract resolve_page_id() helper used by both page_size_pts and
  parse_page, eliminating the double get_pages() call (and double
  bounds check) in each function.

- UserUnit validation: check is_finite() before the range test so that
  a NaN/Inf Real object (which passes NaN comparisons silently) is
  caught; also detect and report non-numeric UserUnit objects using
  lopdf's enum_variant() for a clear type-error message instead of a
  misleading "0 outside [0.1, 10.0]".

- Fix render_page_rgb # Errors doc: scale ≤ 0 now returns InvalidOptions
  (not PageDegenerate as the old doc said); add InvalidPageGeometry entry.

- Fix render_one effective_dpi comment: UserUnit:2.0 doubles effective DPI
  (larger physical units → more DPI per pixel), not halves it.

- Fix #[expect] reason on effective_dpi cast: state concrete value bounds
  (dpi ≤ ~3400, user_unit ≤ 10 → product ≤ ~34 000, well within f32).

- Fix RenderedPage.dpi doc: remove circular cross-reference to
  effective_dpi; clarify that effective_dpi is always the right value
  to pass downstream.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
- Add RenderDiagnostics (Phase 6)
- Mark UserUnit and RenderDiagnostics complete in Phase 6
- Harden RenderDiagnostics — fix rotated-page PPI bug, add const guard
- Add suggested_dpi (Phase 6 DPI auto-selection hint)
- Add render_channel — pipelined render + OCR (Phase 6)
- Harden render_channel and suggested_dpi
- Consolidate obj_to_f64, migrate tiling.rs to shared helpers
- Consolidate 4 resolve_dict variants into mod.rs
- Hardening pass on obj_to_f64/read_f64_n/tiling
- Hardening pass on resolve_dict/resolve_stream_dict
- Fix tokeniser hang on `>>`, fix render_page example, clean unused import
- Hardening pass — fix sentinel loop, EOF backslash, cast cleanup, new tests
- Cow/Box audit — eliminate redundant allocations
- Hardening pass — logic fixes, edge cases, dead code, new tests
- Fix tokeniser hang on stray ) and ] outside container contexts

### Raster

- Add image module (Phase 2 step 5)
- Harden image module (review pass)
- Add shading module — axial, radial, function patterns + Gouraud triangles
- Hardening pass on shading and transparency modules
- Hardening pass on fill, stroke, and glyph modules
- Tier 2 — [u16;16] compositing fast path with LLVM auto-vec
- Tier 3 — two-pass counting-sort eliminates per-row Vec allocs
- Sparse nonempty_rows fill loop — skip empty scanlines
- Hardening pass — overflow guards and invariant fixes
- Eliminate draw_span / draw_span_band duplication via RowSink
- Hardening pass on RowSink commit
- Aa_coverage_span with AVX-512 BITALG acceleration
- Hardening pass on aa_coverage_span
- Movdir64b non-temporal solid fill (Phase 2.5 item 3)
- Hardening pass on movdir64b fill
- Eliminate duplicate simple_pipe/make_clip/make_pipe test helpers
- Hardening pass — simple_pipe delegates to make_pipe, add docs

### Refactor

- Final dedup pass — unused imports, missing pub(super) docs, regenerate golden refs

### Renderer

- Extract GPU fill paths and annotation rendering into submodules
- Hardening pass — fix shear transform, silent failures, depth limit

### Resources

- Extract function eval and patch machinery into submodules
- Extract codec decoders and inline parser into submodules
- Hardening pass on function eval and patch machinery
- Hardening pass — fix overflow, polarity, and silent truncation bugs

### Testing

- Shellcheck clean, add dry-run to both scripts
- Feature-matrix benchmark + build helper, gitignore bins
- Hardening pass on all four shell scripts
- Golden image regression suite


