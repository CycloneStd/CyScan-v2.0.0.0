# CyScan v2

## Product Vision, System Concept, Technical Direction, and Development Blueprint

**Organization:** Cyclone Studios\
**Project:** CyScan v2\
**Document type:** Comprehensive project description and working product
blueprint\
**Status:** Consolidated vision and technical baseline --- not every
capability described here is implemented or validated\
**Last consolidated:** 31 December 2026

------------------------------------------------------------------------

## 1. Executive summary

CyScan v2 is a 3D digitization and spatial-commerce initiative by
Cyclone Studios. Its central purpose is to make it practical to
transform physical objects into useful digital 3D assets using
accessible capture methods such as ordinary photographs and video, then
make those assets available through interactive digital experiences.

The immediate product direction is a platform that connects three
capabilities:

1.  **Capture and digitization:** A person or business captures an
    object using a phone or camera.
2.  **Automated 3D processing:** CyScan processes the captured images or
    video, reconstructs a 3D representation, improves and optimizes the
    resulting asset, and prepares it for delivery.
3.  **Interactive use and commerce:** The resulting 3D asset can be
    published, inspected in a viewer, and---where the asset and device
    support it---placed or viewed in augmented reality.

The initial commercial use case is product digitization for a
marketplace, with furniture, household objects, and *imitako* among the
intended categories. Clothing and more complex categories are
longer-term possibilities because they introduce different capture,
geometry, material, and fitting requirements.

CyScan should not be understood as only a scanning application or a
single photogrammetry script. The broader ambition is to develop a
reusable 3D digitization pipeline and product platform: capture,
reconstruction, quality control, asset optimization, delivery, viewing,
and marketplace integration.

The system should be built in stages. A technically impressive
reconstruction is not automatically a commercially useful product.
CyScan must produce assets that are sufficiently complete, visually
convincing, lightweight, easy to view, and reliable for the intended
use.

## 2. Project identity and relationship to Cyclone Studios

CyScan is a project developed under **Cyclone Studios**, a company
co-founded by five students from Rwanda Coding Academy. It contributes
to the studio's broader direction in 3D reconstruction, spatial
computing, augmented reality, and interactive digital experiences.

Cyclone Studios' long-term direction is to build spatial-technology
capability originating from Rwanda. CyScan is one practical product
direction within that ambition: converting physical objects and products
into digital representations that can be used in online and immersive
experiences.

CyScan should therefore be developed with two levels of ambition in
mind:

-   **Near term:** Deliver a working, demonstrable product-digitization
    workflow and a focused marketplace experience.
-   **Long term:** Build reusable technology and infrastructure that can
    support a wider range of 3D digitization and spatial-commerce
    applications.

## 3. The problem and opportunity

Online product listings often rely on a small number of flat
photographs. Those images can make it difficult for a customer to
understand an item's shape, proportions, details, and appearance from
different viewpoints.

Businesses may also lack an affordable and repeatable way to create
usable 3D representations of their products. Professional scanning
workflows can require specialist equipment, software, skills, and time.

CyScan aims to reduce that friction by making image- and video-based
digitization more accessible.

### 3.1 Problems CyScan intends to address

-   Customers cannot freely inspect a product from every angle when only
    a few photographs are provided.
-   Sellers may not have the equipment or expertise needed to create 3D
    product assets.
-   Creating, cleaning, optimizing, and publishing 3D assets can involve
    several disconnected tools and manual steps.
-   Large or poorly optimized 3D files can be slow to load on ordinary
    devices.
-   A 3D model is not useful to a marketplace unless it can be
    delivered, displayed, and maintained reliably.
-   Different device ecosystems require appropriate asset formats and
    viewing experiences.

### 3.2 The opportunity

CyScan can create value by connecting relatively accessible capture with
an automated processing pipeline and a customer-facing 3D experience. It
can help sellers present products more informatively and help buyers
understand products before making a decision.

The initial focus should remain narrow enough to validate the complete
workflow. The system can expand to more object types and industries once
capture quality, processing reliability, and customer value have been
demonstrated.

## 4. Product vision

**CyScan's vision is to make physical products and objects digitally
inspectable by turning ordinary visual captures into optimized,
interactive 3D assets.**

A seller should be able to capture an object, submit the capture, and
receive a usable 3D asset without needing to understand the internal
reconstruction algorithms.

A buyer should be able to open a product listing, rotate and inspect the
object in 3D, and use an AR experience when supported. A seller or
administrator should be able to manage the resulting asset and its
relationship to the product listing.

### 4.1 Intended user experience

The ideal high-level experience is:

1.  A seller chooses a product to digitize.
2.  CyScan provides capture guidance appropriate to that type of object.
3.  The seller records a video or takes a set of photographs.
4.  The capture is uploaded or submitted to the processing system.
5.  CyScan checks whether the input is usable and identifies capture
    problems.
6.  The reconstruction pipeline processes the input.
7.  The system generates one or more 3D representations and supporting
    metadata.
8.  Automated quality checks evaluate the result.
9.  The asset is optimized for the intended delivery channels.
10. The seller or an authorized reviewer approves the asset.
11. The asset is attached to a product listing or delivered to the
    customer.
12. A buyer views the product in an interactive 3D viewer and, where
    supported, an AR experience.

The final product should hide unnecessary technical complexity from
sellers and buyers while exposing useful processing status, quality
information, and controls to operators and developers.

## 5. Target users and initial use cases

### 5.1 Primary users

**Sellers and small businesses** - Capture products without operating a
specialist 3D scanner. - Submit images or videos for processing. -
Review and publish digitized products. - Reuse 3D assets in listings and
other sales channels.

**Marketplace customers** - Inspect a product interactively. - Rotate
and zoom the 3D representation. - Understand visible details and
proportions more clearly than with a small set of static images. - Use
supported AR viewing to understand how an object may appear in a
physical environment.

**CyScan operators and administrators** - Monitor processing jobs. -
Review failed or low-quality captures. - Inspect reconstruction outputs
and quality reports. - Approve, reject, or request a recapture. - Manage
storage, assets, and delivery.

**Developers and integration partners** - Integrate the digitization
pipeline or viewer into other applications. - Consume processed assets
and metadata through defined interfaces. - Extend the system with
additional capture and reconstruction methods.

### 5.2 Initial object categories

The initial direction discussed includes:

-   Furniture.
-   Household objects and products.
-   *Imitako* and other suitable cultural or decorative objects.

Clothing is a possible later category. It should not be treated as
equivalent to rigid-object scanning: fabric is deformable, often
reflective or thin, and changes shape with pose. A clothing digitization
product may need specialized capture protocols, body or garment
representations, and different reconstruction methods.

### 5.3 Future application areas

The underlying pipeline may later support: - Broader e-commerce
catalogues. - Product visualization for manufacturers and
distributors. - Cultural heritage and artifact digitization. - Tourism
and interactive exhibits. - Real-estate or interior visualization. -
Industrial asset visualization and documentation.

These are expansion opportunities, not claims about the initial release
scope.

## 6. What CyScan should and should not be

### CyScan should be

-   A guided capture-to-3D workflow.
-   A modular reconstruction and asset-processing system.
-   A quality-aware pipeline that can detect weak captures and
    questionable outputs.
-   A platform that produces optimized deliverables for interactive
    applications.
-   A foundation for marketplace and AR integration.
-   Designed to evolve as reconstruction methods and hardware improve.

### CyScan should not be presented as

-   A guaranteed replacement for professional metrology or industrial
    scanning.
-   A system that can reconstruct surfaces never visible in the source
    capture.
-   A CAD system that automatically produces engineering-grade solids.
-   A guarantee of accurate real-world dimensions without calibration or
    known scale.
-   A system in which every object can be reconstructed equally well
    from any video.
-   A single AI model that magically performs every stage of 3D
    digitization.

The product must communicate limitations honestly. Visual usefulness,
geometric accuracy, and suitability for a particular application are
different properties.

## 7. Core system capabilities

The intended system can be divided into the following capability areas.

### 7.1 Capture guidance and ingestion

CyScan should accept: - A directory or collection of still
photographs. - A video from which suitable frames can be extracted. -
Later, capture sessions submitted directly through a mobile or web
application.

Ingestion should validate file types, decodeability, image dimensions,
and basic metadata. It should preserve the original input and record the
relationship between source files and derived frames.

Capture guidance should help users provide: - Sufficient coverage around
the object. - Overlapping views. - Consistent focus and exposure. -
Limited motion blur. - Useful viewpoints, including difficult sides and
details. - A stable object and environment where possible.

A guided capture interface is a product capability; the existing
technical pipeline's image validation is only one part of that
experience.

### 7.2 Input quality assessment

Before expensive reconstruction begins, the system should assess whether
the capture is likely to work.

Useful checks include: - File decoding and image integrity. -
Resolution. - Brightness and exposure. - Blur and sharpness. - Duplicate
or near-duplicate frames. - Coverage and viewpoint diversity. - Whether
enough images overlap. - Whether the subject is moving or changing
shape. - Whether the scene contains conditions that make reconstruction
unreliable.

The system should distinguish between: - **Hard failures:** corrupted or
unreadable inputs. - **Warnings:** inputs that may reduce quality. -
**Recapture recommendations:** missing coverage or severe capture
problems. - **Accepted input:** sufficiently suitable for the selected
processing path.

### 7.3 Reconstruction

CyScan should support more than one representation strategy because a
triangle mesh and a Gaussian-splat scene solve different problems.

**Photogrammetry / structure from motion** - Detects and matches visual
features across images. - Estimates camera positions and orientations. -
Builds a sparse representation of scene geometry. - Supports later dense
reconstruction and mesh generation.

**Dense reconstruction** - Estimates depth from multiple views. - Fuses
depth estimates into a dense point cloud. - Can produce a surface mesh.

**Mesh reconstruction** - Converts point-cloud information into a
surface. - Produces a conventional geometry asset that can be edited and
used in many 3D tools. - Can be simplified and textured for real-time
applications.

**3D Gaussian Splatting (3DGS)** - Represents a captured scene using
many colored, oriented 3D Gaussian primitives. - Can provide visually
compelling novel-view rendering. - Is useful for interactive scene
visualization. - Is not interchangeable with a clean, editable triangle
mesh and does not automatically provide a reliable physical surface.

The system should select a representation based on the intended use,
capture, quality requirements, device constraints, and processing cost.
It should not force every object through every reconstruction path.

### 7.4 Asset cleanup and optimization

A raw reconstruction is not necessarily a deliverable. CyScan should
support: - Removal or reduction of obvious reconstruction artifacts. -
Mesh simplification. - Texture resizing and compression. - Normal and
orientation correction where reliable. - Geometry and material
validation. - File-size optimization. - Level-of-detail or alternate
asset variants where justified. - Packaging and metadata generation.

Automated cleanup should be conservative and measurable. A visually
plausible cleanup can also remove valid details or create false
surfaces. Important transformations should be recorded so that outputs
remain traceable.

### 7.5 Export and delivery

Potential output types include:

  -----------------------------------------------------------------------
  Output                              Intended use
  ----------------------------------- -----------------------------------
  OBJ + MTL + textures                Interchange and conventional 3D
                                      editing workflows

  GLB / glTF                          Web delivery and supported
                                      real-time/mobile viewers

  USDZ                                Apple ecosystem and AR Quick Look
                                      workflows

  Gaussian-splat formats such as SPZ  Splat-based interactive viewers
  or compatible PLY variants          

  Preview renders                     Review, reporting, and fallback
                                      product imagery

  JSON metadata and reports           Quality, dimensions, provenance,
                                      and pipeline status
  -----------------------------------------------------------------------

Not every reconstruction should produce every format. The delivery
system should generate only the outputs required for the selected
product experience.

### 7.6 Interactive 3D viewing

A marketplace viewer should allow customers to: - Rotate around the
product. - Zoom in and out. - Inspect the visible surfaces. - Reset the
camera and return to a useful default view. - Load a product asset
efficiently. - Use a fallback image or preview if the 3D asset cannot
load.

The viewer should be tested on realistic mobile devices and network
conditions. A large file that works only on a powerful development
computer is not a successful marketplace asset.

### 7.7 Augmented reality

AR is an important intended product capability, but it depends on
suitable asset preparation and device support.

Potential paths include: - GLB/glTF-based workflows on compatible
Android viewers. - USDZ and AR Quick Look on Apple devices. - Native
application integration using frameworks such as RealityKit where
appropriate.

AR assets need suitable scale, orientation, origin, geometry, texture
resolution, and file size. A model with arbitrary reconstruction scale
should not be presented as correctly sized in a room.

## 8. Technical architecture

CyScan should use a modular pipeline rather than a monolithic script.
Each processing stage should have clear inputs, outputs, configuration,
logs, metrics, and failure states.

A high-level architecture is:

``` text
Capture source
  ├── Photos
  └── Video
       |
       v
Ingestion and frame extraction
       |
       v
Input validation and capture-quality assessment
       |
       v
Image preparation and feature extraction
       |
       v
Camera pose estimation / sparse reconstruction
       |
       +-------------------------------+
       |                               |
       v                               v
Dense depth and point cloud       Splat preparation
       |                               |
       v                               v
Mesh reconstruction               3DGS training
       |                               |
       v                               v
Mesh cleanup and texturing        Splat cleanup / compression
       |                               |
       v                               v
Mesh export and validation        Splat export and validation
       |                               |
       +---------------+---------------+
                       |
                       v
             Asset quality evaluation
                       |
                       v
             Delivery and asset registry
                       |
             +---------+---------+
             |                   |
             v                   v
       3D marketplace         AR experiences
          viewer              and integrations
```

This is a conceptual architecture. The exact execution order and
branches should be determined by the chosen reconstruction method and
object category.

### 8.1 Pipeline-stage contract

Each stage should declare: - Stage name and version. - Required upstream
stages. - Input paths or references. - Configuration values that affect
its result. - Output paths and output schema. - Start and completion
timestamps. - Status and error information. - Logs and measurable
metrics. - A reproducible input/configuration fingerprint.

A stage should be rerunnable without unnecessarily repeating successful
upstream work. If its inputs and relevant configuration have not
changed, a completed stage may be reused. Forced reruns should be
explicit.

### 8.2 Job and run management

Each reconstruction should have a unique run identifier and a dedicated
workspace. The system should preserve: - Original input references. -
Resolved configuration snapshot. - Stage outputs. - Logs. - Metrics. -
Failure details. - Final deliverables. - Checksums and manifest
information.

A job should have explicit states such as queued, running, succeeded,
failed, cancelled, or awaiting review. The exact state model should be
consistent across the CLI, backend, and user interface.

### 8.3 Quality and provenance

CyScan should record where an asset came from and how it was produced: -
Source capture identity. - Capture and processing configuration. - Tool
and model versions. - Reconstruction method. - Processing history. -
Quality checks and warnings. - Export settings. - Output hashes.

This makes results easier to debug, reproduce, compare, and audit.

## 9. Technical direction and tools

The following technologies reflect the project's previous technical work
and current direction. They are not all mandatory for every stage, and
versions must be checked before production use.

### 9.1 Python

Python is suitable for orchestration, experimentation, image processing,
integration with reconstruction libraries, and ML-related components.

Previously used or considered: - Python 3.11 or newer. - OpenCV for
image ingestion and processing. - NumPy for numerical operations. -
PyYAML for configuration. - SQLite for inspecting COLMAP databases. -
pytest for tests. - ffmpeg for video processing and frame extraction.

### 9.2 COLMAP

COLMAP has been used for: - Feature extraction. - Feature matching. -
Camera registration and pose estimation. - Sparse reconstruction. -
Image undistortion. - Dense depth estimation and fusion. - Mesh
reconstruction and texturing.

Matching strategy matters. Exhaustive matching can be expensive as the
number of images grows; sequential matching can be more efficient for
ordered video frames but depends on adequate overlap and sequence
quality.

### 9.3 OpenMVS

OpenMVS was part of an earlier Scan-to-3D implementation direction for
dense point-cloud processing, mesh reconstruction, and texturing. It
should be treated as an available historical implementation path, not
assumed to be the definitive CyScan v2 architecture.

### 9.4 3D Gaussian Splatting

The earlier proof-of-concept used gsplat and GPU-backed training for
splat reconstruction. Splatting is a complementary representation for
visual scene exploration, not a substitute for all mesh workflows.

### 9.5 Blender

Blender has been used or considered for: - Import and export. - Mesh
conversion. - GLB and USDZ production. - Texture and geometry
inspection. - Headless validation. - Preview renders.

### 9.6 Rust and C++

Rust and C++ are potential choices for performance-critical or
systems-level components as the pipeline matures. They should be
introduced where profiling demonstrates a real need, such as
high-throughput processing, robust job execution, memory-sensitive
operations, or production services.

Python should not be removed merely for the sake of using a compiled
language. A practical architecture can combine Python-based scientific
tooling with Rust or C++ components behind clear interfaces.

### 9.7 Web and mobile viewing

The previous viewer direction included: - Three.js for browser rendering
and camera controls. - Spark.js for Gaussian-splat rendering. - GLB/glTF
for conventional 3D web assets. - USDZ and Apple AR Quick Look for Apple
AR delivery. - Android-compatible GLB viewing workflows.

The final viewer and app stack remains a product-level decision and
should be validated against performance, device compatibility, and user
experience requirements.

## 10. Earlier Scan-to-3D proof of concept

CyScan's development history includes a command-line Scan-to-3D
pipeline. This is valuable technical groundwork, but it should not be
confused with a completed marketplace product.

The earlier pipeline accepted photographs or extracted video frames and
generated: - Textured triangle meshes. - OBJ/MTL/texture bundles. - GLB
exports. - USDZ exports. - Gaussian-splat scenes. - Preview renders and
reconstruction reports.

Its staged mesh path was:

``` text
ingest -> validate -> features -> sparse -> undistort
       -> dense -> mesh -> export -> ar
```

Its splat path shared early preparation and then branched:

``` text
ingest -> validate -> features -> sparse -> undistort -> splat
```

The earlier implementation included: - Frame extraction and
sharpness-based frame selection. - Image decoding, resolution,
brightness, and blur checks. - COLMAP feature extraction and matching. -
Sparse camera reconstruction. - Registration-quality gates. - Dense
reconstruction on remote GPU infrastructure. - Poisson meshing and mesh
simplification. - Texturing and export. - AR-oriented mesh
preparation. - Gaussian-splat training and cleanup. - Stage manifests,
logs, reports, and delivery packaging. - A browser-based splat viewer.

### 10.1 Historical proof-of-concept observations

One recorded development run used 128 source photographs. The documented
run reported: - 125 accepted images and 3 rejected as blurry. - 125 of
125 accepted images registered in sparse reconstruction. - 89,634 sparse
3D points. - Approximately 3.34 million fused dense points. - A textured
mesh of approximately 899,501 faces. - An exported GLB of approximately
136 MB. - A reduced AR GLB of approximately 15.2 MB. - A Gaussian-splat
output reduced from approximately 952,476 to 389,418 splats after
cleanup.

The run used a Tesla T4 GPU with 15 GB of memory. Dense reconstruction
took roughly 113 minutes in that observed run. These are historical
development observations, not current performance guarantees or
acceptance benchmarks.

### 10.2 Lessons from the earlier implementation

The earlier work established that a full capture-to-asset workflow is
technically possible, while also exposing important problems: - Large
outputs can be unsuitable for web delivery without optimization. - Dense
reconstruction can be compute- and memory-intensive. - Remote GPU
sessions introduce reliability and transfer concerns. - Reconstruction
scale is arbitrary unless a known reference is introduced. - Coordinate
orientation can be ambiguous. - Missing surfaces cannot be recovered
reliably from viewpoints that were never captured. - Splat cleanup can
improve presentation but does not guarantee geometric correctness. -
Visual quality metrics do not prove physical accuracy.

These lessons should inform CyScan v2 architecture and product claims.

## 11. Scale, orientation, and measurement integrity

A critical technical distinction is the difference between a visually
convincing model and a metrically accurate model.

Structure-from-motion commonly reconstructs geometry up to an unknown
scale. The model may have internally consistent shape but does not
inherently know whether a distance represents millimetres, centimetres,
or metres.

A known reference---such as a measured object dimension or a suitable
scale marker---can help establish scale. An ArUco marker was previously
explored as a possible scale reference in the project.

However: - The reference must be captured clearly. - Its physical
dimensions must be known. - Its location and orientation must be
interpreted correctly. - The scale estimate must be validated. - Scale
uncertainty should be recorded.

CyScan should distinguish: - **Unscaled visual asset:** useful for
visual inspection, with no verified real-world units. -
**Scale-calibrated asset:** scaled using a documented reference. -
**Measured/validated asset:** independently checked against appropriate
ground truth and tolerance requirements.

Orientation also needs care. Camera-derived up-direction estimates can
be unreliable for planar, incomplete, or confusing captures. The product
should provide a review or correction path rather than silently treating
every estimated orientation as correct.

## 12. Quality evaluation

CyScan needs quality evaluation at more than one level.

### 12.1 Capture quality

-   Image sharpness and blur.
-   Resolution and exposure.
-   Coverage and overlap.
-   Camera viewpoint diversity.
-   Duplicate-frame ratio.
-   Subject movement and background interference.

### 12.2 Reconstruction quality

-   Registered-image fraction.
-   Sparse point count and distribution.
-   Reprojection error.
-   Dense coverage and completeness.
-   Mesh holes and disconnected components.
-   Texture coverage and seams.
-   Splat artifacts and view consistency.

### 12.3 Delivery quality

-   File opens and parses correctly.
-   Geometry and textures are present.
-   Asset size is appropriate for target devices.
-   Viewer performance is acceptable.
-   Camera framing and orientation are sensible.
-   AR scale and placement behave as intended on supported devices.

### 12.4 Important metric caveats

Metrics must not be interpreted beyond what they measure: - Reprojection
error is an internal camera/feature fit measure, not proof of real-world
dimensional accuracy. - PSNR, SSIM, and LPIPS measure aspects of
rendered image similarity, not geometric correctness. - A mesh with many
polygons is not necessarily accurate. - A visually attractive splat
scene may not be a reliable physical surface. - A scale factor is only
as trustworthy as its reference and measurement process.

Quality thresholds should be defined per use case and validated against
real examples rather than chosen arbitrarily.

## 13. Known limitations and difficult subjects

The system should expect difficult cases, including: - Glass and
transparent objects. - Mirrors and highly reflective surfaces. - Glossy
objects with changing reflections. - Plain or featureless surfaces. -
Repeated patterns. - Thin structures and fine details. - Hair, foliage,
smoke, and other complex or moving structures. - Flexible fabrics and
deformable objects. - Objects with hidden or inaccessible sides. -
Scenes with moving people or objects.

A reconstruction can only represent what the capture supports. Occluded
or unseen surfaces may be missing or guessed by a reconstruction
algorithm.

CyScan should report uncertainty and capture limitations rather than
imply that every output is complete.

## 14. Compute, storage, and scalability

Reconstruction workloads can be expensive. The architecture should plan
for: - CPU and memory-intensive feature extraction and matching. -
GPU-intensive dense depth reconstruction and splat training. -
CPU-intensive meshing, simplification, and some texturing operations. -
Large intermediate datasets and output files. - Upload/download time for
remote processing. - Job retries and interrupted sessions. - Storage
lifecycle and cleanup.

The earlier implementation used Google Colab through a CLI-based remote
execution workflow for GPU-heavy stages. That was useful for
experimentation but should not be assumed to be the final production
execution environment.

A more mature deployment may use dedicated GPU infrastructure,
containers or controlled environments, a job queue, storage management,
and a status API. This is a future architectural direction, not a claim
that such infrastructure is already implemented.

## 15. Product platform beyond reconstruction

A complete CyScan product will need more than the reconstruction engine.

### 15.1 Seller-facing experience

-   Account and seller identity.
-   Product creation and metadata.
-   Capture instructions.
-   Upload and job status.
-   Processing warnings.
-   Preview and approval.
-   Recapture requests.
-   Asset publication and replacement.

### 15.2 Processing backend

-   Job submission and orchestration.
-   Queueing and resource scheduling.
-   Pipeline execution.
-   Logs, metrics, and failure handling.
-   Asset storage and lifecycle management.
-   Quality evaluation and review states.

### 15.3 Asset management

-   Stable asset identifiers.
-   Original capture references.
-   Versioned outputs.
-   Format and device variants.
-   Metadata and dimensions.
-   Provenance and processing history.
-   Access control and delivery links.

### 15.4 Marketplace integration

-   Link assets to product listings.
-   Deliver the correct 3D format to the viewer.
-   Provide fallback imagery.
-   Support asset updates and removal.
-   Track loading and viewing failures.
-   Keep the product catalogue and 3D asset records consistent.

### 15.5 Viewer and AR clients

-   Web 3D viewer.
-   Mobile-friendly experience.
-   Platform-appropriate AR handoff.
-   Device and format compatibility checks.
-   Performance fallbacks.

These capabilities can be developed progressively. They should not all
be required before the reconstruction pipeline can be validated.

## 16. Security, privacy, and responsible handling

Capture files may contain people, homes, business interiors, or other
sensitive information in the background. CyScan should: - Explain what
users are uploading and why. - Restrict access to captures and generated
assets. - Protect transfer and storage. - Avoid exposing private
captures through public asset URLs. - Define retention and deletion
policies. - Keep credentials and infrastructure secrets out of source
code. - Separate customer assets and processing jobs. - Record who can
approve and publish an asset.

If third-party processing infrastructure is used, its data handling and
retention implications must be understood and disclosed.

## 17. Development principles

The project should follow these engineering principles:

1.  **Build the full workflow in verifiable stages.** Each stage should
    have clear inputs, outputs, tests, and failure behavior.
2.  **Keep reconstruction methods modular.** Mesh and splat methods
    should coexist where they serve different purposes.
3.  **Measure before optimizing.** Profile real workloads before moving
    components to Rust, C++, or specialized hardware.
4.  **Preserve reproducibility.** Record configurations, tool versions,
    inputs, and output manifests.
5.  **Do not hide failures.** A failed stage should produce a useful
    reason and preserve diagnostic information.
6.  **Treat quality as a product feature.** A reconstruction should not
    be published merely because a process completed.
7.  **Optimize for the end device.** Desktop-quality outputs may need
    separate web and mobile variants.
8.  **Separate visual presentation from measurement claims.** Never
    label arbitrary units as verified real-world dimensions.
9.  **Use human review where automation is uncertain.** Especially for
    low-quality captures, scale, orientation, and final publication.
10. **Keep the first product focused.** Prove a useful
    object-digitization workflow before expanding to every object
    category.

## 18. Suggested development roadmap

The roadmap below is a structured proposal based on the project's
direction. It is not a claim that every phase has already been
completed.

### Phase 1 --- Establish the reconstruction foundation

-   Audit and stabilize the current CyScan v2 repository.
-   Define input and output contracts.
-   Make capture ingestion deterministic.
-   Validate photos and extracted video frames.
-   Establish reproducible sparse reconstruction.
-   Record stage logs, metrics, and manifests.
-   Build tests for normal, invalid, and weak inputs.

**Exit condition:** A repeatable capture-to-sparse-reconstruction
workflow with useful diagnostics.

### Phase 2 --- Reliable 3D asset generation

-   Validate dense reconstruction.
-   Produce mesh and/or splat outputs according to use case.
-   Improve mesh cleanup, texturing, and optimization.
-   Validate exports.
-   Record known limitations and quality metrics.

**Exit condition:** A small set of representative objects can be
reconstructed with documented quality and repeatable outputs.

### Phase 3 --- Scale, orientation, and quality control

-   Develop a documented scale-reference workflow.
-   Evaluate ArUco or other known-reference approaches.
-   Improve orientation estimation and correction.
-   Define quality gates and review states.
-   Test on difficult object categories.

**Exit condition:** The system distinguishes visual-only assets from
calibrated assets and can reject or flag weak results.

### Phase 4 --- Delivery and interactive viewer

-   Establish a versioned asset package.
-   Build or stabilize the web viewer.
-   Optimize GLB and splat delivery.
-   Add mobile performance checks.
-   Test USDZ/Apple and GLB/Android workflows on actual devices.

**Exit condition:** A user can inspect representative processed objects
in a reliable viewer, with AR demonstrated on supported devices.

### Phase 5 --- Seller workflow and marketplace integration

-   Add capture submission and job status.
-   Add product-to-asset association.
-   Add review and publication.
-   Add fallback imagery and failure handling.
-   Validate the workflow with real sellers and customers.

**Exit condition:** A seller can submit a product capture and publish an
approved interactive 3D listing.

### Phase 6 --- Productionization and expansion

-   Move GPU processing to a reliable execution environment.
-   Add job queueing, authentication, storage policies, monitoring, and
    cost controls.
-   Improve throughput and resource scheduling.
-   Add additional object categories only after category-specific
    evaluation.
-   Explore APIs and integrations for other platforms.

**Exit condition:** The system can operate reliably beyond a developer
demonstration and support real customer workflows.

## 19. Repository and implementation context

The previously recorded CyScan v2 working repository is:

``` text
~/Documents/Cyclone Studios/CyScan-v2.0.0.0
```

Recorded environment and package details: - Conda environment:
`cyscan`. - Python package version previously noted: `cyscan` 0.2.0. -
Python requirement: 3.11 or newer. - A development branch previously
noted: `phase-1-preprocess`.

These are historical context details and should be checked against the
current checkout before being treated as the live state.

An earlier Scan-to-3D implementation used a different package/CLI
identity (`scan3d`) and a repository layout organized around
`src/scan3d/`, `configs/`, `runs/`, `deliverables/`, `web/`, `scripts/`,
`docs/`, and `tests/`. That implementation history is useful, but it
should not be assumed to match the current CyScan v2 repository
structure exactly.

Before major development continues, the team should document: - Current
branch and commit. - Actual repository tree. - Which earlier pipeline
components remain present. - Which components have been replaced or
redesigned. - Which stages pass tests today. - Which outputs have been
validated on real devices.

## 20. Risks and open engineering questions

The following questions require evidence and implementation decisions:

### Capture and reconstruction

-   What capture instructions work best for each initial object
    category?
-   Should video be the default capture path, or should users also
    submit still photos?
-   How should the system identify insufficient viewpoint coverage?
-   Which reconstruction path gives the best trade-off for each
    category?
-   How should the pipeline handle reflective, transparent, thin, or
    deformable objects?

### Quality

-   What makes a reconstruction acceptable for a product listing?
-   Which quality checks can be automated reliably?
-   Which cases need human review?
-   How will scale and orientation confidence be represented?
-   What ground-truth examples will be used to validate geometric
    accuracy?

### Performance and infrastructure

-   What is the expected maximum capture size and processing time?
-   Which stages should run on CPU and which require GPU?
-   When does dedicated GPU infrastructure become more economical than
    remote experimentation services?
-   How should large intermediate files be retained or deleted?
-   How should interrupted jobs resume safely?

### Product and business

-   Which initial sellers and product categories provide the strongest
    validation opportunity?
-   What is the minimum acceptable seller workflow?
-   How will processing cost relate to the value of each digitized
    product?
-   Will CyScan initially be a marketplace feature, a standalone
    digitization service, or both?
-   What service levels and asset ownership terms will customers expect?

These should be answered through prototypes, measurement, and customer
feedback---not assumptions.

## 21. Definition of success

CyScan should be considered successful when it can reliably complete the
important user journey:

-   A real seller can capture a suitable object using accessible
    equipment.
-   The system can identify unusable or weak input before wasting
    substantial compute.
-   A successful capture can be reconstructed and optimized with
    traceable processing.
-   The output passes defined quality checks.
-   The asset loads on supported target devices.
-   A buyer can inspect the product in 3D.
-   AR works for the subset of assets and devices that meet its
    requirements.
-   The workflow is understandable to non-specialist users.
-   Processing cost, time, and failure rates are measurable and can be
    improved.

Success is not simply generating a 3D file. It is delivering a useful,
reliable, and accessible 3D product experience.

## 22. Project summary

CyScan v2 is intended to become a practical capture-to-3D and
spatial-commerce platform under Cyclone Studios. It starts with the
problem of making physical products easier to understand online,
especially in a marketplace context, and uses image-based
reconstruction, 3D processing, and interactive viewing to address that
problem.

Its technical foundation combines capture ingestion, image validation,
photogrammetry, dense reconstruction, mesh generation, Gaussian
Splatting where appropriate, optimization, export, quality evaluation,
and delivery. Its product layer connects those capabilities to sellers,
product listings, interactive viewers, and AR experiences.

The project's long-term value lies not in one reconstruction algorithm
but in the complete system: making capture accessible, processing
repeatable, outputs useful, quality transparent, and 3D experiences
available to ordinary users.

**The guiding product principle: CyScan should make turning a physical
object into a useful, interactive digital product as straightforward as
capturing it.**
