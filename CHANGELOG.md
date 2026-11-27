# Changelog

All notable changes to this project will be documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/).

## [0.21.1] - 2026-11-20

### Fixed
- Open arcs (calcium, lipid, macrophage, ...) are filled outwards from the catheter (image centre) on the frame, in the exported mask and when a mask is read back. Before, all but macrophage used the lumen centroid, and the mask and the import used it for macrophage too.

## [0.21.0] - 2026-11-17

### Added
- **Side branches drawn across the lumen**: a side branch contour that crosses the lumen is cut at the two crossings, and only the open arc outside the lumen is kept. Its region is that arc closed back along the lumen border, in the masks, the metrics and the exports.
- **Side branch diameter**: the widest chord across each side branch, at right angles to its axis, is drawn on the frame and shown as *Branch diameter* in the frame metrics. The report has a `<type>_diameter` column per side-branch type.
- **Automatic reference points from side branches**: a side branch that leaves the lumen (an open arc) and is at least `intravascular.branch_reference_min_diameter_mm` wide (new config key, default 1.0 mm) sets a reference point on the middle of its region. A branch seen on several frames in a row gets one reference, on the frame where it is widest. References placed by hand are never moved, and a run of frames that already has one gets none.
- **Structure CSVs for multimodars 0.13**: the report export writes every structure that is not a pipe (side branches, calcium, lipid, ...) as `<type>_<group>_contours.csv` with rows `frame, x, y, z, contour, closed`. In-wall structures are always written closed (an open arc is closed against its container, a ring round the lumen is split in two halves). `<group>_reference_points.csv` gains a fifth column: 1 for a reference set from a side branch, 0 for one placed by hand.
- **Fusion viewer shows the annotations**: after loading and aligning a pullback, its EEM, side branches, in-wall structures and reference points are shown where multimodars moved their frames, in their preset colour tinted by the phase. In-wall structures are drawn as closed meshes interpolated between frames. The aligned view starts with the meshes, the side branches and the master reference shown.
- **Choose the pullback references in Fusion**:
  - *Diastole anchor*, *Systole anchor* (IVUS) and *Anchor* (OCT) choose the reference each phase is loaded and paired around. The default is the most proximal one.
  - *Pullback reference* chooses which of the loaded pullback's references Align to Centerline places on the vessel tree reference.
- **Stitch cut slices**: after Remove Labeled Points, the *Intravascular Aligned* toolbar lists where the stitch cuts: the end rims of the opening and every side branch it reconnects. For each, pick a tree slice like an outlet (Pick Point, ◀ ▶, Default). A target whose default slice may be a problem is marked ⚠.
- *Rotation range (deg)* for loading a pullback (default 30°): how far the frames may rotate when aligned to each other. IVUS and OCT need different values. Before, multimodars' default of 90° was always used.
- The fusion state file also saves the removed regions, the Stitch settings, the chosen stitch cut slices and the Inlets & Outlets cuts. A restore fills them in to run again, it does not run them. The stitch cut slices come back for targets still on the same branch, the cuts for slices the current tree has.

### Changed
- **multimodars 0.13.3** (was 0.10.1). The stitch cuts the end rims and the reconnected side branches flat at tree slices. The OCT loader also reads the EEM and the structures.
- Sphere Smooth (CCTA Cut Geometry and Fusion CCTA Geometry toolbars) defaults to 100 iterations per click, up to 1000 (was 10, up to 100).
- Centerline Alignment shows the CCTA mesh by default.
- Contour files are written compactly, without indentation (about 5x faster to write).

### Fixed
- The whole window froze for a moment while dragging a contour knot: the contour file was saved in the middle of the drag, on the GUI thread. Saving now waits until the mouse is released.
- Dragging a knot after deleting a contour could crash (`AssertionError` in `mouseMoveEvent`): the deleted contour's index was kept.
- Dragging a side branch that crosses the lumen crashed (`IndexError` in `_trim_over_lumen`) and left stray knots, depending on how the branch was finished: one finished without clicking its first point or double-clicking had no open/closed flag. The flag is now always saved, and contours saved without it are handled.

## [0.20.1] - 2026-11-07

### Changed
- **multimodars 0.10.1** (was 0.9.1, brings trimesh 5.2):
  - The scaling values are radius changes (the diameter changes by twice the value), and the tooltips and docs now say so. The values and their effect are unchanged (multimodars renamed `diameter_adjustment_mm` to `radius_adjustment_mm`).
  - Stitch decides by itself whether the proximal ring is the ostium (`proximal_is_ostium=None`): only when a quarter of it runs over the aorta. Before, it was always treated as the ostium, which broke the proximal stitch when only the overlap was removed.
  - Reconnecting several side branches to the intravascular wall is more robust (multimodars fix).

### Fixed
- Apply Scaling ignored Lasso edits on the Branch Labels tab: every coronary vertex was morphed around the nearest point of any branch. Each vertex now follows the branch it is labelled with (multimodars `branch_points`).
- Apply Scaling now also moves the discretized vessel tree onto the scaled mesh. Before, the stitch reconnected side branches, and the inlet/outlet cuts sliced, at the unscaled size.
- Scrolling to a frame with a self-intersecting contour crashed the lumen metrics (`'MultiPolygon' object has no attribute 'exterior'`). The largest loop is now measured, also in the report metrics, which skipped such frames silently.

## [0.20.0] - 2026-11-07

### Changed
- **Automatic segmentation runs on ONNX Runtime** instead of PyTorch + nnU-Net/nnUZoo. The U2Net-P IVUS lumen model is bundled as a 5 MB `.onnx`, and nnU-Net's 2D inference is re-implemented in `segmentation/onnx_inference.py`. It matches `nnUNetPredictor` to 7 pixels in 24 test frames and runs ~4x faster than torch on the CPU (a few seconds per frame).
- **GPU segmentation, also in the Windows installer**, which no longer needs a source install for segmentation. On Windows the `segmentation` extra is `onnxruntime-directml` (+25 MB): any DirectX 12 GPU (NVIDIA, AMD, Intel) with the normal driver, ~0.13–0.25 s per frame on an RTX 3060 laptop GPU, masks identical to the CPU. The `segmentation-gpu` extra (`install.ps1 -Gpu`) brings CUDA instead (`onnxruntime-gpu`, CUDA 12 + cuDNN as pip wheels, NVIDIA driver ≥ 527.41), mainly for Linux. New `segmentation.device` (`auto`/`cuda`/`directml`/`cpu`): `auto` test-runs each GPU backend and otherwise falls back to the CPU, saying why.
- **float16 on GPUs**: a bundled `_fp16.onnx` copy of the model (written by `export_onnx.py` with every export) runs 1.3x (DirectML) to 1.5x (CUDA) faster on a Quadro RTX 4000 and moves 2–4 border pixels per frame. New `segmentation.precision` (`auto`/`fp16`/`fp32`): `auto` times both at model load and uses fp16 only when clearly faster (not on e.g. GTX 10xx). The CPU always runs fp32.
- Only the selected frame range is segmented; nnU-Net segmented the whole pullback every time.
- **Calculate Centerlines runs vmtk natively** from a pinned conda-forge environment managed by [pixi](https://pixi.sh), set up on first use (~1.5 GB, once) and re-synced when the pin changes. No WSL, self-built vmtk or `config.yaml` paths; works on Windows x64, Linux x64 and Intel macOS.
- `config.yaml`: `centerlines` (`env_dir`, `pixi_path`, both optional) replaces `vmtk`. `segmentation` has `model_file` (empty = bundled), `device`, `use_mirroring`, `tile_step_size`, `batch_size`, `num_threads`; `model_fold`, `normalize` and `conserve_memory` are gone. Old configs keep working: an nnU-Net folder or `.h5` in `model_file` falls back to the bundled model.
- **Build system**: torch, torchvision, tensorflow, nnUZoo, pylint and seaborn are no longer dependencies; `onnxruntime` is the optional `segmentation` extra. `install.ps1` / `install.sh` are a plain `uv sync --locked` (flags `-Dev`, `-Gpu`, `-NoSegmentation`, `-Centerlines`). `build_nuitka.ps1` builds from its own `build\venv` (Python 3.11) with Nuitka's MinGW gcc for x86-64-v2. The numpy 1.26 re-pin, optree pin, libomp download and nnUZoo patching are gone.
- Python 3.11 – 3.13 supported (was 3.11 only); CI tests 3.11 and 3.13 on Linux and Windows.
- multimodars stays at `>=0.9.1,<0.10`; 0.10 breaks the fusion pipeline and gets its own update.

### Removed
- TensorFlow/Keras (`.h5`) segmentation models.
- The batch script `segmentation/segment_files.py` (hard-wired to the NARCO folder layout) and its `config.yaml` key `segmentation.input_dir`.
- `config.yaml` keys `save.nifti_dir` and `save.save_niftis`, unused since the NIfTI export moved to **File → Save NIfTis** (frame selection per menu entry, output next to the opened file).

### Fixed
- The Windows exe could crash on start (0xc000001d, illegal instruction) on CPUs without the build machine's features (e.g. AVX-512); builds now target a fixed x86-64 baseline.
- Automatic segmentation reported success after being cancelled.
- `run.bat` was a PowerShell snippet and did not run.
- `PyYAML` was used but not declared as a dependency.
- Fusion's Fix & Remesh and Export Cut Geometry failed in the Windows exe (`MeshSet` had no `meshing_repair_non_manifold_edges`): Nuitka missed pymeshlab's filter plugins; `build_nuitka.ps1` now copies them into the dist.
- Installing over an older version kept its files, and a leftover `pytz\` folder from 0.17.0 crashed the exe on start (pandas: `Can't determine version for pytz`). The installer now clears an existing HolOrama install folder first.

## [0.19.0] - 2026-11-05

### Added
- **Fusion state file** `<mesh>_fusion_<version>.json`, next to the CCTA mesh, rewritten on every label change: the labels of Label Geometry, Label Branches and Label Overlap Region (lasso edits included), branch names, centerline splits and merges, deleted branches, the pullback loader settings, the alignment (vessel, branch, reference, mode, rotation, ref. point offset) and the computed and applied scaling factors. Labels are stored as vertex indices of the labelled mesh, so a save takes a fraction of a second and the file stays a few MB. Nothing about the scaled mesh, removed points or stitching is stored.
- Picking a CCTA mesh that has a state file asks to **restore** it: the pipeline reruns up to the alignment and overlap labels with the saved labels and choices, using the current parameter settings, and the deleted branches are deleted again if ticked. The centerline and pullback paths are filled in from the file.
- **Undo Delete** on the *Branch Labels* tab (also `Ctrl+Z` there): brings back a deleted branch with its mesh, centerline, vessel tree branches, cuts and stitched/final meshes, up to five deletions back. Undo is no longer offered once the mesh, labels, centerlines or tree changed otherwise.

### Changed
- CI tests on Python 3.11 only, matching `requires-python`.

## [0.18.0] - 2026-10-29

### Changed
- **Breathing** peaks and valleys are found like the gating diastoles: the valleys are chosen as one chain about one breath apart, with a peak between each pair. Shallow breaths are no longer skipped, so the breathing phase has far fewer holes.
- **Breathing sort** (Filtered viewer) rewritten:
  - Each breath gets one displacement, 0 at the valley and largest at the peak, along the breathing curve.
  - The displacements are chosen so lumen area and elliptic ratio oscillate least along the diastolic and systolic stacks.
  - A second pass moves single frames up to half a breath to remove leftover islands.
  - A clean-up then moves the few frames that still stand out from both neighbours (more than 5 median steps in area and elliptic ratio) to wherever in the stack they fit best.
  - Diastole and systole share the displacements.
  - Sorts stored by the old bin registration are recomputed once. The `breathing_bins` setting is gone.
- Contour CSVs and `combined_sorted_manual.csv` follow the stored breathing sort, so the 3D reconstruction uses it. Before, writing a report reset `combined_sorted_manual.csv` to acquisition order, and multimodars up to 0.9.0 kept each frame at its acquisition z anyway.

## [0.17.0] - 2026-10-28

### Changed
- **Automatic gating** rewritten, image signal only:
  - Heart rate from the summed harmonics, so resting scans no longer lock onto 2–3× the true rate.
  - Diastole is the deeper valley, chosen as one chain with a steady beat, so no phase slips and no diastoles a systole apart.
  - Systole is one valley per beat between two diastoles, so D and S always alternate.
- Picking a cutoff in **Freq. sweep** reruns the automatic gating. A manually edited gating is only replaced after confirmation.
- The gating plot no longer shows the unfiltered contour curve.

### Added
- Beats the automatic gating skips (extrasystole or unclear signal) are shaded orange in the gating plot for review.

### Fixed
- Automatic gating of a whole pullback no longer stops after a stretch without motion.
- **Breathing correction**: a small, flattened lumen is no longer mistaken for a large, round one, and gated frames anchor the taper fit with the intended weight (10×, was 100×).

## [0.16.2] - 2026-10-20

### Changed
- CCTA mask panel: **Switch default** is replaced by a preset list that offers every label preset, including your own.
- CCTA label list and brush offer every label of the active preset, also those the mask does not hold yet, so they can be painted.

## [0.16.1] - 2026-10-19

### Changed
- Fusion reference points are labelled **Main / Rotation 1 / Rotation 2** (was Aortic / Superior / Inferior, which only fits an anomalous ostium).
- Internal: the fusion page is split into Qt-free logic (`src/fusion_pipeline/`, now unit-tested) and one controller per pipeline stage (`pages/fusion/controllers/`). Display constants moved to `domain/fusion/display_types.py`, `knot_resampling` to `tools/`.

### Fixed
- **Remaining vessels (mm)** scaling reads each region after the previous morph, like the other scaling steps.
- Lassoing points between regions in CCTA Geometry always refreshes the Branch Labels scene.

## [0.16.0] - 2026-10-08

### Added
- **Inlets & Outlets** tab (Fusion): cut the final, stitched or CCTA mesh flat at any vessel tree slice and cap it (keep the larger, proximal or distal side). Cuts can be renamed or removed and are replayed when the mesh changes, so no relabelling after remeshing.
- **Export Cut Geometry (STL + caps + VTP)…**: the watertight cut mesh, one STL per cap and the cut centerlines.
- **Branch Labels** tab (Fusion): vertices coloured per branch, with **Lasso** to move them between branches, **Rename…** and **Delete** (closes the ostium with a patch on the parent wall).
- **Label Branches**, run automatically after Label Geometry and every split or merge.
- **Include parent vessel**: align a side branch on the path through its parents.
- **Remaining vessels (mm)** scaling for every vessel the pullback does not cover; replaces *Opposite vessel*.

### Changed
- Fusion needs **multimodars 0.9.0**; branches are chosen by name and id throughout alignment.
- **Label Overlap Region** splits the whole aligned vessel; vertices off the pullback path become `off_path_points`. The vessel's own layer is hidden afterwards.
- **Stitch** reconnects side branches leaving the overlap segment.
- **Deleting a branch** keeps the vessel tree and also removes the branch from the stitched and final meshes.
- **Export Final Mesh…** is now **Export Final Mesh (STL)…**.
- Fusion page and scene toolbars split 50/50.

### Fixed
- *Branch Labels* scene not updating after **Apply Scaling** and **Remove Labeled Points**.

## [0.15.0] - 2026-10-08

### Added
- **🗑️ Delete Current Contour On All**: deletes the contour type selected in the dropdown on every frame of the pullback, after a confirmation. One Ctrl+Z restores all of them.
- **Points** box next to the delete buttons, and **Shift + mouse wheel** on the image: sets the number of knot points of the selected contour (3–40), only that one even when a frame carries several of its type. Removing a point drops the one the shape needs least, and an added one goes where the contour strays furthest from its original shape. Every count passed is remembered, so going down and back up gives the original points back. An open contour's ends and labelled start/end points stay. A whole run of changes on one contour is one Ctrl+Z entry.

### Changed
- **Open Intravascular Mask** gives every contour `n_interactive_points` knot points (20 by default), plaques included, instead of up to twice that for the lumen and EEM and half of it for the rest. The points are placed to follow the mask outline as closely as that count allows, so large calcium plaques keep their shape.
- New `config.yaml` settings for values that were fixed in the code: `n_interactive_points_range` (the Points range, default 3–40), `insert_point_radius_px` (how close a click must be to a contour line to insert a point, default 20), `initial_window_level` / `initial_window_width` (default 128 / 256) and `color_reference` (default yellow). Existing user configs get them added on the next start.

### Fixed
- The yellow start and red end point of an **open spline** stay on its first and last knot point. A knot point added next to an end no longer takes over the end when dragged. Deleting a knot point next to an end no longer drops that end's point and edge line. Ctrl + mouse wheel scaling no longer leaves the ends behind. A click on the very start or end of the line adds a point just inside the contour, not a new end beyond it.
- A lumen or EEM drawn with a spline gets `n_interactive_points` knot points again. It got half of them, like a plaque.

## [0.14.0] - 2026-10-02

### Added
- **Settings → Intravascular Contour Settings**: a table of the contour types (mask label, colour, name, tools, the type each lies inside, layer), with **+ Add contour type** and per-row move/remove. Lumen and EEM stay the first two rows.
- **Settings → CCTA Contour Settings**: CCTA label presets naming and colouring each mask value, with the same preset bar. Built in: **Default 1 - Colorful** and **Default 2 - Publication**, both with the anatomic names.
- Opening a CCTA mask with labels the active preset does not name offers a **new preset for the mask**: CCTA Contour Settings opens on an unsaved preset with a row per mask value, each in a colour of its own, ready to be named.
- **Open Intravascular Mask** reads every label of the mask into contours after the active preset, not only the lumen: the EEM bridged where the wire shadow or a side branch hides it, angular sectors as sectors, plaques as open arcs, rings or closed contours as drawn. It replaces the contours of every frame (one Ctrl+Z undoes it) and needs one mask slice per frame. Labels the preset lacks offer a new preset for them. Label 6, the fibrous cap of OCT segmentations, is read as vessel wall (unless the preset gives it a type of its own), so a lipid arc runs along the cap's far side, where the pool begins.
- **Contour presets**: named sets of contour types (e.g. "IVUS CAD", "OCT CAD") with New, Duplicate, Rename, Delete, Import and Export. The built-in **Default** is read-only. The chosen preset is remembered in `config.yaml` (`contour_preset`).

### Changed
- **Intravascular contour types are defined by a contour preset** (`src/presets/intravascular/default.json`) instead of being hardcoded: each type's name, colour, mask label, tools, layer and the type it lies inside. The default preset reproduces the previous types, mask labels and keyboard shortcuts.
- **Mask layering** follows each type's layer instead of the distance from the lumen centroid. Where two plaque types overlap, the higher layer now wins. The wire shadow is now painted over everything except the lumen (it used to sit under the EEM and plaques); blood stays the bottom layer.
- Types can be layered above the lumen (e.g. a thrombus lying inside it); anything that lies inside another type must be layered above it.
- **Reports** have an area and angle column for every contour type besides lumen and EEM (now including `branch_area`/`branch_angle`), an angle column for every angle type (now including `wire_angle`), and a contour CSV per type (now including lipid and macrophage).
- **Contour files** save the contour types they were drawn with, and keep contours of types the active preset lacks.
- Contour colours moved from `config.yaml` and **Display Settings** into the preset.
- **CCTA labels** are named and coloured by their mask value after the active label preset, instead of by their position in the mask: label 7 is the Aorta whichever other labels the mask holds. The **Names** / **Colors** buttons are replaced by **Switch default** (Colorful ↔ Publication); names are no longer edited in the label list, and the names saved with a cut state are no longer restored. The label colours left **CCTA Settings** and `config.yaml`.
- `src/domain/` is split by module into `intravascular/`, `ccta/` and `fusion/`; only what they share (`colors`, `UndoStack`, `PresetError`) stays at its root.

### Fixed
- Angular sector handles no longer collapse onto the image centre when a pullback's resolution puts the 5 mm handle circle inside the catheter (e.g. a NIfTI header saying 1 mm per pixel): the circle stays at least 30% of the way out.
- An intravascular NIfTI stored as a 3-D volume with a trailing axis of length 1 (x, y, z, 1) crashed on opening (`too many values to unpack`); the extra axis is now dropped, for images and masks.
- An EEM read back from a mask (NIfTI import, brush) now includes the plaques painted over it.

## [0.13.0] - 2026-09-30

### Added
- **Remesh** on the CCTA cut geometry, same as Fusion's **Fix and Remesh**.
- **Sphere Smooth** on the CCTA cut geometry, same as Fusion's.
- **Sphere Remesh** on the CCTA cut geometry: evenly redistributes the points inside the brush at the Remesh edge length, thinning out dense clusters behind spikes and holes. Not undoable.
- **Undo** (`Ctrl+Z`) for cut-geometry smoothing, up to 20 steps. **Reduce Mesh** and **Remesh** can't be undone.

### Changed
- **Metadata** windows open at full screen height, are resizable and scroll.

### Fixed
- A failed cut-geometry **Smooth** no longer leaves the mesh half-modified.

## [0.12.0] - 2026-09-28

### Added
- **Sphere Smooth** (CCTA Geometry toolbar): a brush that locally smooths the final fusion mesh. Hover to preview the affected patch, click to smooth it, `Ctrl+wheel` to resize. The radius is measured along the surface, so the opposite vessel wall is never caught. Lives in `tools/sphere_smooth.py` for reuse.
- **Undo** (`Ctrl+Z`) for local and whole-mesh smoothing, up to 20 steps.
- Stitch parameters **Fillet bulge strength**, **Fillet layers**, **Seam A/B n points**, shown only with **Proximal start mode** `highest_z`. Seam counts are capped to the boundary ring size.
- Boundary rings left by **Remove** are shown in the **Intravascular Aligned** view.

### Changed
- **Stitch can be re-run**: each run starts again from the geometry saved after **Remove**, replacing the previous result.
- **Clamp overshoot** defaults to 0.0 mm.
- Requires multimodars ≥ 0.7.3.

### Fixed
- A second **Stitch** stitched onto the already-stitched mesh.

## [0.11.0] - 2026-09-02

### Added
- 📐 **Angle Blood** (`B` / `Ctrl+B`), a second angular sector beside the wire shadow, for where blood obscures the image. The 📐 button is now a dropdown (**Angle Wire** / **Angle Blood**) that recolours itself dark red (`intravascular.color_blood`) and points ➕📐 **Add** at the same type. A contour type like any other: several per frame, mask label 10 (the bottom-most layer), cleared by **Delete All On Frame**, undone with `Ctrl+Z`.
- 🗑️ **Delete All On Frame**, next to the contour-type controls: clears every contour, both measurements, the reference point and the angular sectors on the frame on screen as a single undo entry. The frame's phase and OCT label describe the frame rather than the drawing and are kept.

### Changed
- **Angular sectors are placed by opening them, and stay editable.** The first click sets the boundary the sector opens from; it then follows the pointer, its moving boundary dotted and its opening written in degrees, until a second click fixes it. Openings **past 180°** are possible — the turn is tracked rather than derived from the two clicks — and either boundary can be dragged afterwards. Handles sit 5 mm out from the image centre (`intravascular.angle_handle_radius_mm`, **Angle Handle Radius** in Display Settings). A sector stores a third point marking its interior, which is what records an opening wider than 180°; older files keep their meaning (the smaller of the two arcs), so nothing needs migrating.
- **The per-frame report is `<case>_report.csv`** (was the tab-separated `_report.txt`) and covers everything drawn on a frame: each plaque as an area **and** an angle, `blood_angle` (every blood sector combined, overlap counted once), both hand measurements, then the pullback's own parameters as the last columns, repeated on every row. Plaque numbers are read off the rasterized mask, so the report says what the exported mask holds. The guide-wire shadow is left out: it marks where the image cannot be read, not what is in the vessel.
- The OCT right half is split into two rows: **Tagged Frame** / **Tagged Frames** beside three new per-frame labels — **Guiding Catheter**, **Unanalyzable**, **Unlabeled** — with the quality rating on its own **Frame Quality** row below. All eight are one exclusive choice, and a frame now starts **Unlabeled** instead of rated *Very Good*.
- **Catheter Range**, past a divider at the end of the OCT frame labels, labels the current frame and every frame after it as **Guiding Catheter**, for the tail of a pullback where the catheter fills the image; the vessel schematic veils that stretch in grey. **Clear Catheter Range** below it puts every frame carrying the label back to **Unlabeled**.
- `FrameData` gains `guiding_catheter`, `unanalyzable` and `unlabeled`, and its `quality` defaults to `''` (unrated). Exactly one of the four is ever set; any other combination is normalised on load. Files from before 0.11.0 carried the *Very Good* default on every frame, reviewed or not, so the EEM stands in for "was analyzed": a frame with one keeps the label the file gave it, a frame without one comes back **Unlabeled**.

### Fixed
- **Saving a report crashed for every case**: `compute_all` called `_full_list` with two of its three arguments, taking `Ctrl+R`, the results plot, the gating run and the breathing-sort viewer down with it.
- **A report no longer looks finished while it still has minutes to run.** The progress bar covered its quick first pass only, so it filled up — and, being a `QProgressDialog` at its maximum, vanished — while the slow work and the file writing were still to come. One dialog now spans every phase, names the one it is in, and cancels out of any of them. That phase is also **~4x faster**: a scanline fill replaces `skimage.draw.polygon2mask`, which tests every pixel of a contour's bounding box against all ~500 of its smoothed vertices, and the per-pixel angle grid is built once per frame instead of once per contour. 300 frames with plaques: 76 s → 19 s.
- A plaque drawn as a closed ring around the whole lumen — a circumferential calcification — was rasterized inside out, filled inwards to the lumen instead of outwards to the EEM. A contour that swallows the lumen is now read as the plaque's luminal boundary, which is what an open arc has always meant; closed contours drawn in the wall are unchanged. `contours_to_mask` and the report/schematic areas share one reading of a plaque contour.
- A frame labelled **Guiding Catheter** can no longer also be tagged: labelling one, or a whole **Catheter Range**, drops its tag, and both *Tagged Frame* (the checkbox greys out) and **Tag Frames by Distance** skip it. Files holding both are normalised on load. Clearing the range makes the frames taggable again without restoring the dropped tags.
- **Tag Frames by Distance** counts the spacing out from the frame on screen rather than the first frame of the range, in both directions: on frame 375 of 380 with a step of 4 it tags 375, 379 and 371, 367, … back down.

## [0.10.0] - 2026-08-17

### Added
- **Settings → CCTA Settings...** for the CCTA label palette, mask opacity and windowing/zoom sensitivity, alongside the existing **Display Settings...**. Both write back to `config.yaml`.
- Contour snap radius is configurable (`intravascular.snap_radius_px`, default 10 px) and exposed as **Snap Radius** in Display Settings — how close a click must land to grab a point or close a contour.
- OCT pullbacks show a vessel schematic where IVUS shows the interactive gating plot: an idealized longitudinal view of the whole pullback with the imaging catheter (`display.catheter_diameter`, default 0.9 mm), the lumen, the EEM, plaque filled in between, and a calcium / lipid strip coloured by mask area. Uncontoured stretches are interpolated and drawn dotted; clicking jumps to a frame.

### Fixed
- Contours were saved to a file the loader never reads back whenever the image file name contained a dot beyond its extension — the norm for OCT exports named after a DICOM UID. The work looked saved and came back empty. Report, gated-image and video exports shared the flaw and could collide between two pullbacks whose names differed only after the first dot.
- Every contour-changing edit now flags itself for saving, not just knot drags, with the write following ~1.5 s after the edits stop. Pending changes are also written before a newly opened file replaces the page and before the app closes — both previously discarded anything newer than the last interval auto-save.
- Lumen measurements (and with them the longitudinal view's area dots and the OCT schematic) did not follow every contour change: a frame was measured from the contour already on screen rather than the one just stored, so replacing a contour wholesale (copy from a neighbour, brush commit, undo, `Ctrl+wheel` scaling) kept the previous numbers, and batch changes produced none until each frame was visited.

### Changed
- `config.yaml` is grouped by module (`common`, `intravascular`, `ccta`, `fusion`, `gating`, `report`, `save`, `vmtk`, `segmentation`) instead of one flat list; settings shared across pages live under `common`.
- The categorical colour palette moved to `domain/colors.py`, so CCTA, Fusion and the intravascular plots draw from one definition.
- Wire shadows became a multi-instance contour type like calcium or lipid: ➕📐 **Add Wire** (`Ctrl+3`) adds another, 📐 **Angle Wire** (`3`) replaces all of them. `FrameData.wire` changed from a single point tuple to a `Contour` holding one entry per wire; older files are migrated on load.

## [0.9.0] - 2026-08-14 Release Initial Compiled Binary

### Added
- Fusion Intravascular Alignment: IVUS/OCT selector when loading a pullback. IVUS shows Diastole/Systole checkboxes, each with its own label field (both → dia/sys pair via `from_file_singlepair`, one → single phase via `from_file_single`); OCT shows a single label field and loads the exported tagged-frame arrays via `from_array`. Alignment/overlap/stitch now handle a single `PyGeometry`, not just a dia/sys `PyGeometryPair`.
- Report export now covers OCT tagged frames: per-contour CSVs (lumen/eem/calcium/branch) and gated-image `.npy` files are written for tagged frames, not only diastole/systole.
- Reporting always writes `combined_sorted_manual.csv` (previously only produced on breathing-sort viewer close): IVUS gated diastole-then-systole in acquisition order, OCT the tagged frames.
- Standalone Windows distribution: a Nuitka-compiled, inference-free build (excludes torch/torchvision/tensorflow/nnUNetv2 and the dev toolchain — so automatic segmentation is unavailable in the packaged app) wrapped by Inno Setup into a single `HolOrama-Setup-<version>.exe`. Installs per-user with no admin/UAC prompt, creates Start-Menu and Desktop shortcuts, embeds `desktop_img.ico`, and bundles `config.yaml` and `media/`. New build scripts: `build_nuitka.ps1`, `build_installer.ps1`, and `installer/HolOrama.iss`.

### Changed
- The frozen app keeps its own writes — logs and `config.yaml` — under `%LOCALAPPDATA%\HolOrama\` so it runs correctly from read-only install locations such as `C:\Program Files`. User data (contours, reports, NIfTi/STL exports) is unaffected and still writes next to the opened data file. Uncompiled dev runs are unchanged (`./logs`, in-repo config).

### Removed
- About video (Help → About) and its `VideoPlayer`/`about.mp4` wiring.

### Fixed
- Fusion 3D viewer no longer resets every layer's checkbox/opacity when a pipeline step re-renders a scene; visibility and opacity are preserved across re-adds (branch scene snapshots and restores around its full rebuild).
- Saving a report for OCT crashed (`pullback_length` is a scalar total length for OCT but a per-frame array for IVUS/NIfTI); per-frame positions are now derived consistently.
- EEM/calcium/sidebranch contours were never written to CSV for any modality (they read a non-existent `display.full_contours`); they now come from the per-frame contour data like lumen.

## [0.8.1] - 2026-08-12

### Added
- The config is now displayed in it's own tab, where ever value can be changed manually (including colors)

## [0.8.0] - 2026-08-11

### Added
- lasso tool on Fusion's CCTA Geometry tab to reclassify labeled points between regions (e.g. rca_points → aorta_points) by drawing a closed lasso around them in the 3D view
- extracted the lasso polygon/projection mechanics shared by this and CCTA's existing mask-erase lasso into tools/lasso.py

## [0.7.1] - 2026-08-11

### Fix
- Passed the wrong centerline to the anomalous region labeling, resulting in index mismatching.

## [0.7.0] - 2026-08-08

Fusion page adjusted for multimodars 0.6.0's new alignment API; Centerline Branches UI overhaul; RCA/LCA now selectable throughout alignment, overlap labeling, and scaling.

### Added
- manual alignment's ref. point offset now steps along the actual centerline (point index 0 = ostium) instead of the coarser discretized vessel-tree contours, so negative offsets work
- exposed angle_step_deg and index_range for the automatic Align to Centerline step
- Centerline Branches: pick any point along a branch to split at, not just a numbered sharp-angle marker; layer list shows each branch's colour swatch instead of an opacity slider
- Intravascular Alignment: Centerline (RCA/LCA) + Reference selector, coupled with the Vessel Tree tab's own dropdowns — alignment, Label Overlap Region, and scaling all follow whichever vessel is picked
- manual "opposite vessel" scaling field for the coronary with no pullback data of its own

### Changed
- Centerline Branches: Split/Merge regrouped into their own boxes, split on top merge below; fusion toolbar strip is now a resizable splitter like the three columns
- Label Anomalous Region renamed to Label Overlap Region and moved to the bottom of the Intravascular Alignment column
- dropped aortic wall scaling for now — it was computed and displayed but never applied to the mesh

### Fixed
- align_combined/align_manual return (geometry, spacing_mm, total_rotation_deg) as of multimodars 0.6.0, not a resampled centerline; the mismatch crashed before the aligned mesh could be added to the viewer
- scaling factors and Label Overlap Region were hardcoded to the RCA regardless of which vessel was actually aligned

## [0.6.0] - 2026-08-05

### Added
- add a viewer for loaded mesh and centerline data, also add steps to smooth with load in.
- vmtk runner now takes input parameters and prompts the user with pop up window
- added rm start points and smoothing to the loading of centerlines.
- added option for manual alignment which takes the output of hausdorff alignment as initial input.

### Changed
- no rm_start_mm for aorta which results in better discretized vessel trees
- updated multimodars to v0.5.7 and adjusted holOrama to work with it
- different radii for rca and lca labeling
- allowing to clear all data in fusion
- flipped order for aorta centerline -> fixed alignment issues, by having highest z-coordinate on top
- work around for broken nnuzoo in install.ps1

## [0.5.0] - 2026-07-30

Breathing-sort ostium/distance rework, mask-overlay onion layering, and a batch of smaller fixes.

### Added
- Longitudinal view: checkboxes to independently hide the diastole/systole marker lines, the breathing curve, or the lumen-area dots
- Reading a NIfTI mask now autosaves its contours immediately instead of waiting for the next save

### Fixed
- Console logging was dropping INFO-level messages while the log file kept only ERRORs; console now shows INFO+ and the file keeps WARNING+
- Automatic segmentation no longer requires a manual trigger to refresh the longitudinal area plot
- Manually edited calcium/lipid/macrophage/branch contours were saved at half the point density of lumen/EEM contours; every contour type now interpolates to the same configured point count
- Longitudinal view no longer shows the breathing curve for OCT pullbacks, which have no cardiac/breathing gating
- Gating plot's click-to-select tolerance scaled with pullback length instead of a fixed number of frames, making it too tight or too loose depending on the case
- Mask overlay: overlapping structures (calcium/lipid/macrophage/branch/EEM) are now layered by distance from the lumen centroid, so the farther one always displays on top; EEM stays a fixed backdrop and lumen always displaces an overlapping branch
- Breathing-sort viewer: distance-from-ostium could read negative for frames that are actually distal to the ostium, and the diastole/systole panels could never simultaneously reach their own 0 mm slot; both are now pinned/paired off each phase's own sorted-list extreme instead of the raw marked frame

## [0.4.0] - 2026-07-11

New Fusion page: aligns an intravascular pullback onto a labelled CCTA vessel tree and stitches them into one combined mesh. CCTA gained the post-cut geometry and centerline tools needed to prepare that vessel-tree data for Fusion.

### Added
- Fusion page with its own 3D viewer, tabbed by scene (CCTA Geometry, Vessel Tree, Intravascular Loaded, Intravascular Aligned), each with per-layer visibility/opacity controls
- Pipeline runs through label_geometry, vessel tree discretization, intravascular alignment, scaling, stitching, and remeshing, using the `multimodars` package
- Alignment reference point can be picked either from a dropdown or by clicking it directly in the 3D scene
- Scaling factors are computed automatically but stay editable before applying
- Live progress dialog for the remesh step (the one part of the pipeline slow enough to need one)
- CCTA: "Build Cut Geometry" turns the LVOT + aorta-top cut into an inspectable mesh in its own 3D tab, with Taubin smoothing, mesh reduction, and inlet/outlet/RCA/LCA point picking
- CCTA: "Calculate Centerlines" computes aortic-root/RCA/LCA centerlines via vmtk (over WSL) and displays them once done; cut lines, labels, and outlet points are saved per case and restored automatically

### Fixed
- Ctrl+Z on a CCTA mask edit was resetting per-label visibility/colors/3D mesh instead of only undoing the voxel change
- Fusion: removed the dead "Pick Point" button from toolbars where it was never wired to anything
- Logging no longer duplicates through two competing handlers, leaks third-party DEBUG noise, or fails to clean up its own empty log file on exit

## [0.3.0] - 2026-07-07

Undo support for contour and mask edits, plus breathing-sort fixes.

### Added
- Ctrl+Z undo (last 5 edits) for intravascular contour edits - draw, delete, drag, brush, scale, and copy-from-frame - and for CCTA mask edits - brush strokes and 3D lasso erase

### Fixed
- Scrolling the mouse wheel directly over the frame slider stepped by more than one frame and skipped the per-frame cleanup that scrolling over the image performs; now routes through the same single-step logic
- Breathing-sort viewer: manually moving a frame to a new slot ("Apply move") didn't update its stored breathing-corrected position, so the diastole-driven systole pairing kept re-selecting the frame at its old slot instead of the new one
- Breathing-sort viewer: the combined sorted-order report was saved next to the contours JSON instead of in the `_csv_files` folder alongside the other exported CSVs

## [0.2.0] - 2026-07-06

Automatic breathing-motion correction for the longitudinal view.

### Added
- The app now detects breathing motion from the lumen area signal, with peaks/valleys you can review and correct by hand
- "Breathing artefact" checkbox to tell the app there's nothing to correct for when a pullback has no visible breathing motion
- New "Filtered" view next to "Raw": shows the gated diastole and systole frames reordered to correct for breathing, side by side with thumbnails, and lets you manually fix individual frames that ended up in the wrong spot
- Closing the Filtered view now also saves a second report with just the gated frames (diastole then systole) in the corrected order
- Added tests for the new breathing sort

### Changed
- Split the breathing code out of the gating code into its own module, for clarity
- Opening the gating window or plotting results no longer writes report files to disk every time - only when a report is actually needed
- Removed a leftover screen redraw that had no effect

## [0.1.0] - 2026-07-02

Project renamed from AIVUS-CAA to HolOrama; version numbering restarted.

### Changed
- Project renamed from AIVUS-CAA to HolOrama; `__version__` reset to 0.1.0. Entries below this point are pre-rename history under the AIVUS-CAA name
- Contour JSON files now tagged with an `ho_` marker (e.g. `_contours_ho_0_1_0.json`) so a freshly-saved HolOrama file is always loaded in preference to a pre-rename AIVUS-CAA file, regardless of the (now lower) numeric version
- Removed legacy flat tuple-of-lists contour JSON format support (`_is_legacy`, `_build_contour_legacy`, `_build_frame_data_legacy`); only the current nested-dict format (produced by `asdict`) is read

### Fixed
- Clicking the intravascular display canvas before an image was loaded raised `AttributeError` on `frame_data_dct.get(...)`; `mousePressEvent` now guards on `main_window.image_displayed` like every other interaction handler

---
*Versions below are pre-rename history under the AIVUS-CAA name.*

## [1.8.0] - 2026-06-26

Gating module rewrite, 3D crosshair and lasso erase for the CCTA viewer, and longitudinal view phase markers.

### Added
- Automatic heart-rate detection via FFT peak of the image signal; bandpass filter centered on detected `f_heart`
- Frequency sweep window: heatmap of the image signal at sweeping BPM cutoffs; click a row to apply that cutoff interactively
- Lumen area incorporated as a second gating signal when contours are available
- CCTA 3D crosshair: clicking in the 3D render propagates the voxel position to the 2D views and vice versa
- CCTA lasso erase tool: draw a screen-space polygon to zero mask voxels inside it for the selected label
- Longitudinal view phase markers: dotted cosmetic-pen lines at diastolic and systolic frame positions in their respective phase colors

### Changed
- Peak detection replaced: `scipy.find_peaks` replaced by `walk_extrema` (hysteresis direction-change walker) and `filter_by_period` (drops peaks outside the expected cardiac period by more than 40%)
- Gating frames now selected at image-signal valleys (minimum NCC = stable end-phases) instead of peaks
- Area-signal classification corrected for aortic IVUS: area maximum = systole, area minimum = diastole
- Module renamed from `signal_processing` to `gating_pipeline` and from `contour_based_gating` to `gating_plot`; classes and attributes updated accordingly
- STL export defaults to ASCII format
- 3D viewer click handling moved from VTK observer to Qt eventFilter

### Fixed
- Gating plot freeze on re-run when line artists from a cleared figure could not be removed
- Frequency sweep opened a non-interactive Agg figure; now wrapped in FigureCanvasQTAgg and QMainWindow
- DICOM modality aliases US and OPT added so standard IVUS and OCT files are no longer rejected at load
- DICOM private tag values in the metadata inspector truncated to prevent overflow
- Camera position no longer shifts after lasso erase in the CCTA 3D viewer
- Hidden labels preserved in _actors after lasso erase so they can be re-shown without a full re-render
- Lasso execute is a no-op when no mask is loaded
- RuntimeError from a Qt-deleted Marker object handled when removing the longitudinal view frame marker

## [1.7.0] - 2026-06-09

Aortic root STL extraction with cut-plane workflow and QoL improvements for the CCTA module.

### Added
- Cut-line overlays rendered as dashed grey lines on the 2D CCTA views after a cut plane is drawn
- Progress bars for NIfTI and STL export; file dialog now opens before computation starts so the UI is responsive
- Escape key on CCTA page returns to neutral state: deactivates brush and cancels any active line draw
- Versioned mask auto-loaded on volume open if a matching `_ccta_seg_*.nii.gz` file exists next to the source; falls back to the manual load dialog if none is found

### Changed
- Binary STL write vectorised using a numpy structured dtype (50 bytes per triangle in one `tobytes()` call)

### Fixed
- STL export vertex coordinates now replicate the VTK display coordinate system (Y-flip only), correcting coronary LR orientation and aortic root upright alignment
- STL face winding flipped to produce outward-facing normals (skimage marching cubes emits inward normals by default)

## [1.6.3] - 2026-06-09

### Added
- Autosave functionality for CCTA images (same naming convention as for JSON but as nifti mask)
- Both intravascular and CCTA do saving on thread that copied data, ensuring no interruption of main thread

## [1.6.2] - 2026-06-08

### Added
- Second toolbar row on the intravascular page: contour-type dropdown (Lumen / EEM / Calcium / Branch / Lipid / Macrophage), **New Contour** button, and **+ Add Contour** button
- Drawing-tool buttons (Closed Spline, Open Spline, Brush) are automatically greyed out for tools not permitted by the selected contour type (`ALLOWED_TOOLS`)
- Keyboard shortcuts (E, Q, 7-0, Ctrl+7-0) now also sync the contour-type dropdown
- NIfTI files are now saved next to the opened input file (in a `contoured_frames/`, `gated_frames/`, or `all_frames/` subdirectory) instead of the `nifti_dir` path from `config.yaml`
- `QWidgetWindow must be a top level window` Qt warning on page reload suppressed by calling `hide()` before `removeWidget`
- `RuntimeError: wrapped C/C++ object of type QCheckBox has been deleted` on page reload suppressed with `sip.isdeleted()` guard in `change_value`

## [1.6.1] - 2026-06-08

### Changed
- Remove hydra dependency, because overkill

## [1.6.0] - 2026-06-07

Brush tool for manual mask editing, uv migration, and gating plot interactivity fix.

### Added
- Brush tool for manual mask painting on the intravascular page; radius and color configurable

### Changed
- Switched dependency manager from Poetry to uv and `pyproject.toml` converted to new format

### Fixed
- Gating plot click-to-add and drag-to-move lines broken in PyQt6 due to `cursor().shape() != 0` always evaluating `True` (strict enum vs. bare int) is now replaced with `toolbar.mode` check
- Missing segmentation model file no longer silently swallowed -> shows an error dialog pointing to `config.yaml`

## [1.5.0] - 2026-06-03

Initial CCTA module with orthogonal viewer, 3D mesh renderer, and mask overlay.

### Added
- CCTA tri-plane viewer (axial / coronal / sagittal) with aspect-corrected slicing, synchronised crosshair, window/level, and zoom
- VTK-based 3D surface renderer for segmentation masks with per-label colouring; camera resets to fit geometry on each render
- Mask overlay panel with per-label visibility toggles, editable names, colour swatches, and opacity slider
- CCTA I/O: DICOM-series reader with HU calibration; NIfTI volume and mask reader; BIDS JSON sidecar support
- Sidebar navigation to switch between Intravascular and CCTA pages
- `domain/ccta_display_types.py` and `domain/oct_display_types.py` for display constants and the OCT false-colour LUT
- `WarningMessage` popup class
- Error dialogs when clicking Render 3D without a mask loaded or with all labels hidden
- Warning when a grayscale OCT NIfTI receives the false-colour LUT automatically
- Auto-prompt to load a mask after opening a NIfTI file (IVUS or CCTA); file picker starts in the image folder
- Open Mask remembers the last image folder; resets on new image load

### Changed
- New image load now fully reinstantiates the page (`Master.reload_intravascular` / `reload_ccta`) instead of per-field reset, guaranteeing clean state
- `dicom_dir.py` -> `ccta_io.py`; `_3DViewerCCTA` -> `CctaViewer3D`; `MaskControlTab` -> `MaskPanel`; `tool_tab/` flattened to `mask_panel.py`
- 3D render button moved out of the OpenGL surface into a Qt layout row to fix painting artefacts

### Fixed
- `CctaRuntimeData` initialised `labels` to a `Field` object instead of `[]` due to `field(default_factory=list)` being called inside a manual `__init__`
- Stale runtime state could silently persist across image loads in both Intravascular and CCTA
- VTK `wglMakeCurrent` errors on CCTA page reload; `Finalize()` now called before widget removal
- Re-rendering after hiding labels still rendered all labels; `_hidden_labels` is now tracked and respected
- "Rendering…" label appeared only after rendering completed instead of immediately on click

## [1.4.0] - 2026-05-28

Major refactor ensuring seperation of concerns and identifying several bugs like this.

### Added
- Progress Dialog for reading in images

### Changed
- Complete structure from:
```
.
├───gating
├───gui
│   ├───left_half
│   ├───popup_windows
│   ├───right_half
│   └───_utils
├───input_output
├───report
└───segmentation
```
to: 
```
.
├───domain
├───gating
├───gui
│   ├───left_half
│   ├───popup_windows
│   ├───right_half
│   └───_utils
├───input_output
│   ├───input
│   └───output
├───segmentation
└───tools
```
With domain now including all the data structures used by the program and report integrated into output.

### Fixed
- With new structure all bugs with improper cleaning of data when loading new image are resolved, since runtime data is stored in `RuntimeData` class directly.

## [1.3.2] - 2026-05-08

### Added
- Multi-pair start/end labelling for closed splines: double-clicking a knot point on a finalized closed spline shows a QMenu popup ("Mark as Start", "Mark as End", "Remove Label"), allowing any number of start/end pairs to be assigned on the same contour
- Per-pair dotted closure arcs: each matched (start, end) pair renders a solid lesion arc and a complementary dotted closure arc with no visual overlap; additional pairs are composited via a boolean point mask so the solid and dotted paths are always strictly non-overlapping

### Changed
- Open splines now auto-assign start/end coordinates to the first and last knot point on finalization; no user interaction required
- `Contour.start_coords` / `end_coords` schema changed from a single `(x, y)` tuple per contour index to a `List[Tuple[float, float]]`; old JSON files are transparently migrated on load via `_normalize_coord_entry`

### Fixed
- Open spline double-click correctly ends the contour at the double-click position (spurious preceding `mousePressEvent` knot intentionally kept in geometry so `full_contour[-1]` snaps to the click location)

## [1.3.1] - 2026-05-06

### Added
- NIfTI image support: `parse_nifti` and `parse_nifti_oct` functions in `metadata.py` mirror the existing DICOM parsers, extracting resolution, pullback speed, pullback length, frame rate, and image dimensions from the NIfTI header via SimpleITK
- NIfTI OCT colour display: RGB frames stored as `images_rgb` so the display renderer and longitudinal view serve colour images, matching the DICOM OCT behaviour

### Fixed
- NIfTI OCT axis ordering: SimpleITK returns scalar 4D NIfTI with channels at dim 0 `(3, F, H, W)`; transposed to channels-last `(F, H, W, 3)` before grayscale conversion
- Bare `except:` in NIfTI loading path replaced with `except Exception` and `traceback.print_exc()` so errors are no longer silently swallowed
- `display.py` and `longitudinal_view.py` now check for `images_rgb` before falling back to `dicom.pixel_array`, preventing an `AttributeError` crash when loading NIfTI OCT files
- `reset_state` clears `images_rgb` to prevent stale NIfTI RGB data bleeding into subsequent DICOM loads

## [1.3.0] - 2026-03-17
Beta version for AIVUS-OCT

### Added
- Panning mode with Ctrl+LMB drag
- Tag every x mm functionality
- Log file clean up function
- Display areas in longitudinal view as dots
- Direct links to report a problem or request a feature under Help menu

### Fixed
- Panning mouse behaviour and Escape key to exit drawing mode
- Cursor shape only shown inside display area
- Bug where slider disappears for lumen and lumen type is always selected after closing contour
- Deleting of end coordinates
- Hardcoded Abbott exception for missing framerate metadata in hospital DICOM headers
- Open spline downsample
- Zooming fix
- Logger warnings
- Guard against garbage collector of other systems

### Changed
- Mouse wheel now scrolls through frames; LMB used for zooming
- Split right-half display logic into separate OCT and IVUS builds
- Fixed monkey patching of right and left half

## [1.2.2] - 2026-03-06
### Added
- Added a logger functionality to main loop
- Added a startup banner

## [1.2.1] - 2026-03-05
Now runs on PyQt6

### Added
- Set up for Windows using GPU acceleration
- A segmentation clean up function, that adds a contour around the catheter if segmentation could not produce one.

### Changed
- updated tests to PyQt6 (not working yet)
- updated README.md

## [1.2.0] - 2026-03-05
Now runs on PyQt6

### Added
- Support for reading OCT data in addition to IVUS.
- Angle measurement tool for quantifying wire shadow artifacts.
- Contour types for EEM, calcium, lipid, macrophage, and side branches.
- Support for drawing single or multiple contours per type (all types except EEM and lumen support multiple).
- Open and closed spline modes; closed splines cast a ray to the EEM boundary.
- Uncertain region annotation: a start and end point can be set to mark the confident region, with the uncertain portion rendered as a dotted line.

### Changed
- Completely refactored the Display module for maintainability and correctness: enforces type safety, proper error handling, and single-responsibility design throughout.
- Separated spline object logic into two distinct classes - one for geometric calculations and one for the PyQt representation.

## [1.1.1] - 2025-10-19
### Changed
- update version in ``__version__.py`` and fix relative paths in ``conf.py``

## [1.1.0] - 2025-09-27
### Added
- Support for segmenting external elastic membrane (EEM), calcium, and branches.
- Refactored contour handling into an `Enum`, ensuring scalability for additional contours.

### Changed
- Adjusted all outputs to align with new contours.

## [1.0.0] - 2025-09-18
### Added
- Documentation published on ReadTheDocs.
- Direct link to the published paper added as a GitHub ribbon.

### Changed
- Declared first stable release (after paper publication).
- Updated citation from medRxiv to *Computer Methods and Programs in Biomedicine*.

[0.18.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/AI-in-Cardiovascular-Medicine/HolOrama/compare/v1.8.0...v0.1.0 
<!-- [1.8.0]: https://github.com/AI-in-Cardiovascular-Medicine/AIVUS-CAA/compare/v1.7.0...v1.8.0
[1.7.0]: https://github.com/AI-in-Cardiovascular-Medicine/AIVUS-CAA/compare/v1.6.3...v1.7.0
[1.6.0]: https://github.com/AI-in-Cardiovascular-Medicine/AIVUS-CAA/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/AI-in-Cardiovascular-Medicine/AIVUS-CAA/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/AI-in-Cardiovascular-Medicine/AIVUS-CAA/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/AI-in-Cardiovascular-Medicine/AIVUS-CAA/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/AI-in-Cardiovascular-Medicine/AIVUS-CAA/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/AI-in-Cardiovascular-Medicine/AIVUS-CAA/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/AI-in-Cardiovascular-Medicine/AIVUS-CAA/releases/tag/v1.0.0 -->