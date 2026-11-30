# Petra Treasury photo survey

Download Joseph Azzam’s RAW Petra Scan from the author’s article linked in the dated record, unpack the OBJ, MTL and PNG into one working directory and run `python build.py DIRECTORY`. The conversion samples triangle surface area and interpolates the original UV texture with a deterministic random seed. It normalizes the source z-up scan to the existing gallery unit-height convention.

Pack the resulting PLY to SOG v2 with splat-transform 3.12.0 on CPU and decode the SOG to PLY. Run `python cameras.py DIRECTORY PREVIOUS_PETRA_WORKSPACE` to create the independent cameras and `new-orbit` and `old-orbit` datasets. Render the decoded models with Spirula’s zero-iteration 3DGS evaluator into `new` and `old`, using the corresponding datasets, filename evaluation, no scene recentering and a 3,000,000-splat capacity. Run `python compare.py DIRECTORY` for the matched outputs, thumbnail and metrics.

The photo check uses camera 3 from the previous five-image plaza set. Only camera placement uses its architectural correspondences. All published appearance comes from Azzam’s own overcast photographs.
