# Annotation and sentence review

Run the existing service with `tool/start.sh` in its configured environment; open port 8765 in the browser.

## Place context

**Map context** in the tile editor and sentence-review toolbar opens a resizable OpenStreetMap panel while leaving the annotation image visible. Pan and zoom to read nearby place names, schools, industrial areas, farmland and other features where they are mapped. Use **Open larger map / inspect features** to explore the location on OpenStreetMap. Close the panel with **Close** or the toolbar button. If it stays open while moving between tiles, it follows the current tile.

The map loads only when requested, through OSM's standard interactive embed. It requires browser internet access; the annotation tool still works if that service is unavailable. Attribution is supplied by the embed. No API key, GPU, tile downloads or new Python dependencies are needed. See the [OSM tile usage policy](https://operations.osmfoundation.org/policies/tiles/).

The read-only `/api/tile/{id}/context` endpoint obtains the marker from `lat`/`lon` in `data/tiles/manifest.jsonl`. Missing or invalid coordinates show an unavailable-location message, with no guessed location. The roughly 1 km initial map window shows surroundings rather than claiming to outline the image footprint. Selection-grid `bbox` values are not used for pixel alignment: fetched imagery, especially NAIP windows, need not share that exact footprint.

OSM reflects current contributed mapping, which can differ from the image's acquisition date and contain incomplete labels. Use it as context and confirm descriptions against visible image evidence. Opening the map does not modify annotations, expression decisions, exports or model inputs, and it does not run SAM.

After installing these changes on a running instance, restart the Python service to load the new endpoint and refresh the browser. Frontend and server must both be updated. This checkout has no tile manifest/images, so it cannot display a real annotation session by itself.

Coordinate regression checks:

```bash
python -m unittest discover -s tool -p 'test_map_context.py'
```

## Unaccepted SAM proposals

Saving or autosaving an unfinished tile preserves its unaccepted suggestions as `suggestion_ids` in the review file. Reopening reloads their original SAM geometry and masks, still as suggestions. They remain separate from accepted objects and exports. Explicitly dismissing suggestions persists an empty list; marking a tile done or rejected drops remaining suggestions as before. Browser-unload saves use the same protocol.

This does not recover suggestion state from older review files that never recorded it. Raw SAM output is unchanged; avoid **Start over** on an affected tile if it contains manual edits you want to keep.

Save/reload regression checks (CPU only, temporary data, no SAM weights):

```bash
python -m unittest discover -s tool -p 'test_review_suggestions.py'
```
