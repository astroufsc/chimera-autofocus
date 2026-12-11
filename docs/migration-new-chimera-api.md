# Fix chimera-autofocus to match new chimera API

## Context

The chimera-autofocus plugin at `/Users/william/workspace/chimera/chimera-autofocus/` was written against an older version of chimera. Three concrete API changes in the current chimera (`/Users/william/workspace/chimera/chimera/`) break the plugin at runtime:

1. `ChimeraObject.get_manager()` no longer exists — `get_image_server()` now takes a chimera object directly.
2. `camera.expose()` returns a tuple of `Image.url()` strings (each formatted as `"file://{path},{http_url}"`), not the legacy comma-string-then-split shape the autofocus code assumes.
3. `Image.extract()` was renamed: positional `config` → keyword `params=`, `saveCatalog=` → `save_catalog=`, `saveConfig=` → `save_config=`.

All chimera namespace imports the plugin uses are still present and valid — only the call sites that touch the three items above need to change. No interface signature changes (`Autofocus.focus(...)`, `Focuser.move_to`, `step_complete` event, etc. are unchanged).

The plugin is a single source file with no tests; the migration is contained to one function-level rewrite plus two small call-site fixes.

## Files modified

- [chimera_autofocus/controllers/autofocus.py](../../workspace/chimera/chimera-autofocus/chimera_autofocus/controllers/autofocus.py) — only file with code changes.

## Reference implementations to mirror

- [chimera-pverify pointverify.py:50-81](../../workspace/chimera/chimera-pverify/src/chimera_pverify/controllers/pointverify.py#L50-L81) — canonical migrated pattern for `expose() → Image.from_url() → image.filename` flow.
- [chimera-swope orchestrator.py:514-554](../../workspace/chimera/chimera-swope/chimera_swope/util/slit_alignment/orchestrator.py#L514-L554) — secondary reference; shows defensive parsing of the `Image.url()` comma-format.
- [chimera image.py:417-449](../../workspace/chimera/chimera/src/chimera/util/image.py#L417-L449) — new `extract(params, save_catalog, save_config)` signature.
- [chimera image.py:203-218](../../workspace/chimera/chimera/src/chimera/util/image.py#L203-L218) — `Image.url()` format and `Image.from_url()` parser.
- [chimera camera.py:85-111](../../workspace/chimera/chimera/src/chimera/instruments/camera.py#L85-L111) — confirms `expose()` returns `tuple(Image.url())`.
- [chimera imageserver/util.py:7-14](../../workspace/chimera/chimera/src/chimera/controllers/imageserver/util.py#L7-L14) — confirms `get_image_server(chimera_object)` takes the object directly (`get_manager()` removed).

## Changes

### 1. `_take_image` (lines 418-470) — rewrite

Replace the body that does `image.split(',')[0]` and `ImageUtil.download(image, image_path)` (which passes a string where an `Image` is expected) with the pverify-style flow:

```python
def _take_image(self):
    if self._debugging:
        try:
            frame = self._debug_images[self._debug_image]
            self._debug_image += 1

            img = Image.from_file(frame)
            srv = get_image_server(self)
            if srv is not None:
                return srv.register(img)
            return frame, img
        except IndexError:
            raise ChimeraException("Cannot find debug images")

    self.image_request["filename"] = os.path.basename(
        ImageUtil.make_filename("focus-$DATE")
    )

    cam = self.get_cam()

    if self.filter:
        filter = self.get_filter()
        filter.set_filter(self.filter)

    frames = cam.expose(self.image_request)

    if not frames:
        raise Exception("Could not take an image")

    image = Image.from_url(frames[0])
    if image is None:
        raise ChimeraException(f"Could not load image from {frames[0]}")

    if not os.path.exists(image.filename):
        t0 = time.time()
        self.log.debug(f"Downloading image from server to {image.filename}")
        if not ImageUtil.download(image):
            raise ChimeraException(
                f"Error downloading image {image.filename} from {image.http()}"
            )
        self.log.debug(
            "Finished download. Took %3.2f seconds" % (time.time() - t0)
        )

    return image.filename, image
```

Notes:
- The Windows path / `ntpath` branch in the old code is dead — `Image.from_url()` already picks the local-file portion of `Image.url()` and falls back to the http URL transparently.
- `ImageUtil.download(image)` defaults `out_file=image.filename`, so no explicit second arg needed.
- The `import ntpath` at line 2 becomes unused — remove it.

### 2. `_find_stars` (line 509) — rename keyword args

```python
return frame.extract(
    params=config,
    save_catalog=catalog_name,
    save_config=config_name,
)
```

(`config` becomes the value of the new `params=` kwarg; `saveCatalog` / `saveConfig` become snake_case.)

### 3. Debug-mode `get_image_server` call (line 425)

Already covered by the `_take_image` rewrite above: `get_image_server(self.get_manager())` → `get_image_server(self)`. The second occurrence on line 455 disappears with the dead Windows branch.

### 4. Unused imports cleanup

After the rewrite, `ntpath` is no longer referenced — drop the `import ntpath` line.

## Verification

There are no unit tests in chimera-autofocus. Verify by:

1. **Import sanity** — from the chimera-autofocus directory with chimera on the Python path:
   ```bash
   cd /Users/william/workspace/chimera/chimera-autofocus
   uv run --project ../chimera python -c "from chimera_autofocus.controllers.autofocus import Autofocus; print('ok')"
   ```
   Should print `ok` with no `ImportError` / `AttributeError`.

2. **Smoke test the call paths** — the three behaviors that changed:
   - `get_image_server(self)` accepts a `ChimeraObject` (not `self.get_manager()`).
   - `camera.expose(image_request)` result is iterated as a tuple of URL strings, parsed by `Image.from_url(frames[0])`.
   - `frame.extract(params=..., save_catalog=..., save_config=...)` accepts the new kwargs.

   Stand up a chimera session with FakeCamera + FakeFocuser + FakeFilterWheel and run a short autofocus (`start=100, end=200, step=50`); confirm a focus value comes back and a plot/log is written under `SYSTEM_CONFIG_DIRECTORY/autofocus-<timestamp>/`.

3. **Live verification** (optional, when an instrument is available) — run `focus()` against the real Henrietta/Swope camera+focuser; confirm a fit is returned and the focuser is left at the best position.
