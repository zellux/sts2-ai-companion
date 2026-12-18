# Offline game references

Open [the library](index.html) directly in a browser. Search in either language or by ID, hover or focus a name to inspect it, and copy the HTML. Tap a name on touch screens. Escape or an outside click dismisses the tooltip.

## Embed in a visualization

For a page in `docs/`, load the stylesheet in the head and the scripts in order at the end of the body. Omit the first script when distributing a page without the private export. Plain Markdown viewers cannot run the widget.

```html
<link rel="stylesheet" href="refs/refs.css">

<span data-sts="Bash"></span>
<span data-sts="BurningBlood"></span>
<span data-sts="Shrinker Beetle"></span>
<span data-sts="DefendIronclad" data-keep-label>block here</span>

<script src="refs/local.js"></script>
<script src="refs/refs.js"></script>
```

Set the page or parent language with `lang="en"` or `lang="zh-CN"`. Call `STSRefs.refresh()` after switching languages and `STSRefs.mount(container)` after inserting new descendants. To extend the library, add a bilingual entry in [refs.js](refs.js) using the existing key convention. Set an explicit `kind` if the category is ambiguous. The Wiki also recognizes these keys in its existing `data-term` markup.

## Refresh from Steam

From the repository root with Node, Python 3 and Pillow with WebP support installed, run the following command. The default path is the macOS Steam installation.

```sh
python3 docs/refs/export.py
# Alternative for a custom install without Pillow
python3 docs/refs/export.py --text-only "/path/to/Slay the Spire 2.pck"
```

The exporter reads an unencrypted Godot v3 pack and limits the overlay to matching library entries. It writes a private, gitignored `local.js`. Keep this file out of published bundles. Without it, the browser may report a missing optional script and uses the bundled bilingual descriptions and category icons.

Names, move lists and supported effect text come from the installed English and Simplified Chinese tables. Base numbers in `VALUES`, upgrade notes and tactics are editorial and should be reviewed after balance changes. Effects with unresolved game variables fall back to the handbook. Monster animation sheets use the category icon. Game versions can differ from the training simulator.
