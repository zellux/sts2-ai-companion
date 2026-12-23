# Blog editions

Edit the article only in [research.html](../research.html#story). The builder reads the story, reuses the interactive lab and the shared STSRefs catalog, and writes standalone previews to the ignored `target/blog/` directory. Keep generated HTML out of Git.

Run from the repository root with Python 3.9 or later.

```sh
python3 docs/blog/build.py
python3 docs/blog/build.py --local-art
python3 docs/blog/build.py --local-art --chapters 1 4
```

- `public/index.html` and `public/single.html` use text and diagrams without private game art.
- `private/index.html` and `private/single.html` include the available illustrations from the local, ignored STSRefs overlay. Keep them on the private preview network. Omit private assets from published bundles.
- A chapter range creates a separate static excerpt such as `single-1-4.html`. Chapter numbers are one-based and inclusive. It does not overwrite the complete editions.

The web edition supports direct chapter links, continuous and single-chapter reading, the interactive lab, and touch previews. The separately linked single-page edition uses no scripts and keeps styles inline. It is a reading and layout preview. Check image uploads and formatting in the publishing editor before sending. Rebuild after changing the canonical article, lab or card references.

GitHub Pages publishes the [interactive article](https://zellux.github.io/sts2-ai-companion/) and [single-page edition](https://zellux.github.io/sts2-ai-companion/single.html) from this repository. Changes to the article, builder, shared references or workflow on `main` trigger [Publish blog](../../.github/workflows/blog.yml). Only the two public HTML files are deployed.
