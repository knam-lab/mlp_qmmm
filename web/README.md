# MLP-QMMM Configuration Studio

A static, client-side application for preparing configuration YAML for the matching MLP-QMMM trainer. No server-side training, account, database, dataset uploads, CDN or JavaScript package installation is required. The form uses the bundled JSON schema. It supports four built-in architectures, NumPy and CHARMM adapters, eight energy modes, typed model/trainer controls, loss settings, schedules, optional goal stopping, and packed-batch budgets. The generated YAML is ordinary text; copy or download it. Save/load editable **JSON** to resume editing (arbitrary YAML import is not implemented).

## Run locally

Open `standalone.html` directly in a browser, or serve the directory:

```bash
python -m http.server 8000 --directory web
```

Go to `http://localhost:8000/`. If you extracted the web-only archive, run the command from the extracted directory with `--directory .`. The standalone file contains its own scripts and CSS. Copy may be restricted in some browsers/file origins; download remains available.

## Host publicly

- GitHub Pages: create a website repository and copy this directory's contents (including `.nojekyll`) to the root. Push the files. In Settings → Pages, select Deploy from a branch, your desired branch, and `/ (root)`, then save. The published address appears in Pages settings.
- In the combined repository, you may instead use the included `Publish configuration studio` workflow: enable GitHub Actions as the Pages source, then manually run the workflow from Actions. It publishes only `web/`.
- Any static host (e.g. your lab web server) can serve the files; `index.html`, `style.css`, `schema-data.js`, and `app.js` must share a directory. `standalone.html` can also be published alone.

The browser never reads simulation files or executes Python; paths refer to the filesystem of the host where you eventually run the trainer. The host's normal HTTP access logs may record visits, but this app does not submit the configuration. Validate the downloaded file on that host:

```bash
mlp-qmmm config.yaml --strict-schema --check-config
mlp-qmmm config.yaml
```

The first command checks schema and cross-field rules without loading the dataset. The second automatically selects the static or flexible training entry point. Device availability, model construction and dataset-specific constraints are checked during training.

## Maintain the contract

In the full repository, the authoritative schema is `src/mlp_qmmm/trainer_config_schema.json`. Modify it or the authored sources in `web_src/training/` and `web_src/testing/`, then run `python tools/build_web.py` and `python tools/build_web.py --check`. The evaluation studio has its own schema (`tester_config_schema.json`) and offline page `testing/standalone.html`. Do not manually edit the generated schema files or standalone HTML. Model options for future architectures require a schema branch, model registry entry and UI selector/label. Custom imported Python model modules are intentionally not exposed by the public generator. The backend still supports explicit module/class and layout for trusted local configs.

`tests/test_web.py` verifies the live DOM in Chromium and runs generated configs through the backend. Browser validation is a preliminary subset of JSON Schema plus cross-field checks; backend checks remain authoritative. The test does not require public web hosting.
