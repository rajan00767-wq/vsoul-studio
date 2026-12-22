# Vsoul Studio

Local Qwen Image Edit app for photo enhancement and uniform workflows. Client UI is `index.html`.

## Project documentation

Start with the [desktop handover](AI_HANDOVER.md) and [development instructions](docs/AGENTS.md). The [reports folder](docs/reports/) contains engineering audits, validation results and historical plans. The [CPU regression guide](tests/desktop_cpu/README.md) describes the isolated desktop checks.

## Commercial release status

The local Enhance endpoint defaults to Qwen. The explicit offline mode uses optical restoration and the hash-verified CPU BiRefNet package. Unverified model workflows are blocked at their own entry points, and retired model loaders stay disabled. Local development availability does not clear production distribution. See the [model license registry](docs/MODEL_LICENSE_REGISTRY.md) for the release decision.

## Development setup

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python download_models.py
python main.py
```

`download_models.py` downloads only the models used by this workspace: Qwen Image Edit 2511, BiRefNet-HR matting, and the optional local 2x/4x export model.

Uniform workflows that require facial landmarks or identity embeddings currently stop with a model-unavailable error. The local image-analysis fallbacks still provide basic portrait and fitting plans.

Open http://127.0.0.1:8000
