# Releasing TrailRig

TrailRig uses PyPI Trusted Publishing. The repository never stores a PyPI API
token.

## One-time PyPI setup

Create a pending trusted publisher with:

```text
PyPI project: trailrig
Owner: imagist13
Repository: TrailRig
Workflow: publish.yml
Environment: pypi
```

Create the matching `pypi` environment in GitHub. Protecting it with a required
reviewer is recommended.

## Local validation

```powershell
python -m pip install -e ".[dev]"
python -m build
python -m twine check dist/*
```

Verify the installed wheel with the developer journey:

```powershell
trailrig init <temporary-directory>
cd <temporary-directory>
trailrig doctor --config trailrig.yaml
trailrig dev
trailrig inspect runs/<run-id>
```

## Publish

1. Update `pyproject.toml`, `trailrig.__version__`, `README.md`, and
   `CHANGELOG.md`.
2. Run Python, Go, wheel, and Ruff gates.
3. Commit and push `main`.
4. Create and push an annotated `v<version>` tag.
5. Create a GitHub Release for that tag.

The `publish` workflow builds an sdist and wheel, runs `twine check`, and uses
OIDC to upload them to PyPI.

PyPI versions are immutable. If an upload contains an error, publish a new
version rather than attempting to replace files.
