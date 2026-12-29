# Releasing LLM2Decision

The distribution is `llm2decision-depth`. The Python module and CLI remain `llm2decision`. Use a clean environment because another project on PyPI uses that import name.

1. Bump the version in `pyproject.toml` and `CITATION.cff`. Verify the conversion and CPU test jobs and publish the matching GitHub release, such as `v0.3.0`.
2. The Build release workflow builds both archives from the tag, checks package metadata and version, and attaches the tested wheel and source archive to the release.
3. For the first PyPI publication, configure a [pending trusted publisher](https://pypi.org/manage/account/publishing/) on the maintainer's account using the settings below. Existing projects use their publishing settings. No long-lived PyPI token is needed.
4. Run [Publish release assets to PyPI](https://github.com/K0ykwon/LLM2Decision/actions/workflows/publish.yml) from main with the existing release tag. The workflow downloads the same assets and uses the `pypi` environment for the upload. Check the public index and install the released version in a new virtual environment.

| PyPI setting | Value |
| --- | --- |
| Project | llm2decision-depth |
| Owner | K0ykwon |
| Repository | LLM2Decision |
| Workflow filename | publish.yml |
| Environment | pypi |

To build locally, run `python -m pip install build twine`, `python -m build` and `python -m twine check --strict dist/*`.
