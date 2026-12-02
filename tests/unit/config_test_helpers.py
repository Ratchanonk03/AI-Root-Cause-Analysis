"""Offline configuration fixtures for entry-point tests."""

from pathlib import Path

from azure_dev_ops_helpers import make_application


def patch_application(
    mocker, module, *, return_value=None, side_effect=None, **kwargs
):
    def load(path, *, context_key, project_root):
        if side_effect is not None:
            if isinstance(side_effect, BaseException):
                raise side_effect
            return side_effect(
                path, context_key=context_key, project_root=project_root
            )
        section = next(iter((return_value or {context_key: {}}).values()))
        values = dict(section)
        lookup = values.pop("lookup_path", None)
        repository = {
            "target_organization": values.get("organization", "org"),
            "target_project": "project",
            "repo_path": "repo",
            "branch": "main",
        }
        result = make_application(
            context_key=context_key, repository=repository, **values
        )
        if lookup is not None:
            lookup = Path(lookup)
            result = result.model_copy(
                update={
                    "lookup_path": lookup
                    if lookup.is_absolute()
                    else project_root / lookup,
                }
            )
        return result

    return mocker.patch.object(
        module.ApplicationConfig, "from_yaml", side_effect=load, **kwargs
    )


def patch_dataset(mocker, module, **kwargs):
    return mocker.patch.object(module.DatasetConfig, "from_yaml", **kwargs)
