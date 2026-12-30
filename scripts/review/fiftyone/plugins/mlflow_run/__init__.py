"""Resolve the saved view for the MLflow toolbar buttons without writing to it."""

import os

import fiftyone.operators as foo

from tracking.review_links import saved_view_url


class ResolveRun(foo.Operator):
    @property
    def config(self):
        return foo.OperatorConfig(name="resolve_run", label="MLflow Run", unlisted=True)

    def execute(self, ctx):
        name = ctx.request_params.get("view_name")
        uri = os.environ["MLFLOW_TRACKING_URI"]
        return {
            "dataset": ctx.dataset_name,
            "view": name,
            "href": saved_view_url(uri, ctx.dataset, name) if name else None,
        }


def register(plugin):
    plugin.register(ResolveRun)
