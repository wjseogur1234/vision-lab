"""Resolve the saved view for the MLflow toolbar buttons without writing to it."""

import os

import fiftyone.core.utils as fou
import fiftyone.operators as foo

from tracking.review_links import LABELS, saved_view_details


class ResolveRun(foo.Operator):
    @property
    def config(self):
        return foo.OperatorConfig(name="resolve_run", label="MLflow Run", unlisted=True)

    def execute(self, ctx):
        name = ctx.request_params.get("view_name")
        uri = os.environ["MLFLOW_TRACKING_URI"]
        details = saved_view_details(uri, ctx.dataset, name) if name else None
        if details:
            saved = set(ctx.dataset.list_saved_views())
            details["views"] = [
                {"label": LABELS[key], "slug": fou.to_slug(view), "active": view == name}
                for key, view in details["views"].items()
                if key in LABELS and view in saved
            ]
        return {"dataset": ctx.dataset_name, "view": name, **(details or {"href": None})}


def register(plugin):
    plugin.register(ResolveRun)
