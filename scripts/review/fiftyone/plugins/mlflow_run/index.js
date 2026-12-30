// FiftyOne 1.22.1 exposes its plugin SDK and React as browser globals.
(() => {
  const plugin = "@vision-lab/mlflow-run";
  const { registerComponent, PluginComponentType } = window.__fop__;
  const { useCurrentDatasetName, viewName } = window.__fos__;
  const { Operator, OperatorConfig, registerOperator, types, useOperatorExecutor } = window.__foo__;
  const { useEffect, useState } = window.React;

  function RunLink({ adaptiveMenuItemProps }) {
    const dataset = useCurrentDatasetName();
    const current = window.recoil.useRecoilValue(viewName);
    const { execute } = useOperatorExecutor(plugin + "/resolve_run");
    const [target, setTarget] = useState(null);

    // The grid measures the ComponentView wrapper, not the button inside it.
    const button = window.React.useRef(null);
    window.React.useLayoutEffect(() => {
      if (!adaptiveMenuItemProps) return;
      const item = button.current.parentElement;
      item.dataset.itemId = adaptiveMenuItemProps["data-item-id"];
      item.style.flexShrink = "0";
      adaptiveMenuItemProps.refresh?.();
    }, []);

    // Resolve before the click so the link opens directly, even with popup blockers.
    useEffect(() => {
      let active = true;
      setTarget(null);
      if (dataset && current) {
        execute({}, {
          skipOutput: true,
          callback: ({ result }) => {
            if (active) setTarget(result);
          },
        });
      }
      return () => { active = false; };
    }, [dataset, current]);

    const href = target?.dataset === dataset && target?.view === current
      ? target?.href
      : null;
    return window.React.createElement(window.__mui__.Button, {
      ref: button,
      variant: "contained",
      disableElevation: true,
      href: href || undefined,
      disabled: !href,
      target: "_blank",
      rel: "noopener noreferrer",
      size: "small",
      title: href ? current + " · MLflow Run 열기" : "연결된 MLflow Run이 없습니다",
      sx: {
        borderRadius: "1rem", fontSize: 13, fontWeight: 600,
        textTransform: "none", whiteSpace: "nowrap",
      },
    }, "MLflow ↗");
  }

  registerComponent({
    name: "VisionLabRunLink",
    type: PluginComponentType.Component,
    component: RunLink,
  });

  function placeLink(name, place) {
    class ShowLink extends Operator {
      get config() {
        return new OperatorConfig({ name, label: "MLflow", unlisted: true });
      }
      resolvePlacement() {
        return new types.Placement(place, new types.ComponentView("VisionLabRunLink"));
      }
    }
    registerOperator(ShowLink, plugin);
  }

  placeLink("mlflow_grid", types.Places.SAMPLES_GRID_ACTIONS);
  placeLink("mlflow_viewer", types.Places.SAMPLES_VIEWER_ACTIONS);
})();
