// FiftyOne 1.22.1 exposes its plugin SDK and React as browser globals.
(() => {
  const plugin = "@vision-lab/mlflow-run";
  const { registerComponent, PluginComponentType } = window.__fop__;
  const { useCurrentDatasetName, viewName } = window.__fos__;
  const { Operator, OperatorConfig, registerOperator, types, useOperatorExecutor } = window.__foo__;
  const { createElement: h, useEffect, useState } = window.React;
  const { Box, Button, Popover, Typography } = window.__mui__;
  const metrics = [
    ["map", "mAP 50–95"], ["ap50", "AP50"], ["f1", "F1"], ["precision", "Precision"],
    ["recall", "Recall"], ["tp", "TP"], ["fp", "FP"], ["fn", "FN"],
  ];

  // FiftyOne 1.22 keeps a heading and a placeholder for every excluded model.
  // Only hide empty pairs in saved views, without changing the shared layout.
  const compactGroups = `
    [data-cy^="sidebar-group-"][data-cy*=" · "][data-cy$="-field"]:has(
      + [data-cy="sidebar-field"] + [data-cy^="sidebar-group-"]
    ) > div,
    [data-cy^="sidebar-group-"][data-cy*=" · "][data-cy$="-field"]
      + [data-cy="sidebar-field"]:has(+ [data-cy^="sidebar-group-"]) > div {
      display: none;
    }
  `;

  function format(value, delta, count = false) {
    if (!Number.isFinite(value)) return "—";
    const number = count ? value.toLocaleString("en-US") : value.toFixed(4);
    return delta && value > 0 ? "+" + number : number;
  }

  function Scores({ run }) {
    const [anchor, setAnchor] = useState(null);
    // The image viewer can reclaim focus as its canvas finishes loading.
    // Escape should dismiss the open score menu before closing the image.
    window.React.useLayoutEffect(() => {
      if (!anchor) return;
      function closeMenu(event) {
        if (event.key !== "Escape") return;
        event.stopPropagation();
        setAnchor(null);
      }
      window.addEventListener("keydown", closeMenu, true);
      return () => window.removeEventListener("keydown", closeMenu, true);
    }, [anchor]);
    const delta = run.kind === "compare";
    const title = delta ? "비교 결과 · B − A" : "전체 평가 결과";
    const scores = run.metrics;
    const caption = run.split + (run.conf != null
      ? " · conf " + run.conf + " · IoU " + run.iou : "");
    return h(window.React.Fragment, null,
      h(Button, {
        "data-cy": "vision-lab-scores",
        "aria-expanded": Boolean(anchor),
        "aria-haspopup": "dialog",
        title: title + " · 상세 지표와 검수 사례 보기",
        size: "small",
        onClick: (event) => setAnchor(event.currentTarget),
        sx: {
          textTransform: "none", whiteSpace: "nowrap", fontSize: 12, fontWeight: 600,
          fontVariantNumeric: "tabular-nums", color: "text.primary", px: 1,
          "@media (max-width: 1399px)": {
            flexDirection: "column", fontSize: 11, lineHeight: 1.15, px: 0.5,
            alignItems: "flex-end", "& .separator": { display: "none" },
          },
        },
      },
      h("span", null, (delta ? "Δ " : "") + "mAP " + format(scores.map, delta)),
      h("span", { className: "separator", style: { whiteSpace: "pre" } }, " · "),
      h("span", null, "F1 " + format(scores.f1, delta) + " ▾")),
      h(Popover, {
        anchorEl: anchor, open: Boolean(anchor), onClose: () => setAnchor(null),
        anchorOrigin: { vertical: "bottom", horizontal: "right" },
        transformOrigin: { vertical: "top", horizontal: "right" },
        PaperProps: { role: "dialog", "aria-label": title, sx: { p: 2, width: 368, maxWidth: "90vw" } },
      },
        h(Typography, { variant: "subtitle2", sx: { fontWeight: 700 } }, title),
        h(Typography, { variant: "body2", sx: { my: 0.5, overflowWrap: "anywhere" } }, run.view),
        ...(run.model_ids || []).map((id, index) => h(Typography, {
          key: index, variant: "body2", sx: { fontFamily: "monospace", overflowWrap: "anywhere" },
        }, (delta ? (index === 0 ? "A · " : "B · ") : "") + id)),
        h(Typography, { variant: "caption", color: "text.secondary" },
          caption + " · 전체 분할 기준 · TP/FP/FN은 상자 수"),
        h(Box, {
          sx: { display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 1, my: 2 },
        }, ...metrics.map(([key, label]) => h(Box, { key },
          h(Typography, { variant: "caption", color: "text.secondary" }, label),
          h(Typography, {
            variant: "body2", sx: { fontWeight: 600, fontVariantNumeric: "tabular-nums" },
          }, format(scores[key], delta, ["tp", "fp", "fn"].includes(key))),
        ))),
        h(Typography, { variant: "subtitle2", sx: { mb: 1 } }, "검수 사례"),
        h(Box, { sx: { display: "flex", flexWrap: "wrap", gap: 0.75 } },
          ...run.views.map(({ label, slug, active }) => h(Button, {
            key: slug, size: "small", variant: active ? "contained" : "outlined",
            disableElevation: true, "aria-current": active ? "page" : undefined,
            href: window.location.pathname + "?view=" + encodeURIComponent(slug),
            sx: { fontSize: 12, textTransform: "none" },
          }, label)),
        ),
      ),
    );
  }

  function RunLink({ adaptiveMenuItemProps }) {
    const dataset = useCurrentDatasetName();
    const current = window.recoil.useRecoilValue(viewName);
    const { execute } = useOperatorExecutor(plugin + "/resolve_run");
    const [target, setTarget] = useState(null);

    // The grid measures the ComponentView wrapper, not the button inside it.
    const wrapper = window.React.useRef(null);
    window.React.useLayoutEffect(() => {
      const item = wrapper.current.parentElement;
      // ComponentView caps custom controls at 100px by default.
      item.style.maxWidth = "none";
      item.style.width = "max-content";
      item.style.flexShrink = "0";
      if (!adaptiveMenuItemProps) return;
      item.dataset.itemId = adaptiveMenuItemProps["data-item-id"];
      adaptiveMenuItemProps.refresh?.();
    }, [target]);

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
    const link = h(Button, {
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
    return h("span", {
      ref: wrapper, style: { display: "inline-flex", alignItems: "center", gap: 3 },
    }, current ? h("style", null, compactGroups) : null,
    href && target.metrics ? h(Scores, { key: current, run: target }) : null, link);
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
