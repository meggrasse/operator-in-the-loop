// Dash defensive pattern in case this asset loads before `dash_clientside`
// (so we can set the tooltips).
window.dash_clientside = window.dash_clientside || {};

const DASH_HTML = "dash_html_components";
const MISSING_VALUE_LABEL = "N/A";

// Parsed hover payload from Plotly. Null from fromHoverData means dismiss.
class TooltipInputModel {
    constructor({pt, bbox, customdata}) {
        this.pt = pt;
        this.bbox = bbox;
        this.customdata = customdata;
    }

    static fromHoverData(hoverData) {
        // Nothing is hovered.
        if (!hoverData || !hoverData.points || !hoverData.points.length) {
            return null;
        }
        // Closest point.
        const pt = hoverData.points[0];
        return new TooltipInputModel({
            pt,
            bbox: pt.bbox,
            customdata: pt.customdata,
        });
    }
}

class TooltipOutputModel {
    constructor({show, bbox, children}) {
        this.show = show;
        this.bbox = bbox;
        this.children = children;
    }

    static dismiss() {
        const noUpdate = window.dash_clientside.no_update;
        return new TooltipOutputModel({
            show: false,
            bbox: noUpdate,
            // Clear children so .hover-content becomes :empty and drops the subcard's z-index.
            children: null,
        });
    }

    toDash() {
        return [this.show, this.bbox, this.children];
    }
}

function tableTooltip({bbox, data, title, subtitle}) {
    function tableRowComponent(label, value) {
        return {
            type: "Tr",
            namespace: DASH_HTML,
            props: {
                children: [
                    {
                        type: "Td",
                        namespace: DASH_HTML,
                        props: {className: "tooltip-table-label", children: label},
                    },
                    {
                        type: "Td",
                        namespace: DASH_HTML,
                        props: {className: "tooltip-table-value", children: value},
                    },
                ],
            },
        };
    }

    const tableRows = [];
    for (const [label, value] of Object.entries(data)) {
        tableRows.push(tableRowComponent(label, value ?? MISSING_VALUE_LABEL));
    }
    const children = [];
    if (title) {
        children.push({
            type: "Div",
            namespace: DASH_HTML,
            props: {className: "tooltip-title", children: title},
        });
    }
    if (subtitle) {
        children.push({
            type: "Div",
            namespace: DASH_HTML,
            props: {className: "tooltip-subtitle", children: subtitle},
        });
    }
    children.push({
        type: "Table",
        namespace: DASH_HTML,
        props: {
            className: "tooltip-table",
            children: tableRows,
        },
    });
    return new TooltipOutputModel({
        show: true,
        bbox: bbox,
        children: {
            type: "Div",
            namespace: DASH_HTML,
            props: {className: "tooltip-content", children},
        },
    }).toDash();
}

function formatQuantity(value, unit) {
    const numValue = Number(value);
    if (value == null || Number.isNaN(numValue)) {
        return MISSING_VALUE_LABEL;
    }
    return numValue.toFixed(2) + " " + unit;
}

function heatmapTooltip(hoverData, unit) {
    const inputs = TooltipInputModel.fromHoverData(hoverData);
    if (!inputs) {
        return TooltipOutputModel.dismiss().toDash();
    }
    return tableTooltip({
        bbox: inputs.bbox,
        data: {
            "Residual": formatQuantity(inputs.pt.z, unit),
            "Time": inputs.pt.x,
            "Site": inputs.pt.y,
        },
    });
}

window.dash_clientside.operator_in_the_loop_tooltips = {
    sensorMap: function(hoverData) {
        const inputs = TooltipInputModel.fromHoverData(hoverData);
        if (!inputs || !inputs.customdata) {
            return TooltipOutputModel.dismiss().toDash();
        }
        return tableTooltip({
            bbox: inputs.bbox,
            data: {
                "Device": inputs.customdata.device,
                "Received Readings": inputs.customdata.received,
                "Valid Readings": inputs.customdata.valid,
            },
            title: inputs.customdata.site,
            subtitle: inputs.customdata.kind,
        });
    },

    pressureHeatmap: function(hoverData) {
        return heatmapTooltip(hoverData, "m");
    },

    flowHeatmap: function(hoverData) {
        return heatmapTooltip(hoverData, "L/s");
    },

    boxplot: function(hoverData, figure) {
        const inputs = TooltipInputModel.fromHoverData(hoverData);
        const meta = inputs && figure?.data?.[inputs.pt.curveNumber]?.meta;
        if (!inputs || !meta) {
            return TooltipOutputModel.dismiss().toDash();
        }
        const unit = "m";
        return tableTooltip({
            bbox: inputs.bbox,
            data: {
                "Profile": meta.profile,
                "Type": meta.kind,
                "Median": formatQuantity(meta.median, unit),
                "Q1": formatQuantity(meta.q1, unit),
                "Q3": formatQuantity(meta.q3, unit),
                "Min": formatQuantity(meta.min, unit),
                "Max": formatQuantity(meta.max, unit),
            },
        });
    },

    criticalPoint: function(hoverData) {
        const inputs = TooltipInputModel.fromHoverData(hoverData);
        if (!inputs || !inputs.customdata) {
            return TooltipOutputModel.dismiss().toDash();
        }
        const unit = "m";
        return tableTooltip({
            bbox: inputs.bbox,
            data: {
                "Profile": inputs.customdata.profile,
                "Time": inputs.customdata.time,
                "Pressure": formatQuantity(inputs.customdata.pressure, unit),
                "Uncertainty": formatQuantity(inputs.customdata.uncertainty, unit),
            },
        });
    },

    timeBasedFlowMod: function(hoverData) {
        const inputs = TooltipInputModel.fromHoverData(hoverData);
        if (!inputs || !inputs.customdata) {
            return TooltipOutputModel.dismiss().toDash();
        }
        return tableTooltip({
            bbox: inputs.bbox,
            data: {
                "Time": inputs.customdata.time,
                "Outlet Pressure": formatQuantity(inputs.customdata.pressure, "m"),
                "Flow": formatQuantity(inputs.customdata.flow, "L/s"),
            },
            title: inputs.customdata.site,
        });
    },

    flowModulation: function(hoverData) {
        const inputs = TooltipInputModel.fromHoverData(hoverData);
        if (!inputs || !inputs.customdata) {
            return TooltipOutputModel.dismiss().toDash();
        }
        return tableTooltip({
            bbox: inputs.bbox,
            data: {
                "Flow": formatQuantity(inputs.customdata.flow, "L/s"),
                "Outlet Pressure": formatQuantity(inputs.customdata.pressure, "m"),
            },
            title: inputs.customdata.site,
        });
    },
};

// Working around a Plotly scattermap quirk, where `plotly_unhover` doesn't
// seem to be invoked on a mouseout event.
function unhoverSensorMap(event) {
    const gd = document.querySelector("#sensor-map .js-plotly-plot");
    if (gd && gd._hoverdata && window.Plotly && window.Plotly.Fx) {
        window.Plotly.Fx.unhover(gd, event);
    }
}

document.addEventListener("mouseout", function(event) {
    const map = document.getElementById("sensor-map");
    if (map && map.contains(event.target) && !map.contains(event.relatedTarget)) {
        unhoverSensorMap(event);
    }
});

for (const eventName of ["wheel", "mousedown"]) {
    document.addEventListener(eventName, function(event) {
        const map = document.getElementById("sensor-map");
        if (map && map.contains(event.target)) {
            unhoverSensorMap(event);
        }
    }, {passive: true});
}

window.addEventListener("scroll", unhoverSensorMap, {passive: true});
