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
            children: noUpdate,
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

    boxplot: function(hoverData) {
        const inputs = TooltipInputModel.fromHoverData(hoverData);
        if (!inputs || !inputs.customdata) {
            return TooltipOutputModel.dismiss().toDash();
        }
        const unit = "m";
        return tableTooltip({
            bbox: inputs.bbox,
            data: {
                "Profile": inputs.customdata.profile,
                "Type": inputs.customdata.kind,
                "Median": formatQuantity(inputs.customdata.median, unit),
                "Q1": formatQuantity(inputs.customdata.q1, unit),
                "Q3": formatQuantity(inputs.customdata.q3, unit),
                "Min": formatQuantity(inputs.customdata.min, unit),
                "Max": formatQuantity(inputs.customdata.max, unit),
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
