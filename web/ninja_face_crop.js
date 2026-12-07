import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "NinjaFaceCrop.CustomControls",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "NinjaFaceCrop") return;
        const original = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = original?.apply(this, args);
            const previewToggle = this.widgets?.find((w) => w.name === "enable_preview");
            if (previewToggle) {
                const previewCallback = previewToggle.callback;
                const node = this;
                previewToggle.callback = function (...callbackArgs) {
                    const value = previewCallback?.apply(this, callbackArgs);
                    if (!previewToggle.value) {
                        node.imgs = null;
                        node.imageIndex = null;
                        node.setDirtyCanvas(true, true);
                    }
                    return value;
                };
            }
            const toggle = this.widgets?.find((w) => w.name === "custom_crop");
            if (!toggle) return result;
            const controls = this.widgets.filter((w) => ["width", "height", "x_offset", "y_offset"].includes(w.name));
            const originalProperties = controls.map((widget) => ({ widget, type: widget.type, computeSize: widget.computeSize }));
            const update = () => {
                for (const { widget, type, computeSize } of originalProperties) {
                    widget.type = toggle.value ? type : "hidden";
                    widget.computeSize = toggle.value ? computeSize : () => [0, -4];
                }
                this.setSize(this.computeSize());
                this.setDirtyCanvas(true, true);
            };
            const callback = toggle.callback;
            toggle.callback = function (...callbackArgs) {
                const value = callback?.apply(this, callbackArgs);
                update();
                return value;
            };
            const configure = this.onConfigure;
            this.onConfigure = function (...configureArgs) {
                const value = configure?.apply(this, configureArgs);
                update();
                return value;
            };
            update();
            return result;
        };
    },
});
