import {
    DEFAULT_BACKGROUND_COUNT,
    DEFAULT_BACKGROUND_SCALE,
    DEFAULT_FOREGROUND_COUNT,
    DEFAULT_FOREGROUND_SCALE,
    DEFAULT_GRADIENT_END,
    DEFAULT_GRADIENT_START,
    DEFAULT_IMAGE_URL,
    DEFAULT_TEXT_SIZE_MULTIPLIER,
    INPUT_DEBOUNCE_MS,
    TIMELINE_PARAMETERS
} from "./constants";
import { formatCompactNumber } from "./math";
import type { TimelineController } from "./timeline";
import type {
    AssetMode,
    FishConfig,
    SpawnSettings,
    TextColorMode,
    TimelineCurve,
    TimelineParameterKey
} from "./types";

interface SliderBinding {
    id: string;
    token: string;
    decimals: number;
    defaultValue: number;
}

const SLIDER_BINDINGS: readonly SliderBinding[] = [
    { id: "bgCount", token: "b", decimals: 0, defaultValue: DEFAULT_BACKGROUND_COUNT },
    { id: "bgScale", token: "x", decimals: 2, defaultValue: DEFAULT_BACKGROUND_SCALE },
    { id: "fgCount", token: "f", decimals: 0, defaultValue: DEFAULT_FOREGROUND_COUNT },
    { id: "fgScale", token: "z", decimals: 2, defaultValue: DEFAULT_FOREGROUND_SCALE },
    { id: "fontSize", token: "g", decimals: 2, defaultValue: DEFAULT_TEXT_SIZE_MULTIPLIER }
];

const MODE_TO_SHORT: Record<AssetMode, string> = { image: "i", text: "t", composite: "c" };
const SHORT_TO_MODE: Record<string, AssetMode> = { i: "image", t: "text", c: "composite" };
const DEFAULT_TEXT_VALUE = "KOI";
const SHARE_FEEDBACK_MS = 2200;
const FLOAT_PARAM_EPSILON = 1e-3;

function decodeImageParam(raw: string): string {
    if (raw.startsWith("http://") || raw.startsWith("https://")) return raw;
    return `https://${raw}`;
}

function encodeImageParam(url: string): string {
    return url.startsWith("https://") ? url.slice(8) : url;
}

function normalizeHex(raw: string): string {
    const cleaned = raw.trim().replace(/^#/, "");
    return `#${cleaned}`;
}

export class PondUI {
    private timeline: TimelineController;
    private onRespawn: () => void;
    private onReplay: () => void;
    private debounceTimer: number | null = null;
    private shareFeedbackTimer: number | null = null;
    private liveValueElements = new Map<TimelineParameterKey, HTMLElement>();

    constructor(timeline: TimelineController, onRespawn: () => void, onReplay: () => void) {
        this.timeline = timeline;
        this.onRespawn = onRespawn;
        this.onReplay = onReplay;
    }

    public init(urlParams: URLSearchParams): void {
        const isExhibition = urlParams.get("v") === "1";
        if (isExhibition) {
            document.body.classList.add("exhibition-mode");
            const panel = document.getElementById("config-view");
            const toggleButton = document.getElementById("toggle-btn");
            if (panel) panel.classList.add("collapsed");
            if (toggleButton) toggleButton.textContent = "▶";
        }

        this.buildTimelineControls();
        this.applyUrlParams(urlParams);
        this.syncAllTimelineTracksToDom();
        this.syncVisibleControlSections();
        this.bindControlEvents();
        this.bindReplayButtons();
        this.bindShareButton();
        this.bindPanelToggle();
    }

    public readSpawnSettings(): SpawnSettings {
        return {
            mode: (this.getSelect("asset-mode-select")?.value as AssetMode) || "image",
            imageUrl: (this.getInput("input-image-url")?.value || "").trim(),
            textValue: this.getInput("input-text-string")?.value || "",
            textColorMode: (this.getSelect("text-color-style-select")?.value as TextColorMode) || "koi",
            gradientStart: this.getInput("picker-grad-start")?.value || DEFAULT_GRADIENT_START,
            gradientEnd: this.getInput("picker-grad-end")?.value || DEFAULT_GRADIENT_END,
            textSizeMultiplier: parseFloat(this.getInput("slide-fontSize")?.value || String(DEFAULT_TEXT_SIZE_MULTIPLIER)),
            backgroundCount: parseInt(this.getInput("slide-bgCount")?.value || String(DEFAULT_BACKGROUND_COUNT), 10),
            backgroundScale: parseFloat(this.getInput("slide-bgScale")?.value || String(DEFAULT_BACKGROUND_SCALE)),
            foregroundCount: parseInt(this.getInput("slide-fgCount")?.value || String(DEFAULT_FOREGROUND_COUNT), 10),
            foregroundScale: parseFloat(this.getInput("slide-fgScale")?.value || String(DEFAULT_FOREGROUND_SCALE)),
            randomSpawn: Boolean(this.getInput("check-randomSpawn")?.checked),
            adaptiveSizing: this.getInput("check-adaptiveSizing")?.checked ?? true
        };
    }

    public syncAllDomTracksToTimeline(): void {
        for (const param of TIMELINE_PARAMETERS) {
            this.syncDomTrackToTimeline(param.key);
        }
    }

    public updateLiveValues(config: FishConfig): void {
        for (const param of TIMELINE_PARAMETERS) {
            const element = this.liveValueElements.get(param.key);
            if (!element) continue;
            const formatted = config[param.key].toFixed(param.decimals);
            if (element.textContent !== formatted) {
                element.textContent = formatted;
            }
        }
    }

    /**
     * Builds a compact share URL that encodes only non-default settings and active tracks.
     */
    public buildShareUrl(): string {
        this.syncAllDomTracksToTimeline();
        const settings = this.readSpawnSettings();
        const params = new URLSearchParams();

        params.set("v", "1");

        if (settings.mode !== "image") {
            params.set("m", MODE_TO_SHORT[settings.mode]);
        }

        const hasImage = settings.mode === "image" || settings.mode === "composite";
        const hasText = settings.mode === "text" || settings.mode === "composite";

        if (hasImage) {
            if (settings.imageUrl && settings.imageUrl !== DEFAULT_IMAGE_URL) {
                params.set("i", encodeImageParam(settings.imageUrl));
            }
            if (settings.backgroundCount !== DEFAULT_BACKGROUND_COUNT) {
                params.set("b", String(settings.backgroundCount));
            }
            if (Math.abs(settings.backgroundScale - DEFAULT_BACKGROUND_SCALE) > FLOAT_PARAM_EPSILON) {
                params.set("x", formatCompactNumber(settings.backgroundScale));
            }
        }

        if (hasText) {
            const trimmedText = settings.textValue.trim();
            if (trimmedText && trimmedText !== DEFAULT_TEXT_VALUE) {
                params.set("t", trimmedText);
            }
            if (Math.abs(settings.textSizeMultiplier - DEFAULT_TEXT_SIZE_MULTIPLIER) > FLOAT_PARAM_EPSILON) {
                params.set("g", formatCompactNumber(settings.textSizeMultiplier));
            }
            if (settings.foregroundCount !== DEFAULT_FOREGROUND_COUNT) {
                params.set("f", String(settings.foregroundCount));
            }
            if (Math.abs(settings.foregroundScale - DEFAULT_FOREGROUND_SCALE) > FLOAT_PARAM_EPSILON) {
                params.set("z", formatCompactNumber(settings.foregroundScale));
            }
            if (settings.textColorMode === "gradient") {
                params.set("o", "g");
                if (settings.gradientStart.toLowerCase() !== DEFAULT_GRADIENT_START) {
                    params.set("gs", settings.gradientStart.replace(/^#/, ""));
                }
                if (settings.gradientEnd.toLowerCase() !== DEFAULT_GRADIENT_END) {
                    params.set("ge", settings.gradientEnd.replace(/^#/, ""));
                }
            }
        }

        if (settings.randomSpawn) params.set("r", "1");
        if (!settings.adaptiveSizing) params.set("d", "0");

        this.timeline.writeToUrlParams(params);
        return `${window.location.origin}${window.location.pathname}?${params.toString()}`;
    }

    private buildTimelineControls(): void {
        const container = document.getElementById("timeline-sequencer-container");
        if (!container) return;
        container.innerHTML = "";

        for (const param of TIMELINE_PARAMETERS) {
            const block = document.createElement("div");
            block.className = "param-timeline-block";
            block.id = `block-${param.key}`;
            block.innerHTML = `
                <div class="block-header">
                    <span>${param.label}</span>
                    <span id="live-val-${param.key}" class="live-value">${param.defaultValue}</span>
                </div>
                <div class="curve-selector-row">
                    <button class="curve-btn active" data-curve="none">Static</button>
                    <button class="curve-btn" data-curve="linear">Lin</button>
                    <button class="curve-btn" data-curve="cubic">Cub</button>
                    <button class="curve-btn" data-curve="exponential">Exp</button>
                </div>
                <div class="inputs-grid">
                    <div class="input-subfield">
                        <label id="lbl-${param.key}-start">Constant</label>
                        <input type="number" autocomplete="off" id="input-${param.key}-start" step="${param.step}" value="${param.defaultValue}">
                    </div>
                    <div class="input-subfield" id="field-${param.key}-end" style="display: none;">
                        <label>End Val</label>
                        <input type="number" autocomplete="off" id="input-${param.key}-end" step="${param.step}" value="${param.defaultValue}">
                    </div>
                    <div class="input-subfield" id="field-${param.key}-dur" style="display: none;">
                        <label>Time (s)</label>
                        <input type="number" autocomplete="off" id="input-${param.key}-dur" min="0.1" step="0.1" value="4.0">
                    </div>
                </div>
                <input type="hidden" id="cache-${param.key}-curve" value="none">
            `;

            block.querySelectorAll<HTMLButtonElement>(".curve-btn").forEach((button) => {
                button.addEventListener("click", () => {
                    const curve = (button.dataset.curve as TimelineCurve) || "none";
                    this.applyTrackCurveSelection(param.key, curve);
                    this.syncDomTrackToTimeline(param.key);
                });
            });

            ["start", "end", "dur"].forEach((field) => {
                block.querySelector(`#input-${param.key}-${field}`)?.addEventListener("input", () => {
                    this.syncDomTrackToTimeline(param.key);
                });
            });

            container.appendChild(block);

            const liveEl = block.querySelector<HTMLElement>(`#live-val-${param.key}`);
            if (liveEl) {
                this.liveValueElements.set(param.key, liveEl);
            }
        }
    }

    private applyUrlParams(params: URLSearchParams): void {
        const rawMode = params.get("m");
        const modeSelect = this.getSelect("asset-mode-select");
        if (rawMode && modeSelect && SHORT_TO_MODE[rawMode]) {
            modeSelect.value = SHORT_TO_MODE[rawMode];
        }

        const rawStyle = params.get("o");
        const styleSelect = this.getSelect("text-color-style-select");
        if (rawStyle === "g" && styleSelect) {
            styleSelect.value = "gradient";
        }

        const text = params.get("t");
        const textInput = this.getInput("input-text-string");
        if (text && textInput) {
            textInput.value = text;
        }

        const imageParam = params.get("i");
        const imageInput = this.getInput("input-image-url");
        if (imageParam && imageInput) {
            imageInput.value = decodeImageParam(imageParam);
        }

        const gradStart = params.get("gs");
        const startPicker = this.getInput("picker-grad-start");
        if (gradStart && startPicker) startPicker.value = normalizeHex(gradStart);

        const gradEnd = params.get("ge");
        const endPicker = this.getInput("picker-grad-end");
        if (gradEnd && endPicker) endPicker.value = normalizeHex(gradEnd);

        this.applyBooleanParam(params, "r", "check-randomSpawn");
        this.applyBooleanParam(params, "d", "check-adaptiveSizing");

        for (const slider of SLIDER_BINDINGS) {
            const raw = params.get(slider.token);
            if (!raw) continue;
            const parsed = parseFloat(raw);
            if (Number.isNaN(parsed)) continue;
            const input = this.getInput(`slide-${slider.id}`);
            const display = document.getElementById(`val-${slider.id}`);
            if (input) input.value = String(parsed);
            if (display) display.textContent = parsed.toFixed(slider.decimals);
        }
    }

    private syncAllTimelineTracksToDom(): void {
        for (const param of TIMELINE_PARAMETERS) {
            const track = this.timeline.getTrack(param.key);
            this.applyTrackCurveSelection(param.key, track.curve);

            const startInput = this.getInput(`input-${param.key}-start`);
            const endInput = this.getInput(`input-${param.key}-end`);
            const durInput = this.getInput(`input-${param.key}-dur`);
            if (startInput) startInput.value = track.startValue.toString();
            if (endInput) endInput.value = track.endValue.toString();
            if (durInput) durInput.value = track.duration.toString();
        }
    }

    private applyTrackCurveSelection(key: TimelineParameterKey, curve: TimelineCurve): void {
        const block = document.getElementById(`block-${key}`);
        if (!block) return;

        block.querySelectorAll<HTMLButtonElement>(".curve-btn").forEach((button) => {
            button.classList.toggle("active", button.dataset.curve === curve);
        });

        const cache = this.getInput(`cache-${key}-curve`);
        if (cache) cache.value = curve;

        const startLabel = document.getElementById(`lbl-${key}-start`);
        const endField = document.getElementById(`field-${key}-end`);
        const durField = document.getElementById(`field-${key}-dur`);
        const isAnimated = curve !== "none";

        if (startLabel) startLabel.textContent = isAnimated ? "Start Val" : "Constant";
        if (endField) endField.style.display = isAnimated ? "flex" : "none";
        if (durField) durField.style.display = isAnimated ? "flex" : "none";
    }

    private syncDomTrackToTimeline(key: TimelineParameterKey): void {
        const cache = this.getInput(`cache-${key}-curve`);
        if (!cache) return;

        const curve = (cache.value as TimelineCurve) || "none";
        const startValue = parseFloat(this.getInput(`input-${key}-start`)?.value || "0");
        const endValue = parseFloat(this.getInput(`input-${key}-end`)?.value || "0");
        const duration = Math.max(0.1, parseFloat(this.getInput(`input-${key}-dur`)?.value || "4.0"));

        this.timeline.setTrack(key, { curve, startValue, endValue, duration, elapsed: 0 });
    }

    private syncVisibleControlSections(): void {
        const mode = (this.getSelect("asset-mode-select")?.value as AssetMode) || "image";
        const colorStyle = (this.getSelect("text-color-style-select")?.value as TextColorMode) || "koi";

        const showImage = mode === "image" || mode === "composite";
        const showText = mode === "text" || mode === "composite";
        const showGradient = showText && colorStyle === "gradient";

        this.setDisplay("input-container-image", showImage ? "block" : "none");
        this.setDisplay("bg-density-group", showImage ? "block" : "none");
        this.setDisplay("bg-scale-group", showImage ? "block" : "none");
        this.setDisplay("typography-controls-wrapper", showText ? "flex" : "none");
        this.setDisplay("text-gradient-pickers", showGradient ? "flex" : "none");
    }

    private bindControlEvents(): void {
        const scheduleRespawn = () => {
            if (this.debounceTimer !== null) {
                window.clearTimeout(this.debounceTimer);
            }
            this.debounceTimer = window.setTimeout(() => {
                this.debounceTimer = null;
                this.onRespawn();
            }, INPUT_DEBOUNCE_MS);
        };

        this.getSelect("asset-mode-select")?.addEventListener("change", () => {
            this.syncVisibleControlSections();
            this.onRespawn();
        });

        this.getSelect("text-color-style-select")?.addEventListener("change", () => {
            this.syncVisibleControlSections();
            this.onRespawn();
        });

        this.getInput("input-image-url")?.addEventListener("input", scheduleRespawn);
        this.getInput("input-text-string")?.addEventListener("input", scheduleRespawn);
        this.getInput("picker-grad-start")?.addEventListener("input", scheduleRespawn);
        this.getInput("picker-grad-end")?.addEventListener("input", scheduleRespawn);
        this.getInput("check-randomSpawn")?.addEventListener("change", () => this.onReplay());
        this.getInput("check-adaptiveSizing")?.addEventListener("change", () => this.onRespawn());

        for (const slider of SLIDER_BINDINGS) {
            const input = this.getInput(`slide-${slider.id}`);
            const display = document.getElementById(`val-${slider.id}`);
            if (!input) continue;

            input.addEventListener("input", () => {
                if (display) display.textContent = parseFloat(input.value).toFixed(slider.decimals);
            });
            input.addEventListener("change", () => this.onRespawn());
        }
    }

    private bindReplayButtons(): void {
        document.getElementById("btn-replay")?.addEventListener("click", () => this.onReplay());
        document.getElementById("replay-float-btn")?.addEventListener("click", () => this.onReplay());
    }

    private bindShareButton(): void {
        const button = document.getElementById("btn-generate-url") as HTMLButtonElement | null;
        if (!button) return;
        const defaultLabel = button.textContent || "Share Exhibition";

        const showCopiedFeedback = (label: string) => {
            button.textContent = label;
            button.classList.add("copied");
            if (this.shareFeedbackTimer !== null) {
                window.clearTimeout(this.shareFeedbackTimer);
            }
            this.shareFeedbackTimer = window.setTimeout(() => {
                button.textContent = defaultLabel;
                button.classList.remove("copied");
                this.shareFeedbackTimer = null;
            }, SHARE_FEEDBACK_MS);
        };

        button.addEventListener("click", () => {
            const shareLink = this.buildShareUrl();
            if (navigator.clipboard?.writeText) {
                navigator.clipboard
                    .writeText(shareLink)
                    .then(() => showCopiedFeedback("✓ Link Copied!"))
                    .catch(() => {
                        window.prompt("Copy share link:", shareLink);
                    });
                return;
            }
            window.prompt("Copy share link:", shareLink);
        });
    }

    private bindPanelToggle(): void {
        const toggleButton = document.getElementById("toggle-btn");
        const configPanel = document.getElementById("config-view");
        if (!toggleButton || !configPanel) return;

        toggleButton.addEventListener("click", () => {
            const collapsed = configPanel.classList.toggle("collapsed");
            toggleButton.textContent = collapsed ? "▶" : "◀";
        });
    }

    private applyBooleanParam(params: URLSearchParams, token: string, inputId: string): void {
        const raw = params.get(token);
        const input = this.getInput(inputId);
        if (!input || (raw !== "0" && raw !== "1")) return;
        input.checked = raw === "1";
    }

    private getInput(id: string): HTMLInputElement | null {
        return document.getElementById(id) as HTMLInputElement | null;
    }

    private getSelect(id: string): HTMLSelectElement | null {
        return document.getElementById(id) as HTMLSelectElement | null;
    }

    private setDisplay(id: string, value: string): void {
        const element = document.getElementById(id);
        if (element) element.style.display = value;
    }
}
