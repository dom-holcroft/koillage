import { Application } from "pixi.js";
import {
    BACKGROUND_COLOR_HEX,
    DEFAULT_FISH_CONFIG,
    DEFAULT_VIRTUAL_HEIGHT,
    DEFAULT_VIRTUAL_WIDTH,
    MAX_ZOOM,
    MIN_ZOOM,
    PAN_SPRING_RATE,
    WHEEL_ZOOM_SENSITIVITY
} from "./constants";
import { analyzeScene } from "./imageAnalysis";
import { KoiRenderer } from "./koiRenderer";
import { clamp } from "./math";
import { School } from "./school";
import { TimelineController } from "./timeline";
import type { AnalysisResult, FieldGrid, FishConfig } from "./types";
import { PondUI } from "./ui";

export class Pond {
    private app!: Application;
    private school = new School();
    private renderer!: KoiRenderer;
    private config: FishConfig = { ...DEFAULT_FISH_CONFIG };
    private timeline = new TimelineController(this.config);
    private ui = new PondUI(
        this.timeline,
        () => {
            this.respawnSchool().catch((error) => console.error("Respawn failed:", error));
        },
        () => {
            this.replayAnimation();
        }
    );

    private fieldGrid: FieldGrid | null = null;
    private lastAnalysis: AnalysisResult | null = null;
    private spawnVersion = 0;

    private zoom = 1.0;
    private panX = 0;
    private panY = 0;
    private isDragging = false;
    private lastPointerX = 0;
    private lastPointerY = 0;
    private lastTouchDistance = 0;

    public async init(): Promise<void> {
        this.app = new Application();
        await this.app.init({
            antialias: true,
            resizeTo: window,
            backgroundColor: BACKGROUND_COLOR_HEX
        });
        document.body.appendChild(this.app.canvas);

        this.renderer = new KoiRenderer();
        this.app.stage.addChild(this.renderer.container);

        const urlParams = new URLSearchParams(window.location.search);
        this.timeline.loadFromUrlParams(urlParams);
        this.ui.init(urlParams);

        await this.respawnSchool();
        this.bindViewportInteractions();

        this.app.ticker.add((ticker) => this.tick(ticker.deltaTime));
    }

    public async respawnSchool(): Promise<void> {
        const version = ++this.spawnVersion;
        this.ui.syncAllDomTracksToTimeline();
        const settings = this.ui.readSpawnSettings();

        const analysis = await analyzeScene(settings);
        if (version !== this.spawnVersion) return;

        this.lastAnalysis = analysis;
        this.fieldGrid = analysis.fieldGrid;
        this.timeline.resetAll();
        this.timeline.advance(0, this.config);
        this.school.spawn(
            analysis.seeds,
            this.config,
            analysis.fieldGrid.virtualWidth,
            analysis.fieldGrid.virtualHeight,
            settings.randomSpawn
        );
        this.renderer.sync(this.school);
    }

    public replayAnimation(): void {
        if (!this.lastAnalysis) return;
        this.ui.syncAllDomTracksToTimeline();
        this.timeline.resetAll();
        this.timeline.advance(0, this.config);
        this.ui.updateLiveValues(this.config);

        const settings = this.ui.readSpawnSettings();
        this.school.spawn(
            this.lastAnalysis.seeds,
            this.config,
            this.lastAnalysis.fieldGrid.virtualWidth,
            this.lastAnalysis.fieldGrid.virtualHeight,
            settings.randomSpawn
        );
        this.renderer.sync(this.school);
    }

    private tick(deltaTime: number): void {
        const deltaSeconds = deltaTime / 60.0;
        this.timeline.advance(deltaSeconds, this.config);
        this.ui.updateLiveValues(this.config);

        const virtualWidth = this.fieldGrid?.virtualWidth ?? DEFAULT_VIRTUAL_WIDTH;
        const virtualHeight = this.fieldGrid?.virtualHeight ?? DEFAULT_VIRTUAL_HEIGHT;

        if (!this.isDragging) {
            const spring = Math.min(1.0, PAN_SPRING_RATE * deltaTime);
            this.panX -= this.panX * spring;
            this.panY -= this.panY * spring;
        }

        const fitScale = Math.min(window.innerWidth / virtualWidth, window.innerHeight / virtualHeight);
        const stageScale = fitScale * this.zoom;
        const offsetX = (window.innerWidth - virtualWidth * stageScale) * 0.5 + this.panX;
        const offsetY = (window.innerHeight - virtualHeight * stageScale) * 0.5 + this.panY;

        this.app.stage.scale.set(stageScale);
        this.app.stage.position.set(offsetX, offsetY);

        if (!this.fieldGrid) return;

        this.school.step(deltaTime, this.config, this.fieldGrid);
        this.renderer.sync(this.school);
    }

    private bindViewportInteractions(): void {
        const isControlEvent = (target: EventTarget | null): boolean =>
            target instanceof HTMLElement && Boolean(target.closest("#config-view, #floating-controls"));

        window.addEventListener(
            "wheel",
            (event) => {
                if (isControlEvent(event.target)) return;
                this.zoom = clamp(this.zoom - event.deltaY * WHEEL_ZOOM_SENSITIVITY, MIN_ZOOM, MAX_ZOOM);
            },
            { passive: true }
        );

        window.addEventListener("pointerdown", (event) => {
            if (isControlEvent(event.target)) return;
            this.isDragging = true;
            this.lastPointerX = event.clientX;
            this.lastPointerY = event.clientY;
        });

        window.addEventListener("pointermove", (event) => {
            if (!this.isDragging) return;
            this.panX += event.clientX - this.lastPointerX;
            this.panY += event.clientY - this.lastPointerY;
            this.lastPointerX = event.clientX;
            this.lastPointerY = event.clientY;
        });

        const stopDragging = () => {
            this.isDragging = false;
        };
        window.addEventListener("pointerup", stopDragging);
        window.addEventListener("pointercancel", stopDragging);

        window.addEventListener(
            "touchmove",
            (event) => {
                if (isControlEvent(event.target) || event.touches.length !== 2) return;
                this.isDragging = false;

                const dx = event.touches[0].clientX - event.touches[1].clientX;
                const dy = event.touches[0].clientY - event.touches[1].clientY;
                const distance = Math.hypot(dx, dy);

                if (this.lastTouchDistance > 0) {
                    this.zoom = clamp(this.zoom * (distance / this.lastTouchDistance), MIN_ZOOM, MAX_ZOOM);
                }
                this.lastTouchDistance = distance;
            },
            { passive: true }
        );

        window.addEventListener("touchend", () => {
            this.lastTouchDistance = 0;
        });
    }
}
