import { TIMELINE_PARAMETERS } from "./constants";
import type { FishConfig, TimelineCurve, TimelineParameterKey, TrackTimeline } from "./types";

export class TimelineController {
    private tracks: Record<TimelineParameterKey, TrackTimeline>;

    constructor(initialConfig: FishConfig) {
        this.tracks = {} as Record<TimelineParameterKey, TrackTimeline>;
        for (const param of TIMELINE_PARAMETERS) {
            const value = initialConfig[param.key];
            this.tracks[param.key] = {
                curve: "none",
                startValue: value,
                endValue: value,
                duration: 4.0,
                elapsed: 0
            };
        }
    }

    public getTrack(key: TimelineParameterKey): TrackTimeline {
        return this.tracks[key];
    }

    public setTrack(key: TimelineParameterKey, track: TrackTimeline): void {
        this.tracks[key] = track;
    }

    public resetAll(): void {
        for (const param of TIMELINE_PARAMETERS) {
            this.tracks[param.key].elapsed = 0;
        }
    }

    public loadFromUrlParams(params: URLSearchParams): void {
        for (const param of TIMELINE_PARAMETERS) {
            const raw = params.get(param.token);
            if (!raw) continue;

            const parts = raw.split("_");
            if (parts.length === 1) {
                const value = parseFloat(parts[0]);
                if (Number.isNaN(value)) continue;
                this.tracks[param.key] = {
                    curve: "none",
                    startValue: value,
                    endValue: value,
                    duration: 4.0,
                    elapsed: 0
                };
                continue;
            }

            if (parts.length !== 4) continue;
            const startValue = parseFloat(parts[0]);
            const endValue = parseFloat(parts[1]);
            const duration = parseFloat(parts[2]);
            if (Number.isNaN(startValue) || Number.isNaN(endValue) || Number.isNaN(duration)) continue;

            this.tracks[param.key] = {
                curve: this.decodeCurveCode(parts[3]),
                startValue,
                endValue,
                duration: Math.max(0.1, duration),
                elapsed: 0
            };
        }
    }

    public writeToUrlParams(params: URLSearchParams): void {
        const formatCompact = (value: number): string => Number(value.toFixed(3)).toString();

        for (const param of TIMELINE_PARAMETERS) {
            const track = this.tracks[param.key];
            if (track.curve === "none") {
                if (Math.abs(track.startValue - param.defaultValue) < 1e-4) continue;
                params.set(param.token, formatCompact(track.startValue));
                continue;
            }
            const code = this.encodeCurveCode(track.curve);
            params.set(
                param.token,
                `${formatCompact(track.startValue)}_${formatCompact(track.endValue)}_${formatCompact(track.duration)}_${code}`
            );
        }
    }

    public advance(deltaSeconds: number, config: FishConfig): void {
        for (const param of TIMELINE_PARAMETERS) {
            const track = this.tracks[param.key];
            if (track.curve === "none") {
                config[param.key] = track.startValue;
                continue;
            }

            track.elapsed += deltaSeconds;
            const progress = Math.min(1.0, track.elapsed / Math.max(0.001, track.duration));
            const eased = this.evaluateCurve(track.curve, progress);
            config[param.key] = track.startValue + (track.endValue - track.startValue) * eased;
        }
    }

    private evaluateCurve(curve: TimelineCurve, progress: number): number {
        if (curve === "cubic") {
            return progress * progress * (3.0 - 2.0 * progress);
        }
        if (curve === "exponential") {
            return progress >= 1.0 ? 1.0 : 1.0 - Math.pow(2, -10 * progress);
        }
        return progress;
    }

    private decodeCurveCode(code: string): TimelineCurve {
        if (code === "l") return "linear";
        if (code === "c") return "cubic";
        if (code === "e") return "exponential";
        return "none";
    }

    private encodeCurveCode(curve: TimelineCurve): string {
        if (curve === "linear") return "l";
        if (curve === "cubic") return "c";
        if (curve === "exponential") return "e";
        return "none";
    }
}
