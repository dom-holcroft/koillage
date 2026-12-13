import type { ClosedTour } from "./tours";

export type AssetMode = "image" | "text" | "composite";
export type TextColorMode = "koi" | "gradient";
export type TimelineCurve = "none" | "linear" | "cubic" | "exponential";

export type TimelineParameterKey =
    | "mosaicFocus"
    | "swimSpeed"
    | "personalSpace"
    | "schooling"
    | "affinityStrength";

export interface FishConfig {
    mosaicFocus: number;
    swimSpeed: number;
    personalSpace: number;
    schooling: number;
    affinityStrength: number;
    noiseScale: number;
    latencyInterval: number;
}

export interface ParameterDefinition {
    key: TimelineParameterKey;
    token: string;
    label: string;
    defaultValue: number;
    step: number;
    decimals: number;
}

export interface TrackTimeline {
    curve: TimelineCurve;
    startValue: number;
    endValue: number;
    duration: number;
    elapsed: number;
}

export interface SourceOptions {
    mode: AssetMode;
    imageUrl: string;
    textValue: string;
    textColorMode: TextColorMode;
    gradientStart: string;
    gradientEnd: string;
    textSizeMultiplier: number;
}

export interface SpawnSettings extends SourceOptions {
    backgroundCount: number;
    backgroundScale: number;
    foregroundCount: number;
    foregroundScale: number;
    randomSpawn: boolean;
    adaptiveSizing: boolean;
}

export interface FishSeed {
    homeX: number;
    homeY: number;
    bodyColor: [number, number, number];
    finColor: [number, number, number];
    spotCoverage: number;
    scale: number;
    tourIndex: number;
    tourOffset: number;
    tourDirection: number;
    regionId: number;
    isForeground: boolean;
}

export interface RegionField {
    cols: number;
    rows: number;
    labels: Int32Array;
    edt: Float32Array;
    etfX: Float32Array;
    etfY: Float32Array;
    etfCoherency: Float32Array;
}

export interface FieldGrid {
    tours: ClosedTour[];
    virtualWidth: number;
    virtualHeight: number;
    regionField?: RegionField;
}

export interface AnalysisResult {
    seeds: FishSeed[];
    fieldGrid: FieldGrid;
}
