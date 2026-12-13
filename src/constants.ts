import type { FishConfig, ParameterDefinition } from "./types";

export const BACKGROUND_COLOR_HEX = 0x0b131a;

export const DEFAULT_VIRTUAL_WIDTH = 1920;
export const DEFAULT_VIRTUAL_HEIGHT = 1080;
export const MAX_IMAGE_RESOLUTION = 2000;
export const FIELD_GRID_RESOLUTION = 128;
export const TEXT_SDF_RESOLUTION = 256;
export const COLOR_MIP_BLUR_PASSES = 2;

export const DETAIL_SCALE_LARGE_MULTIPLIER = 1.48;
export const DETAIL_SCALE_SMALL_MULTIPLIER = 0.44;

export const DEFAULT_IMAGE_URL =
    "https://upload.wikimedia.org/wikipedia/commons/6/66/VanGogh-starry_night_ballance1.jpg";

export const SPINE_JOINT_COUNT = 12;
export const BASE_JOINT_SPACING = 12;
export const BODY_UNIT_SCALE = BASE_JOINT_SPACING / 64;

export const SPINE_MAX_ANGLE_MIN = 0.08;
export const SPINE_MAX_ANGLE_MAX = 0.24;
export const ANGULAR_DAMPING = 0.055;
export const TURN_ANGULAR_DAMPING = 0.095;
export const MAX_ANGULAR_SPEED = 0.028;
export const COAST_DRAG = 0.0062;

export const BASE_MAX_SPEED = 2.15;
export const BASE_MIN_SPEED = 0.65;
export const BASE_MAX_FORCE = 0.072;

export const CARP_TAIL_BEAT_RAD_PER_FRAME = 0.16;
export const SWIM_WAVE_SPATIAL_STEP = 0.48;
export const SWIM_BURST_AMPLITUDE = 0.095;
export const BURST_DURATION_MIN_FRAMES = 24;
export const BURST_DURATION_MAX_FRAMES = 38;
export const COAST_DURATION_MIN_FRAMES = 135;
export const COAST_DURATION_MAX_FRAMES = 260;

export const MIN_ZOOM = 0.4;
export const MAX_ZOOM = 4.0;
export const WHEEL_ZOOM_SENSITIVITY = 0.0008;
export const PAN_SPRING_RATE = 0.08;

export const BOUNDARY_PADDING_BASE = 48;
export const INPUT_DEBOUNCE_MS = 220;

export const DEFAULT_BACKGROUND_COUNT = 2400;
export const DEFAULT_BACKGROUND_SCALE = 0.56;
export const DEFAULT_FOREGROUND_COUNT = 350;
export const DEFAULT_FOREGROUND_SCALE = 0.38;
export const DEFAULT_TEXT_SIZE_MULTIPLIER = 1.0;
export const DEFAULT_GRADIENT_START = "#ff7700";
export const DEFAULT_GRADIENT_END = "#00bfff";

export const DEFAULT_FISH_CONFIG: FishConfig = {
    mosaicFocus: 90.0,
    swimSpeed: 1.0,
    personalSpace: 52.0,
    schooling: 55.0,
    affinityStrength: 70.0,
    noiseScale: 0.035,
    latencyInterval: 3
};

export const TIMELINE_PARAMETERS: readonly ParameterDefinition[] = [
    { key: "mosaicFocus", token: "k", label: "Mosaic Focus", defaultValue: 90.0, step: 1.0, decimals: 0 },
    { key: "swimSpeed", token: "s", label: "Swim Speed", defaultValue: 1.0, step: 0.1, decimals: 2 },
    { key: "personalSpace", token: "p", label: "Personal Space", defaultValue: 52.0, step: 2.0, decimals: 0 },
    { key: "schooling", token: "a", label: "Schooling", defaultValue: 55.0, step: 5.0, decimals: 0 },
    { key: "affinityStrength", token: "y", label: "Color Affinity", defaultValue: 70.0, step: 5.0, decimals: 0 }
];
