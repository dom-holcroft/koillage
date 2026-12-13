import {
    BufferImageSource,
    Container,
    Geometry,
    GlProgram,
    Mesh,
    Shader,
    State,
    Texture
} from "pixi.js";
import { BODY_UNIT_SCALE } from "./constants";
import { GPU_FLOATS_PER_FISH, GPU_TEXELS_PER_FISH, type School } from "./school";

const PART_PECTORAL = 0;
const PART_VENTRAL = 1;
const PART_CAUDAL = 2;
const PART_BODY = 3;
const PART_DORSAL = 4;

const SNOUT_STEPS = 8;
const BODY_SLICES = 16;
const TAIL_CAP_STEPS = 6;
const CAUDAL_SLICES = 8;
const DORSAL_SLICES = 8;

const SHARED_VERTEX_SHADER = `#version 300 es
precision highp float;

in float aPart;
in vec4 aParam;

out vec2 vUV;
out vec2 vLocalUV;
out float vPart;
out vec3 vBodyColor;
out vec3 vFinColor;
out float vSpotCoverage;
out vec2 vPatternOffset;
out float vScale;

uniform mat3 uProjectionMatrix;
uniform mat3 uWorldTransformMatrix;
uniform sampler2D uFishDataTex;
uniform float uUnitScale;
uniform vec2 uShadowOffset;
uniform float uIsShadowPass;

const float PI = 3.14159265359;
const float BODY_WIDTHS[10] = float[10](68.0, 81.0, 84.0, 83.0, 77.0, 64.0, 51.0, 38.0, 32.0, 19.0);

vec2 fetchJoint(int fishIdx, int jointIdx) {
    vec4 texel = texelFetch(uFishDataTex, ivec2(jointIdx >> 1, fishIdx), 0);
    return (jointIdx & 1) == 0 ? texel.xy : texel.zw;
}

float segAngle(vec2 prevJoint, vec2 currJoint, float fallback) {
    vec2 d = prevJoint - currJoint;
    if (dot(d, d) < 1e-6) return fallback;
    return atan(d.y, d.x);
}

vec2 catmullRom(vec2 p0, vec2 p1, vec2 p2, vec2 p3, float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return 0.5 * (
        (2.0 * p1) +
        (-p0 + p2) * t +
        (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 +
        (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    );
}

vec2 catmullRomTangent(vec2 p0, vec2 p1, vec2 p2, vec2 p3, float t) {
    float t2 = t * t;
    return 0.5 * (
        (-p0 + p2) +
        2.0 * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t +
        3.0 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t2
    );
}

float catmullRomFloat(float v0, float v1, float v2, float v3, float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return 0.5 * (
        (2.0 * v1) +
        (-v0 + v2) * t +
        (2.0 * v0 - 5.0 * v1 + 4.0 * v2 - v3) * t2 +
        (-v0 + 3.0 * v1 - 3.0 * v2 + v3) * t3
    );
}

vec2 cubicBezier(vec2 a, vec2 b, vec2 c, vec2 d, float t) {
    float u = 1.0 - t;
    return u * u * u * a + 3.0 * u * u * t * b + 3.0 * u * t * t * c + t * t * t * d;
}

vec2 rotate2D(vec2 v, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return vec2(v.x * c - v.y * s, v.x * s + v.y * c);
}

void main() {
    int fishIdx = gl_InstanceID;
    int part = int(aPart + 0.5);

    if (uIsShadowPass > 0.5 && part == 4) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }

    vec4 finMeta = texelFetch(uFishDataTex, ivec2(7, fishIdx), 0);
    vec4 animMeta = texelFetch(uFishDataTex, ivec2(8, fishIdx), 0);

    vFinColor = finMeta.rgb;
    vScale = finMeta.a;
    vPatternOffset = animMeta.xy;
    vPart = aPart;
    vLocalUV = vec2(0.0);
    vUV = vec2(0.5);

    if (uIsShadowPass < 0.5 && part == 3) {
        vec4 bodyMeta = texelFetch(uFishDataTex, ivec2(6, fishIdx), 0);
        vBodyColor = bodyMeta.rgb;
        vSpotCoverage = bodyMeta.a;
    } else {
        vBodyColor = finMeta.rgb;
        vSpotCoverage = 0.5;
    }

    float swimPhase = animMeta.z;
    float headAngle = animMeta.w;
    float unit = uUnitScale * vScale;

    vec2 worldPos = vec2(0.0);

    if (part == 0) {
        float side = aParam.z;
        vec4 bendMeta = texelFetch(uFishDataTex, ivec2(9, fishIdx), 0);
        float glideFlare = bendMeta.w;
        float turnBrake = clamp(side * bendMeta.x * 0.42, -0.18, 0.28);
        vec2 j1 = fetchJoint(fishIdx, 1);
        vec2 j2 = fetchJoint(fishIdx, 2);
        vec2 j3 = fetchJoint(fishIdx, 3);
        float a2 = segAngle(j1, j2, headAngle);
        float a3 = segAngle(j2, j3, headAngle);
        float anchorAngle = a3 + side * (PI / 3.0);
        vec2 anchor = j3 + vec2(cos(anchorAngle), sin(anchorAngle)) * (BODY_WIDTHS[3] * 0.78 * unit);
        float sweepAngle = (PI / 3.2) - glideFlare * 0.26 - turnBrake;
        float rowMotion = sin(swimPhase * 0.65) * (0.06 + glideFlare * 0.10);
        float finAngle = a2 - side * sweepAngle + side * rowMotion;
        vec2 localOffset = vec2(aParam.x * 102.0 * unit, aParam.y * 42.0 * unit);
        worldPos = anchor + rotate2D(localOffset, finAngle);
        vLocalUV = aParam.xy;
        vUV = vec2(aParam.x * 0.5 + 0.5, 0.28);
    } else if (part == 1) {
        float side = aParam.z;
        vec4 bendMeta = texelFetch(uFishDataTex, ivec2(9, fishIdx), 0);
        float glideFlare = bendMeta.w;
        vec2 j5 = fetchJoint(fishIdx, 5);
        vec2 j6 = fetchJoint(fishIdx, 6);
        vec2 j7 = fetchJoint(fishIdx, 7);
        float a6 = segAngle(j5, j6, headAngle);
        float a7 = segAngle(j6, j7, headAngle);
        float anchorAngle = a7 + side * (PI * 0.5);
        vec2 anchor = j7 + vec2(cos(anchorAngle), sin(anchorAngle)) * (BODY_WIDTHS[7] * 0.78 * unit);
        float sweepAngle = (PI / 3.4) - glideFlare * 0.16;
        float finAngle = a6 - side * sweepAngle + side * sin(swimPhase * 0.65 - 1.5) * 0.08;
        vec2 localOffset = vec2(aParam.x * 64.0 * unit, aParam.y * 23.0 * unit);
        worldPos = anchor + rotate2D(localOffset, finAngle);
        vLocalUV = aParam.xy;
        vUV = vec2(aParam.x * 0.5 + 0.5, 0.68);
    } else if (part == 2) {
        vec4 bendMeta = texelFetch(uFishDataTex, ivec2(9, fishIdx), 0);
        float headToTail = bendMeta.z;
        float tailEnergy = 1.0 - bendMeta.w;
        float t = aParam.x;
        float side = aParam.y;
        float segF = t * 3.0;
        int seg = min(2, int(floor(segF)));
        float frac = segF - float(seg);
        int j1 = 8 + seg;
        int j0 = max(7, j1 - 1);
        int j2 = min(11, j1 + 1);
        int j3 = min(11, j1 + 2);

        vec2 p0 = fetchJoint(fishIdx, j0);
        vec2 p1 = fetchJoint(fishIdx, j1);
        vec2 p2 = fetchJoint(fishIdx, j2);
        vec2 p3 = fetchJoint(fishIdx, j3);

        vec2 center = catmullRom(p0, p1, p2, p3, frac);
        vec2 tangent = catmullRomTangent(p0, p1, p2, p3, frac);
        vec2 dir = dot(tangent, tangent) > 1e-6 ? normalize(tangent) : vec2(cos(headAngle), sin(headAngle));
        vec2 normal = vec2(-dir.y, dir.x);

        float tailExtend = t * t * 34.0 * unit;
        center -= dir * tailExtend;

        float silkRipple = sin(swimPhase - 2.4 - t * 1.6) * (6.0 + 14.0 * tailEnergy) * t * t * unit;
        float uTail = t * 3.0;
        float baseFlare = (20.0 * sin(t * PI) + 34.0 * t * t) * unit;
        float whipOffset = 2.0 * headToTail * uTail * uTail * unit;
        float topOffset = clamp(headToTail * 8.0, -18.0, 18.0) * unit;
        float width = side < 0.0 ? (-baseFlare - whipOffset) : (baseFlare + topOffset);

        worldPos = center + normal * (width + silkRipple);
        vUV = vec2(side * 0.5 + 0.5, t);
        vLocalUV = vec2(side, t);
    } else if (part == 3) {
        float mode = aParam.z;
        if (mode > 1.5) {
            float capFrac = aParam.y;
            vec2 j8 = fetchJoint(fishIdx, 8);
            vec2 j9 = fetchJoint(fishIdx, 9);
            float a9 = segAngle(j8, j9, headAngle);
            float capAngle = a9 + PI + capFrac * (PI * 0.52);
            float r = BODY_WIDTHS[9] * unit;
            vec2 offset = mode > 2.5 ? vec2(0.0) : vec2(cos(capAngle), sin(capAngle)) * r;
            worldPos = j9 + offset;
            vUV = vec2(0.5 - capFrac * 0.5, 1.0);
            vLocalUV = vec2(mode > 2.5 ? 0.0 : 1.0, 1.0);
        } else if (mode > 0.5) {
            float capFrac = aParam.y;
            vec2 j0 = fetchJoint(fishIdx, 0);
            vec2 j1 = fetchJoint(fishIdx, 1);
            float snoutAngle = segAngle(j0, j1, headAngle);
            float capAngle = snoutAngle + capFrac * (PI * 0.52);
            float snoutExtend = 6.0 * max(0.0, cos(capFrac * PI * 0.5));
            float r = (BODY_WIDTHS[0] + snoutExtend) * unit;
            vec2 offset = aParam.w > 0.5 ? vec2(0.0) : vec2(cos(capAngle), sin(capAngle)) * r;
            worldPos = j0 + offset;
            vUV = vec2(0.5 + capFrac * 0.5, 0.02 * (1.0 - abs(capFrac)));
            vLocalUV = vec2(aParam.w > 0.5 ? 0.0 : 1.0, 0.0);
        } else {
            float t = aParam.x;
            float side = aParam.y;
            float segF = t * 9.0;
            int seg = min(8, int(floor(segF)));
            float frac = segF - float(seg);
            int i0 = max(0, seg - 1);
            int i1 = seg;
            int i2 = min(9, seg + 1);
            int i3 = min(9, seg + 2);

            vec2 p0 = fetchJoint(fishIdx, i0);
            vec2 p1 = fetchJoint(fishIdx, i1);
            vec2 p2 = fetchJoint(fishIdx, i2);
            vec2 p3 = fetchJoint(fishIdx, i3);

            vec2 center = catmullRom(p0, p1, p2, p3, frac);
            vec2 tangent = catmullRomTangent(p0, p1, p2, p3, frac);
            vec2 dir = dot(tangent, tangent) > 1e-6 ? normalize(tangent) : vec2(cos(headAngle), sin(headAngle));
            vec2 normal = vec2(-dir.y, dir.x);
            float bodyWidth = max(6.0, catmullRomFloat(BODY_WIDTHS[i0], BODY_WIDTHS[i1], BODY_WIDTHS[i2], BODY_WIDTHS[i3], frac)) * unit;

            worldPos = center + normal * (side * bodyWidth);
            vUV = vec2(side * 0.5 + 0.5, t);
            vLocalUV = vec2(side, t);
        }
    } else if (part == 4) {
        vec4 bendMeta = texelFetch(uFishDataTex, ivec2(9, fishIdx), 0);
        float t = aParam.x;
        float isCrest = aParam.y;
        vec2 j4 = fetchJoint(fishIdx, 4);
        vec2 j5 = fetchJoint(fishIdx, 5);
        vec2 j6 = fetchJoint(fishIdx, 6);
        vec2 j7 = fetchJoint(fishIdx, 7);
        if (isCrest < 0.5) {
            worldPos = cubicBezier(j4, j5, j6, j7, t);
        } else {
            float a5 = segAngle(j4, j5, headAngle);
            float a6 = segAngle(j5, j6, headAngle);
            vec2 perp5 = vec2(cos(a5 + PI * 0.5), sin(a5 + PI * 0.5));
            vec2 perp6 = vec2(cos(a6 + PI * 0.5), sin(a6 + PI * 0.5));
            float sway1 = (bendMeta.x * 24.0 + sin(swimPhase - 2.0) * 4.0) * unit;
            float sway2 = (bendMeta.y * 24.0 + sin(swimPhase - 2.4) * 4.0) * unit;
            worldPos = cubicBezier(j4, j5 + perp5 * sway1, j6 + perp6 * sway2, j7, t);
        }
        vUV = vec2(isCrest, 0.35 + t * 0.35);
        vLocalUV = vec2(isCrest, t);
    }

    if (uIsShadowPass > 0.5) {
        worldPos += uShadowOffset * vScale;
    }

    vec3 projected = uProjectionMatrix * uWorldTransformMatrix * vec3(worldPos, 1.0);
    gl_Position = vec4(projected.xy, 0.0, 1.0);
}
`;

const KOI_FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 vUV;
in vec2 vLocalUV;
in float vPart;
in vec3 vBodyColor;
in vec3 vFinColor;
in float vSpotCoverage;
in vec2 vPatternOffset;
in float vScale;

out vec4 fragColor;

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float valueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
        mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

float koiPattern(vec2 uv, vec2 offset) {
    vec2 p = uv * vec2(3.2, 6.4) + offset;
    float n1 = valueNoise(p);
    float n2 = valueNoise(p * 2.1 + vec2(17.3, 9.2));
    return n1 * 0.72 + n2 * 0.28;
}

void main() {
    int part = int(vPart + 0.5);
    float outlineStrength = clamp(vScale * 1.6, 0.18, 0.7);

    if (part == 3) {
        float patternVal = koiPattern(vUV, vPatternOffset);
        float spotMask = smoothstep(vSpotCoverage - 0.06, vSpotCoverage + 0.06, patternVal);
        vec3 koiColor = mix(vBodyColor, vFinColor, spotMask);
        float radial = abs(vLocalUV.x);
        float aa = max(fwidth(radial), 0.015);
        float ridgeLight = (1.0 - radial * radial) * 0.12;
        float rim = smoothstep(0.88 - aa, 1.0, radial);
        vec3 litColor = clamp(koiColor + ridgeLight, 0.0, 1.0);
        vec3 col = mix(litColor, koiColor * 0.62, rim * outlineStrength);
        fragColor = vec4(col, 1.0);
        return;
    }

    vec3 finOutline = vFinColor * 0.62;

    if (part == 0 || part == 1) {
        float dist = length(vLocalUV);
        float aa = max(fwidth(dist), 0.02);
        float shapeAlpha = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, dist);
        if (shapeAlpha <= 0.001) discard;

        float rim = smoothstep(0.82 - aa, 0.96, dist);
        vec3 finTint = mix(vFinColor, vec3(1.0), 0.16);
        float rays = sin(atan(vLocalUV.y, vLocalUV.x) * 14.0) * 0.04;
        vec3 col = mix(finTint + rays, finOutline, rim * outlineStrength);
        float alpha = shapeAlpha * mix(0.86, 0.62, dist);
        fragColor = vec4(col * alpha, alpha);
        return;
    }

    if (part == 2) {
        float edge = 1.0 - abs(vLocalUV.x);
        float aa = max(fwidth(edge), 0.02);
        float tipFade = 1.0 - smoothstep(0.75, 1.0, vLocalUV.y);
        float rim = smoothstep(0.14 + aa, 0.0, edge);
        vec3 finTint = mix(vFinColor, vec3(1.0), 0.18 + vLocalUV.y * 0.12);
        vec3 col = mix(finTint, finOutline, rim * outlineStrength);
        float alpha = mix(0.55, 0.88, tipFade);
        fragColor = vec4(col * alpha, alpha);
        return;
    }

    if (part == 4) {
        float edge = 1.0 - vLocalUV.x;
        float aa = max(fwidth(edge), 0.02);
        float rim = smoothstep(0.16 + aa, 0.0, edge);
        vec3 dorsalTint = mix(vFinColor, vec3(1.0), 0.24);
        vec3 col = mix(dorsalTint, finOutline, rim * outlineStrength);
        float alpha = 0.82;
        fragColor = vec4(col * alpha, alpha);
        return;
    }

    discard;
}
`;

const SHADOW_FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 vLocalUV;
in float vPart;
out vec4 fragColor;

void main() {
    int part = int(vPart + 0.5);
    float alpha = 0.24;

    if (part == 0 || part == 1) {
        float dist = length(vLocalUV);
        float aa = max(fwidth(dist), 0.03);
        float shape = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, dist);
        if (shape <= 0.001) discard;
        alpha *= shape * 0.7;
    } else if (part == 2) {
        alpha *= 0.65;
    }

    fragColor = vec4(0.0, 0.0, 0.0, alpha);
}
`;

const KOI_PROGRAM = new GlProgram({
    vertex: SHARED_VERTEX_SHADER,
    fragment: KOI_FRAGMENT_SHADER
});

const SHADOW_PROGRAM = new GlProgram({
    vertex: SHARED_VERTEX_SHADER,
    fragment: SHADOW_FRAGMENT_SHADER
});

function buildKoiTemplateGeometry(): Geometry {
    const parts: number[] = [];
    const params: number[] = [];
    const indices: number[] = [];

    const pushVertex = (part: number, p0: number, p1: number, p2: number, p3: number): number => {
        const index = parts.length;
        parts.push(part);
        params.push(p0, p1, p2, p3);
        return index;
    };

    const pushQuad = (part: number, side: number): void => {
        const v0 = pushVertex(part, -1, -1, side, 0);
        const v1 = pushVertex(part, 1, -1, side, 0);
        const v2 = pushVertex(part, 1, 1, side, 0);
        const v3 = pushVertex(part, -1, 1, side, 0);
        indices.push(v0, v1, v2, v0, v2, v3);
    };

    pushQuad(PART_PECTORAL, -1);
    pushQuad(PART_PECTORAL, 1);
    pushQuad(PART_VENTRAL, -1);
    pushQuad(PART_VENTRAL, 1);

    const caudalStart = parts.length;
    for (let i = 0; i <= CAUDAL_SLICES; i++) {
        const t = i / CAUDAL_SLICES;
        pushVertex(PART_CAUDAL, t, -1, 0, 0);
        pushVertex(PART_CAUDAL, t, 1, 0, 0);
    }
    for (let i = 0; i < CAUDAL_SLICES; i++) {
        const cL = caudalStart + i * 2;
        indices.push(cL, cL + 1, cL + 2, cL + 1, cL + 3, cL + 2);
    }

    const snoutCenter = pushVertex(PART_BODY, 0, 0, 1, 1);
    const snoutRimStart = parts.length;
    for (let i = 0; i <= SNOUT_STEPS; i++) {
        pushVertex(PART_BODY, 0, -1 + (2 * i) / SNOUT_STEPS, 1, 0);
    }
    for (let i = 0; i < SNOUT_STEPS; i++) {
        indices.push(snoutCenter, snoutRimStart + i, snoutRimStart + i + 1);
    }

    const bodyStart = parts.length;
    for (let i = 0; i <= BODY_SLICES; i++) {
        const t = i / BODY_SLICES;
        pushVertex(PART_BODY, t, -1, 0, 0);
        pushVertex(PART_BODY, t, 1, 0, 0);
    }
    for (let i = 0; i < BODY_SLICES; i++) {
        const cL = bodyStart + i * 2;
        indices.push(cL, cL + 1, cL + 2, cL + 1, cL + 3, cL + 2);
    }

    const tailCapCenter = pushVertex(PART_BODY, 1, 0, 3, 0);
    const tailCapStart = parts.length;
    for (let i = 0; i <= TAIL_CAP_STEPS; i++) {
        pushVertex(PART_BODY, 1, -1 + (2 * i) / TAIL_CAP_STEPS, 2, 0);
    }
    for (let i = 0; i < TAIL_CAP_STEPS; i++) {
        indices.push(tailCapCenter, tailCapStart + i, tailCapStart + i + 1);
    }

    const dorsalStart = parts.length;
    for (let i = 0; i <= DORSAL_SLICES; i++) {
        const t = i / DORSAL_SLICES;
        pushVertex(PART_DORSAL, t, 0, 0, 0);
        pushVertex(PART_DORSAL, t, 1, 0, 0);
    }
    for (let i = 0; i < DORSAL_SLICES; i++) {
        const c0 = dorsalStart + i * 2;
        indices.push(c0, c0 + 1, c0 + 2, c0 + 1, c0 + 3, c0 + 2);
    }

    return new Geometry({
        attributes: {
            aPart: { buffer: new Float32Array(parts), format: "float32" },
            aParam: { buffer: new Float32Array(params), format: "float32x4" }
        },
        indexBuffer: new Uint16Array(indices),
        instanceCount: 1
    });
}

export class KoiRenderer {
    public readonly container = new Container();

    private geometry: Geometry;
    private shadowMesh: Mesh<Geometry, Shader>;
    private koiMesh: Mesh<Geometry, Shader>;

    private gpuBuffer = new Float32Array(GPU_FLOATS_PER_FISH);
    private dataSource: BufferImageSource;
    private dataTexture: Texture;
    private capacity = 1;

    constructor() {
        this.geometry = buildKoiTemplateGeometry();

        this.dataSource = this.createDataSource(this.gpuBuffer, 1);
        this.dataTexture = new Texture({ source: this.dataSource });

        const blendState = State.for2d();

        const shadowShader = new Shader({
            glProgram: SHADOW_PROGRAM,
            resources: {
                uFishDataTex: this.dataTexture.source,
                koiUniforms: {
                    uUnitScale: { value: BODY_UNIT_SCALE, type: "f32" },
                    uShadowOffset: { value: [6.0, 10.0], type: "vec2<f32>" },
                    uIsShadowPass: { value: 1.0, type: "f32" }
                }
            }
        });

        const koiShader = new Shader({
            glProgram: KOI_PROGRAM,
            resources: {
                uFishDataTex: this.dataTexture.source,
                koiUniforms: {
                    uUnitScale: { value: BODY_UNIT_SCALE, type: "f32" },
                    uShadowOffset: { value: [0.0, 0.0], type: "vec2<f32>" },
                    uIsShadowPass: { value: 0.0, type: "f32" }
                }
            }
        });

        this.shadowMesh = new Mesh({ geometry: this.geometry, shader: shadowShader, state: blendState });
        this.koiMesh = new Mesh({ geometry: this.geometry, shader: koiShader, state: blendState });

        this.container.addChild(this.shadowMesh);
        this.container.addChild(this.koiMesh);
    }

    public sync(school: School): void {
        const count = school.count;
        if (count === 0) {
            this.container.visible = false;
            return;
        }

        this.container.visible = true;
        if (count > this.capacity) {
            this.resizeCapacity(count);
        }

        school.packGpuData(this.gpuBuffer);
        this.geometry.instanceCount = count;
        this.dataSource.update();
    }

    private resizeCapacity(minCount: number): void {
        const nextCapacity = Math.max(minCount, this.capacity * 2);
        this.capacity = nextCapacity;
        this.gpuBuffer = new Float32Array(nextCapacity * GPU_FLOATS_PER_FISH);

        const oldTexture = this.dataTexture;
        const oldSource = this.dataSource;

        this.dataSource = this.createDataSource(this.gpuBuffer, nextCapacity);
        this.dataTexture = new Texture({ source: this.dataSource });

        this.shadowMesh.shader!.resources.uFishDataTex = this.dataTexture.source;
        this.koiMesh.shader!.resources.uFishDataTex = this.dataTexture.source;

        oldTexture.destroy(false);
        oldSource.destroy();
    }

    private createDataSource(buffer: Float32Array, rows: number): BufferImageSource {
        return new BufferImageSource({
            resource: buffer,
            width: GPU_TEXELS_PER_FISH,
            height: rows,
            format: "rgba32float",
            scaleMode: "nearest",
            mipmapFilter: "nearest",
            autoGenerateMipmaps: false,
            alphaMode: "no-premultiply-alpha"
        });
    }
}
