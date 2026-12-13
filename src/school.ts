import {
    ANGULAR_DAMPING,
    BASE_JOINT_SPACING,
    BASE_MAX_FORCE,
    BASE_MAX_SPEED,
    BASE_MIN_SPEED,
    BOUNDARY_PADDING_BASE,
    BURST_DURATION_MAX_FRAMES,
    BURST_DURATION_MIN_FRAMES,
    CARP_TAIL_BEAT_RAD_PER_FRAME,
    COAST_DRAG,
    COAST_DURATION_MAX_FRAMES,
    COAST_DURATION_MIN_FRAMES,
    MAX_ANGULAR_SPEED,
    SPINE_JOINT_COUNT,
    SPINE_MAX_ANGLE_MAX,
    SPINE_MAX_ANGLE_MIN,
    SWIM_BURST_AMPLITUDE,
    SWIM_WAVE_SPATIAL_STEP,
    TURN_ANGULAR_DAMPING
} from "./constants";
import { clamp, wrapAngle } from "./math";
import { SpatialHash } from "./spatialHash";
import { sampleClosedTour } from "./tours";
import type { FieldGrid, FishConfig, FishSeed, RegionField } from "./types";

export const GPU_TEXELS_PER_FISH = 10;
export const GPU_FLOATS_PER_FISH = GPU_TEXELS_PER_FISH * 4;

const MIN_SPEED_MULTIPLIER = 0.15;
const INV_MAX_RGB_DIST_SQ = 1.0 / 3.0;
const MAX_NEIGHBORS_CHECKED = 14;
const CELL_SUBSAMPLE_THRESHOLD = 16;
const CELL_NEIGHBOR_DX = [0, 1, -1, 0, 0, 1, -1, 1, -1] as const;
const CELL_NEIGHBOR_DY = [0, 0, 0, 1, -1, 1, 1, -1, -1] as const;

const COS_WAVE_STEP = Math.cos(SWIM_WAVE_SPATIAL_STEP);
const SIN_WAVE_STEP = Math.sin(SWIM_WAVE_SPATIAL_STEP);
const REAR_WAVE_START_JOINT = 4;
const STEER_FORCE_SCALE = 4.2;
const STEER_SMOOTH_RATE = 0.18;
const FAR_CATCHUP_MIN_PX = 95;
const FAR_CATCHUP_SCALE_PX = 160;
const CATCHUP_MIN_HEADING_ALIGN = 0.4;

/**
 * Simulates schooling koi physics, contour following, burst-and-coast gait, and spine IK.
 */
export class School {
    public count = 0;

    private maxScale = 1.0;
    private jointX = new Float32Array(0);
    private jointY = new Float32Array(0);
    private headAngles = new Float32Array(0);
    private mid1Angles = new Float32Array(0);
    private mid2Angles = new Float32Array(0);
    private tailAngles = new Float32Array(0);
    private cosMaxAngles = new Float32Array(SPINE_JOINT_COUNT);
    private sinMaxAngles = new Float32Array(SPINE_JOINT_COUNT);
    private rearWaveWeight = new Float32Array(SPINE_JOINT_COUNT);

    private velocityX = new Float32Array(0);
    private velocityY = new Float32Array(0);
    private speeds = new Float32Array(0);
    private angularVelocity = new Float32Array(0);
    private desiredDirX = new Float32Array(0);
    private desiredDirY = new Float32Array(0);

    private tourIndex = new Int32Array(0);
    private tourOffset = new Float32Array(0);
    private tourSegment = new Int32Array(0);
    private tourDirection = new Int8Array(0);
    private regionId = new Int32Array(0);
    private homeX = new Float32Array(0);
    private homeY = new Float32Array(0);
    private laneOffset = new Float32Array(0);
    private weavePhase = new Float32Array(0);
    private catchupBoost = new Float32Array(0);

    private bodyColorR = new Float32Array(0);
    private bodyColorG = new Float32Array(0);
    private bodyColorB = new Float32Array(0);
    private finColorR = new Float32Array(0);
    private finColorG = new Float32Array(0);
    private finColorB = new Float32Array(0);
    private spotCoverage = new Float32Array(0);

    private scales = new Float32Array(0);
    private isForeground = new Uint8Array(0);
    private patternOffsetX = new Float32Array(0);
    private patternOffsetY = new Float32Array(0);
    private swimPhase = new Float32Array(0);
    private tailEnergy = new Float32Array(0);
    private burstRemaining = new Float32Array(0);
    private burstDuration = new Float32Array(0);
    private burstIntensity = new Float32Array(0);
    private coastRemaining = new Float32Array(0);

    private latencyCounter = new Int32Array(0);
    private latencyInterval = new Int32Array(0);
    private cachedGroupForceX = new Float32Array(0);
    private cachedGroupForceY = new Float32Array(0);

    private spatialHash = new SpatialHash();
    private samplePoint: [number, number] = [0, 0];
    private sampleNormal: [number, number] = [0, 1];
    private steerScratch: [number, number] = [0, 0];
    private accX = 0;
    private accY = 0;

    constructor() {
        for (let i = 0; i < SPINE_JOINT_COUNT; i++) {
            const t = i / (SPINE_JOINT_COUNT - 1);
            const maxAngle = SPINE_MAX_ANGLE_MIN + t * (SPINE_MAX_ANGLE_MAX - SPINE_MAX_ANGLE_MIN);
            this.cosMaxAngles[i] = Math.cos(maxAngle);
            this.sinMaxAngles[i] = Math.sin(maxAngle);
            if (i > REAR_WAVE_START_JOINT) {
                const rearT = (i - REAR_WAVE_START_JOINT) / (SPINE_JOINT_COUNT - 1 - REAR_WAVE_START_JOINT);
                this.rearWaveWeight[i] = rearT * rearT;
            }
        }
    }

    public spawn(
        seeds: FishSeed[],
        config: FishConfig,
        virtualWidth: number,
        virtualHeight: number,
        randomSpawn: boolean
    ): void {
        const count = seeds.length;
        this.count = count;
        this.maxScale = 0.2;
        this.allocateStateArrays(count);

        const speedMult = Math.max(MIN_SPEED_MULTIPLIER, config.swimSpeed);
        const minSpeed = BASE_MIN_SPEED * speedMult;
        const maxSpeed = BASE_MAX_SPEED * speedMult;

        for (let i = 0; i < count; i++) {
            this.initFish(i, seeds[i], minSpeed, maxSpeed, config.latencyInterval, virtualWidth, virtualHeight, randomSpawn);
        }
    }

    public step(deltaTime: number, config: FishConfig, fieldGrid: FieldGrid): void {
        if (this.count === 0) return;

        const maxVisualRange = Math.max(36, config.personalSpace * 2.1 * (0.35 + 0.65 * this.maxScale));
        const cellSize = Math.max(32, maxVisualRange);
        this.spatialHash.rebuild(
            this.jointX,
            this.jointY,
            SPINE_JOINT_COUNT,
            this.count,
            cellSize,
            fieldGrid.virtualWidth,
            fieldGrid.virtualHeight
        );

        for (let i = 0; i < this.count; i++) {
            this.accumulateForces(i, deltaTime, config, fieldGrid);
            this.integrateAndResolveSpine(i, deltaTime, config);
        }
    }

    /**
     * Packs spine joints, colors, animation phase, and bend angles into the GPU texture layout.
     */
    public packGpuData(target: Float32Array): void {
        for (let i = 0; i < this.count; i++) {
            const outOffset = i * GPU_FLOATS_PER_FISH;
            const baseJoint = i * SPINE_JOINT_COUNT;

            for (let j = 0; j < SPINE_JOINT_COUNT; j++) {
                target[outOffset + j * 2] = this.jointX[baseJoint + j];
                target[outOffset + j * 2 + 1] = this.jointY[baseJoint + j];
            }

            const a0 = this.headAngles[i];
            const a6 = this.mid1Angles[i];
            const a7 = this.mid2Angles[i];
            const a11 = this.tailAngles[i];

            const headToMid1 = wrapAngle(a0 - a6);
            const headToMid2 = wrapAngle(a0 - a7);
            const headToTail = headToMid1 + wrapAngle(a6 - a11);

            target[outOffset + 24] = this.bodyColorR[i];
            target[outOffset + 25] = this.bodyColorG[i];
            target[outOffset + 26] = this.bodyColorB[i];
            target[outOffset + 27] = this.spotCoverage[i];

            target[outOffset + 28] = this.finColorR[i];
            target[outOffset + 29] = this.finColorG[i];
            target[outOffset + 30] = this.finColorB[i];
            target[outOffset + 31] = this.scales[i];

            target[outOffset + 32] = this.patternOffsetX[i];
            target[outOffset + 33] = this.patternOffsetY[i];
            target[outOffset + 34] = this.swimPhase[i];
            target[outOffset + 35] = a0;

            target[outOffset + 36] = headToMid1;
            target[outOffset + 37] = headToMid2;
            target[outOffset + 38] = headToTail;
            target[outOffset + 39] = clamp(1.0 - this.tailEnergy[i], 0, 1);
        }
    }

    private allocateStateArrays(count: number): void {
        this.jointX = new Float32Array(count * SPINE_JOINT_COUNT);
        this.jointY = new Float32Array(count * SPINE_JOINT_COUNT);
        this.headAngles = new Float32Array(count);
        this.mid1Angles = new Float32Array(count);
        this.mid2Angles = new Float32Array(count);
        this.tailAngles = new Float32Array(count);

        this.velocityX = new Float32Array(count);
        this.velocityY = new Float32Array(count);
        this.speeds = new Float32Array(count);
        this.angularVelocity = new Float32Array(count);
        this.desiredDirX = new Float32Array(count);
        this.desiredDirY = new Float32Array(count);

        this.tourIndex = new Int32Array(count);
        this.tourOffset = new Float32Array(count);
        this.tourSegment = new Int32Array(count).fill(-1);
        this.tourDirection = new Int8Array(count);
        this.regionId = new Int32Array(count);
        this.homeX = new Float32Array(count);
        this.homeY = new Float32Array(count);
        this.laneOffset = new Float32Array(count);
        this.weavePhase = new Float32Array(count);
        this.catchupBoost = new Float32Array(count);

        this.bodyColorR = new Float32Array(count);
        this.bodyColorG = new Float32Array(count);
        this.bodyColorB = new Float32Array(count);
        this.finColorR = new Float32Array(count);
        this.finColorG = new Float32Array(count);
        this.finColorB = new Float32Array(count);
        this.spotCoverage = new Float32Array(count);

        this.scales = new Float32Array(count);
        this.isForeground = new Uint8Array(count);
        this.patternOffsetX = new Float32Array(count);
        this.patternOffsetY = new Float32Array(count);
        this.swimPhase = new Float32Array(count);
        this.tailEnergy = new Float32Array(count);
        this.burstRemaining = new Float32Array(count);
        this.burstDuration = new Float32Array(count);
        this.burstIntensity = new Float32Array(count);
        this.coastRemaining = new Float32Array(count);

        this.latencyCounter = new Int32Array(count);
        this.latencyInterval = new Int32Array(count);
        this.cachedGroupForceX = new Float32Array(count);
        this.cachedGroupForceY = new Float32Array(count);
        this.spatialHash.resizeForFishCount(count);
    }

    private initFish(
        i: number,
        seed: FishSeed,
        minSpeed: number,
        maxSpeed: number,
        maxLatencyInterval: number,
        virtualWidth: number,
        virtualHeight: number,
        randomSpawn: boolean
    ): void {
        const patternSeedRange = 500;
        const initialTailEnergy = 0.12;

        if (seed.scale > this.maxScale) this.maxScale = seed.scale;

        const startX = randomSpawn ? Math.random() * virtualWidth : seed.homeX;
        const startY = randomSpawn ? Math.random() * virtualHeight : seed.homeY;
        const heading = Math.random() * Math.PI * 2;
        const initialSpeed = (minSpeed + Math.random() * (maxSpeed - minSpeed)) * seed.scale;
        const spacing = BASE_JOINT_SPACING * seed.scale;

        this.tourIndex[i] = seed.tourIndex;
        this.tourOffset[i] = seed.tourOffset;
        this.tourDirection[i] = seed.tourDirection;
        this.regionId[i] = seed.regionId;
        this.homeX[i] = seed.homeX;
        this.homeY[i] = seed.homeY;
        this.laneOffset[i] = (Math.random() - 0.5) * 2.0;
        this.weavePhase[i] = Math.random() * Math.PI * 2;
        this.catchupBoost[i] = 1.0;

        this.speeds[i] = initialSpeed;
        this.angularVelocity[i] = 0;
        this.velocityX[i] = Math.cos(heading) * initialSpeed;
        this.velocityY[i] = Math.sin(heading) * initialSpeed;

        this.bodyColorR[i] = seed.bodyColor[0];
        this.bodyColorG[i] = seed.bodyColor[1];
        this.bodyColorB[i] = seed.bodyColor[2];
        this.finColorR[i] = seed.finColor[0];
        this.finColorG[i] = seed.finColor[1];
        this.finColorB[i] = seed.finColor[2];
        this.spotCoverage[i] = seed.spotCoverage;

        this.scales[i] = seed.scale;
        this.isForeground[i] = seed.isForeground ? 1 : 0;
        this.patternOffsetX[i] = Math.random() * patternSeedRange;
        this.patternOffsetY[i] = Math.random() * patternSeedRange;
        this.swimPhase[i] = Math.random() * Math.PI * 2;
        this.tailEnergy[i] = initialTailEnergy;
        this.burstRemaining[i] = 0;
        this.burstDuration[i] = BURST_DURATION_MIN_FRAMES;
        this.burstIntensity[i] = 0;
        this.coastRemaining[i] = Math.random() * COAST_DURATION_MAX_FRAMES;

        this.latencyInterval[i] = Math.floor(Math.random() * maxLatencyInterval) + 1;
        this.latencyCounter[i] = Math.floor(Math.random() * this.latencyInterval[i]);

        const baseJoint = i * SPINE_JOINT_COUNT;
        const cosH = Math.cos(heading);
        const sinH = Math.sin(heading);
        this.headAngles[i] = heading;
        this.mid1Angles[i] = heading;
        this.mid2Angles[i] = heading;
        this.tailAngles[i] = heading;
        for (let j = 0; j < SPINE_JOINT_COUNT; j++) {
            this.jointX[baseJoint + j] = startX - cosH * spacing * j;
            this.jointY[baseJoint + j] = startY - sinH * spacing * j;
        }
    }

    private addLimitedSteer(
        desiredX: number,
        desiredY: number,
        velX: number,
        velY: number,
        limit: number
    ): void {
        if (limit <= 0) return;
        const steerX = desiredX - velX;
        const steerY = desiredY - velY;
        const magSq = steerX * steerX + steerY * steerY;
        if (magSq > limit * limit && magSq > 0) {
            const invMag = limit / Math.sqrt(magSq);
            this.accX += steerX * invMag;
            this.accY += steerY * invMag;
            return;
        }
        this.accX += steerX;
        this.accY += steerY;
    }

    private computeLimitedSteer(
        desiredX: number,
        desiredY: number,
        velX: number,
        velY: number,
        limit: number
    ): void {
        if (limit <= 0) {
            this.steerScratch[0] = 0;
            this.steerScratch[1] = 0;
            return;
        }
        const steerX = desiredX - velX;
        const steerY = desiredY - velY;
        const magSq = steerX * steerX + steerY * steerY;
        if (magSq > limit * limit && magSq > 0) {
            const invMag = limit / Math.sqrt(magSq);
            this.steerScratch[0] = steerX * invMag;
            this.steerScratch[1] = steerY * invMag;
            return;
        }
        this.steerScratch[0] = steerX;
        this.steerScratch[1] = steerY;
    }

    private computeCatchupBoost(
        dx: number,
        dy: number,
        dist: number,
        velX: number,
        velY: number,
        speed: number,
        scale: number,
        focusScalar: number,
        maxBoost: number
    ): number {
        const farThreshold = Math.max(FAR_CATCHUP_MIN_PX, FAR_CATCHUP_SCALE_PX * scale);
        if (dist <= farThreshold || dist <= 1e-3) return 1.0;

        // Only boost when facing the target so fish do not swing in wide arcs while turning.
        const headingAlign = (dx * velX + dy * velY) / (dist * Math.max(0.1, speed));
        if (headingAlign <= CATCHUP_MIN_HEADING_ALIGN) return 1.0;

        const scaleNorm = Math.sqrt(Math.max(0.3, scale));
        return 1.0 + clamp(dist / 200, 0, maxBoost) * focusScalar * headingAlign / scaleNorm;
    }

    private applyBoundaryForce(
        headX: number,
        headY: number,
        scale: number,
        maxForce: number,
        virtualWidth: number,
        virtualHeight: number
    ): void {
        const borderPadding = BOUNDARY_PADDING_BASE * scale;
        const bounceFactor = maxForce * 2.2;

        if (headX < borderPadding) {
            const depth = (borderPadding - headX) / borderPadding;
            this.accX += bounceFactor * depth * depth;
        } else if (headX > virtualWidth - borderPadding) {
            const depth = (borderPadding - (virtualWidth - headX)) / borderPadding;
            this.accX -= bounceFactor * depth * depth;
        }

        if (headY < borderPadding) {
            const depth = (borderPadding - headY) / borderPadding;
            this.accY += bounceFactor * depth * depth;
        } else if (headY > virtualHeight - borderPadding) {
            const depth = (borderPadding - (virtualHeight - headY)) / borderPadding;
            this.accY -= bounceFactor * depth * depth;
        }
    }

    /**
     * Applies personal-space separation and cached color-affinity schooling forces.
     */
    private applyNeighborForces(
        fishIndex: number,
        headX: number,
        headY: number,
        velX: number,
        velY: number,
        scale: number,
        maxForce: number,
        maxSpeedScaled: number,
        focusScalar: number,
        config: FishConfig
    ): void {
        const schoolingScalar = clamp(config.schooling / 100.0, 0, 1.5);
        const separationWeight = 2.1 + schoolingScalar * 0.3;
        const alignmentWeight = schoolingScalar * 2.1;
        const cohesionWeight = schoolingScalar * 0.78;
        const sepFactor = 1.0 - focusScalar * 0.36;
        const alignFactor = 1.0 - focusScalar * 0.14;
        const cohesionFactor = 1.0 - focusScalar * 0.85;
        const groupSmoothBlend = 0.28;
        const groupDecay = 0.88;

        const protectedRange = Math.max(10, config.personalSpace) * scale;
        const visualRange = Math.max(36, config.personalSpace * 2.1 * (0.35 + 0.65 * scale));
        const visualRangeSq = visualRange * visualRange;
        const protectedRangeSq = protectedRange * protectedRange;
        const maxProtectedSq = protectedRangeSq * (1.0 + 0.9 * focusScalar);

        this.latencyCounter[fishIndex]++;
        const isCognitiveFrame = this.latencyCounter[fishIndex] >= this.latencyInterval[fishIndex];
        if (isCognitiveFrame) {
            this.latencyCounter[fishIndex] = 0;
        }

        const hash = this.spatialHash;
        const invCellSize = 1.0 / hash.cellSize;
        const myCellX = clamp((headX * invCellSize) | 0, 0, hash.cols - 1);
        const myCellY = clamp((headY * invCellSize) | 0, 0, hash.rows - 1);

        const bodyR = this.bodyColorR[fishIndex];
        const bodyG = this.bodyColorG[fishIndex];
        const bodyB = this.bodyColorB[fishIndex];
        const finR = this.finColorR[fishIndex];
        const finG = this.finColorG[fishIndex];
        const finB = this.finColorB[fishIndex];
        const coverage = this.spotCoverage[fishIndex];
        const invCoverage = 1.0 - coverage;
        const affinityPower = 1 + Math.round((config.affinityStrength / 100.0) * 5.0);

        let sepX = 0, sepY = 0, sepCount = 0;
        let alignX = 0, alignY = 0, cohX = 0, cohY = 0, neighborWeightTotal = 0;
        let inspected = 0;

        const myIsForeground = this.isForeground[fishIndex];
        const searchRadiusSq = isCognitiveFrame ? visualRangeSq : maxProtectedSq;

        cellLoop: for (let dir = 0; dir < 9; dir++) {
            const cx = myCellX + CELL_NEIGHBOR_DX[dir];
            const cy = myCellY + CELL_NEIGHBOR_DY[dir];
            if (cx < 0 || cx >= hash.cols || cy < 0 || cy >= hash.rows) continue;

            const cellIndex = cy * hash.cols + cx;
            const countInCell = hash.cellCounts[cellIndex];
            if (countInCell === 0) continue;

            const start = hash.cellOffsets[cellIndex];
            const stride = countInCell > CELL_SUBSAMPLE_THRESHOLD ? (countInCell >> 4) + 1 : 1;
            const phaseOffset = stride > 1 ? fishIndex % stride : 0;

            for (let k = phaseOffset; k < countInCell; k += stride) {
                const other = hash.sortedIndices[start + k];
                if (other === fishIndex || this.isForeground[other] !== myIsForeground) continue;

                const otherBase = other * SPINE_JOINT_COUNT;
                const dx = this.jointX[otherBase] - headX;
                const dy = this.jointY[otherBase] - headY;
                const distSq = dx * dx + dy * dy;
                if (distSq <= 1e-4 || distSq >= searchRadiusSq) continue;

                const dBodyR = bodyR - this.bodyColorR[other];
                const dBodyG = bodyG - this.bodyColorG[other];
                const dBodyB = bodyB - this.bodyColorB[other];
                const bodyMatch = 1.0 - (dBodyR * dBodyR + dBodyG * dBodyG + dBodyB * dBodyB) * INV_MAX_RGB_DIST_SQ;

                const dFinR = finR - this.finColorR[other];
                const dFinG = finG - this.finColorG[other];
                const dFinB = finB - this.finColorB[other];
                const finMatch = 1.0 - (dFinR * dFinR + dFinG * dFinG + dFinB * dFinB) * INV_MAX_RGB_DIST_SQ;

                const totalMatch = clamp(bodyMatch * invCoverage + finMatch * coverage, 0, 1);
                const colorMismatch = 1.0 - totalMatch;

                const dynamicProtectedSq = protectedRangeSq * (1.0 + colorMismatch * 0.9 * focusScalar);
                if (distSq < dynamicProtectedSq) {
                    const dist = Math.sqrt(distSq);
                    const dynProtected = Math.sqrt(dynamicProtectedSq);
                    const push = 1.0 - dist / dynProtected;
                    const weight = (push * push) / dist;
                    sepX -= dx * weight;
                    sepY -= dy * weight;
                    sepCount++;
                }

                if (isCognitiveFrame) {
                    let affinity = totalMatch;
                    for (let p = 1; p < affinityPower; p++) affinity *= totalMatch;
                    if (affinity > 0.01) {
                        alignX += this.velocityX[other] * affinity;
                        alignY += this.velocityY[other] * affinity;
                        cohX += this.jointX[otherBase] * affinity;
                        cohY += this.jointY[otherBase] * affinity;
                        neighborWeightTotal += affinity;
                    }
                }

                inspected++;
                if (inspected >= MAX_NEIGHBORS_CHECKED) break cellLoop;
            }
        }

        if (sepCount > 0) {
            const sepMag = Math.hypot(sepX, sepY);
            if (sepMag > 0) {
                this.addLimitedSteer(
                    (sepX / sepMag) * maxSpeedScaled,
                    (sepY / sepMag) * maxSpeedScaled,
                    velX,
                    velY,
                    maxForce * separationWeight * sepFactor
                );
            }
        }

        if (isCognitiveFrame) {
            if (neighborWeightTotal > 0) {
                let groupAccX = 0;
                let groupAccY = 0;
                alignX /= neighborWeightTotal;
                alignY /= neighborWeightTotal;
                const alignMag = Math.hypot(alignX, alignY);
                if (alignMag > 0 && alignmentWeight > 0.01) {
                    this.computeLimitedSteer(
                        (alignX / alignMag) * maxSpeedScaled,
                        (alignY / alignMag) * maxSpeedScaled,
                        velX,
                        velY,
                        maxForce * alignmentWeight * alignFactor
                    );
                    groupAccX += this.steerScratch[0];
                    groupAccY += this.steerScratch[1];
                }

                const desireX = cohX / neighborWeightTotal - headX;
                const desireY = cohY / neighborWeightTotal - headY;
                const centerDist = Math.hypot(desireX, desireY);
                if (centerDist > 0 && cohesionFactor > 0.01 && cohesionWeight > 0.01) {
                    const ease = Math.min(1.0, centerDist / visualRange);
                    this.computeLimitedSteer(
                        (desireX / centerDist) * maxSpeedScaled * ease,
                        (desireY / centerDist) * maxSpeedScaled * ease,
                        velX,
                        velY,
                        maxForce * cohesionWeight * cohesionFactor
                    );
                    groupAccX += this.steerScratch[0];
                    groupAccY += this.steerScratch[1];
                }
                this.cachedGroupForceX[fishIndex] += (groupAccX - this.cachedGroupForceX[fishIndex]) * groupSmoothBlend;
                this.cachedGroupForceY[fishIndex] += (groupAccY - this.cachedGroupForceY[fishIndex]) * groupSmoothBlend;
            } else {
                this.cachedGroupForceX[fishIndex] *= groupDecay;
                this.cachedGroupForceY[fishIndex] *= groupDecay;
            }
        }

        this.accX += this.cachedGroupForceX[fishIndex];
        this.accY += this.cachedGroupForceY[fishIndex];
    }

    private applyMeanderForce(
        fishIndex: number,
        deltaTime: number,
        velX: number,
        velY: number,
        speed: number,
        maxSpeedScaled: number,
        focusScalar: number,
        noiseScale: number
    ): void {
        this.weavePhase[fishIndex] += 0.015 * deltaTime;
        if (noiseScale <= 0 || speed <= 0.1) return;

        const phase = this.weavePhase[fishIndex];
        const meander = Math.sin(phase * 0.71) * Math.cos(phase * 0.29);
        const gentleSway = meander * noiseScale * (1.0 - focusScalar * 0.82);
        const scaleFactor = (maxSpeedScaled * gentleSway) / speed;
        this.accX += -velY * scaleFactor;
        this.accY += velX * scaleFactor;
    }

    /**
     * Advances a tour-bound fish along its closed contour loop with slight lateral weave.
     */
    private applyTourPursuitForce(
        fishIndex: number,
        deltaTime: number,
        headX: number,
        headY: number,
        velX: number,
        velY: number,
        speed: number,
        scale: number,
        minSpeed: number,
        maxSpeed: number,
        maxForce: number,
        maxSpeedScaled: number,
        focusScalar: number,
        fieldGrid: FieldGrid
    ): void {
        const tour = fieldGrid.tours[this.tourIndex[fishIndex]];
        const isBg = this.isForeground[fishIndex] === 0;
        const rawLookAhead = isBg ? Math.max(22, 46 * scale) : Math.max(14, 28 * scale);
        // Cap look-ahead on compact contours so fish follow the perimeter instead of cutting chords.
        const clampedLookAhead = tour.totalLength > 1e-3
            ? Math.min(rawLookAhead, tour.totalLength * 0.16)
            : rawLookAhead;
        const lookAheadDist = clampedLookAhead * this.tourDirection[fishIndex];

        this.tourSegment[fishIndex] = sampleClosedTour(
            tour,
            this.tourOffset[fishIndex] + lookAheadDist,
            this.samplePoint,
            this.sampleNormal,
            this.tourSegment[fishIndex]
        );

        const tightSpread = isBg ? 6.0 : 4.5;
        const looseSpread = isBg ? 28.0 : 22.0;
        const tightWeave = (this.laneOffset[fishIndex] * 0.6 + Math.sin(this.weavePhase[fishIndex]) * 0.4) * tightSpread;
        const laneShift = tightWeave + (1.0 - focusScalar) * looseSpread * this.laneOffset[fishIndex];
        const targetX = this.samplePoint[0] + this.sampleNormal[0] * laneShift;
        const targetY = this.samplePoint[1] + this.sampleNormal[1] * laneShift;

        const dxTarget = targetX - headX;
        const dyTarget = targetY - headY;
        const distTarget = Math.hypot(dxTarget, dyTarget);
        const isFar = distTarget > Math.max(FAR_CATCHUP_MIN_PX, FAR_CATCHUP_SCALE_PX * scale);
        const catchupFactor = isFar ? 0.15 : 1.0;

        this.catchupBoost[fishIndex] = this.computeCatchupBoost(
            dxTarget, dyTarget, distTarget, velX, velY, speed, scale, focusScalar, 2.2
        );

        if (tour.totalLength > 1e-3) {
            const compactPace = isBg ? clamp(tour.totalLength / 260, 0.55, 1.0) : 1.0;
            const cruiseRate = (minSpeed + (maxSpeed - minSpeed) * 0.42) * scale * compactPace;
            let nextOffset = this.tourOffset[fishIndex] + cruiseRate * this.tourDirection[fishIndex] * catchupFactor * deltaTime;
            nextOffset %= tour.totalLength;
            if (nextOffset < 0) nextOffset += tour.totalLength;
            this.tourOffset[fishIndex] = nextOffset;
        }

        if (distTarget > 2.0) {
            // Keep compact features (stars, highlights, faces) anchored firmly against surrounding separation forces.
            const compactHold = isBg && tour.totalLength > 1e-3 && tour.totalLength < 260 ? 1.35 : 1.0;
            const pursuitGain = (2.2 + clamp(distTarget / (85 * scale), 0, 2.4)) * compactHold * focusScalar * focusScalar;
            this.addLimitedSteer(
                (dxTarget / distTarget) * maxSpeedScaled * this.catchupBoost[fishIndex],
                (dyTarget / distTarget) * maxSpeedScaled * this.catchupBoost[fishIndex],
                velX,
                velY,
                maxForce * pursuitGain
            );
        }
    }

    /**
     * Steers free-swimming interior fish to stay inside their color region and drift along ETF flow.
     */
    private applyRegionInteriorForce(
        fishIndex: number,
        headX: number,
        headY: number,
        velX: number,
        velY: number,
        speed: number,
        scale: number,
        maxForce: number,
        maxSpeedScaled: number,
        focusScalar: number,
        fieldGrid: FieldGrid,
        rf: RegionField
    ): void {
        const myRegion = this.regionId[fishIndex];
        const gx = clamp(((headX / fieldGrid.virtualWidth) * rf.cols) | 0, 0, rf.cols - 1);
        const gy = clamp(((headY / fieldGrid.virtualHeight) * rf.rows) | 0, 0, rf.rows - 1);
        const cellIdx = gy * rf.cols + gx;

        if (rf.labels[cellIdx] !== myRegion) {
            const dxHome = this.homeX[fishIndex] - headX;
            const dyHome = this.homeY[fishIndex] - headY;
            const distHome = Math.hypot(dxHome, dyHome);
            if (distHome <= 2.0) return;

            this.catchupBoost[fishIndex] = this.computeCatchupBoost(
                dxHome, dyHome, distHome, velX, velY, speed, scale, focusScalar, 2.0
            );
            const returnGain = (2.0 + clamp(distHome / (100 * scale), 0, 2.2)) * focusScalar * focusScalar;
            this.addLimitedSteer(
                (dxHome / distHome) * maxSpeedScaled * this.catchupBoost[fishIndex],
                (dyHome / distHome) * maxSpeedScaled * this.catchupBoost[fishIndex],
                velX,
                velY,
                maxForce * returnGain
            );
            return;
        }

        const localEdt = rf.edt[cellIdx];
        // Match koi turning radius (~40*scale) so free-swimming fish turn back before overshooting region edges.
        const wallBuffer = Math.max(24, 40 * scale);
        if (localEdt < wallBuffer) {
            const edtAt = (c: number, r: number): number => {
                if (c < 0 || c >= rf.cols || r < 0 || r >= rf.rows) return 0;
                const i = r * rf.cols + c;
                return rf.labels[i] === myRegion ? rf.edt[i] : 0;
            };
            const gradX = edtAt(gx + 1, gy) - edtAt(gx - 1, gy);
            const gradY = edtAt(gx, gy + 1) - edtAt(gx, gy - 1);
            const gradMag = Math.hypot(gradX, gradY);
            if (gradMag > 1e-3) {
                const wallDepth = 1.0 - localEdt / wallBuffer;
                const wallGain = (0.55 + wallDepth * wallDepth * 2.2) * focusScalar * focusScalar;
                this.addLimitedSteer(
                    (gradX / gradMag) * maxSpeedScaled,
                    (gradY / gradMag) * maxSpeedScaled,
                    velX,
                    velY,
                    maxForce * wallGain
                );
            }
        }

        const coherency = rf.etfCoherency[cellIdx];
        if (coherency > 0.14) {
            let tx = rf.etfX[cellIdx];
            let ty = rf.etfY[cellIdx];
            if (tx * velX + ty * velY < 0) {
                tx = -tx;
                ty = -ty;
            }
            this.addLimitedSteer(
                tx * maxSpeedScaled,
                ty * maxSpeedScaled,
                velX,
                velY,
                maxForce * coherency * 1.05 * focusScalar
            );
        }

        const dxHome = this.homeX[fishIndex] - headX;
        const dyHome = this.homeY[fishIndex] - headY;
        const distHome = Math.hypot(dxHome, dyHome);
        const roamRadius = Math.max(135, 220 * scale);
        if (distHome > roamRadius) {
            const excess = clamp((distHome - roamRadius) / roamRadius, 0, 1.0);
            this.addLimitedSteer(
                (dxHome / distHome) * maxSpeedScaled,
                (dyHome / distHome) * maxSpeedScaled,
                velX,
                velY,
                maxForce * (0.35 + excess * 1.1) * focusScalar * focusScalar
            );
        }
    }

    private accumulateForces(
        fishIndex: number,
        deltaTime: number,
        config: FishConfig,
        fieldGrid: FieldGrid
    ): void {
        const baseJoint = fishIndex * SPINE_JOINT_COUNT;
        const headX = this.jointX[baseJoint];
        const headY = this.jointY[baseJoint];
        const velX = this.velocityX[fishIndex];
        const velY = this.velocityY[fishIndex];
        const scale = this.scales[fishIndex];

        this.accX = 0;
        this.accY = 0;

        const speedMult = Math.max(MIN_SPEED_MULTIPLIER, config.swimSpeed);
        const maxSpeed = BASE_MAX_SPEED * speedMult;
        const minSpeed = BASE_MIN_SPEED * speedMult;
        const maxForce = BASE_MAX_FORCE * (0.45 + 0.55 * speedMult) * (0.55 + 0.45 * scale);
        const maxSpeedScaled = maxSpeed * scale;
        const focusScalar = clamp(config.mosaicFocus / 100.0, 0, 1);

        this.applyBoundaryForce(headX, headY, scale, maxForce, fieldGrid.virtualWidth, fieldGrid.virtualHeight);
        this.applyNeighborForces(fishIndex, headX, headY, velX, velY, scale, maxForce, maxSpeedScaled, focusScalar, config);

        const speed = Math.hypot(velX, velY);
        this.applyMeanderForce(fishIndex, deltaTime, velX, velY, speed, maxSpeedScaled, focusScalar, config.noiseScale);

        this.catchupBoost[fishIndex] = 1.0;
        const tourIdx = this.tourIndex[fishIndex];
        const myRegion = this.regionId[fishIndex];

        if (focusScalar > 0 && tourIdx >= 0 && tourIdx < fieldGrid.tours.length) {
            this.applyTourPursuitForce(
                fishIndex, deltaTime, headX, headY, velX, velY, speed,
                scale, minSpeed, maxSpeed, maxForce, maxSpeedScaled, focusScalar, fieldGrid
            );
        } else if (focusScalar > 0 && myRegion >= 0 && fieldGrid.regionField) {
            this.applyRegionInteriorForce(
                fishIndex, headX, headY, velX, velY, speed,
                scale, maxForce, maxSpeedScaled, focusScalar, fieldGrid, fieldGrid.regionField
            );
        }

        const rawDirX = velX + this.accX * STEER_FORCE_SCALE;
        const rawDirY = velY + this.accY * STEER_FORCE_SCALE;
        const steerBlend = Math.min(1.0, STEER_SMOOTH_RATE * deltaTime);
        this.desiredDirX[fishIndex] += (rawDirX - this.desiredDirX[fishIndex]) * steerBlend;
        this.desiredDirY[fishIndex] += (rawDirY - this.desiredDirY[fishIndex]) * steerBlend;
    }

    /**
     * Resolves the 12-joint spine chain with angle limits and a traveling rear swim wave.
     */
    private resolveSpineChain(
        fishIndex: number,
        headX: number,
        headY: number,
        headCos: number,
        headSin: number,
        omega: number,
        tailEnergy: number,
        scale: number
    ): void {
        const baseJoint = fishIndex * SPINE_JOINT_COUNT;
        const spacing = BASE_JOINT_SPACING * scale;
        const waveAmplitude = SWIM_BURST_AMPLITUDE * tailEnergy;
        const turnCurveBias = clamp(omega * 2.4, -0.09, 0.09);
        const rearStartPhase = this.swimPhase[fishIndex] - (REAR_WAVE_START_JOINT + 1) * SWIM_WAVE_SPATIAL_STEP;
        let waveSin = Math.sin(rearStartPhase);
        let waveCos = Math.cos(rearStartPhase);

        let prevX = headX;
        let prevY = headY;
        let refCos = headCos;
        let refSin = headSin;

        for (let j = 1; j < SPINE_JOINT_COUNT; j++) {
            const currIdx = baseJoint + j;
            const dx = prevX - this.jointX[currIdx];
            const dy = prevY - this.jointY[currIdx];
            const distSq = dx * dx + dy * dy;

            let ux = refCos;
            let uy = refSin;
            if (distSq > 1e-8) {
                const invDist = 1.0 / Math.sqrt(distSq);
                ux = dx * invDist;
                uy = dy * invDist;
            }

            const dot = ux * refCos + uy * refSin;
            const cosMax = this.cosMaxAngles[j];
            if (dot < cosMax) {
                const cross = refCos * uy - refSin * ux;
                const sinMax = cross >= 0 ? this.sinMaxAngles[j] : -this.sinMaxAngles[j];
                ux = refCos * cosMax - refSin * sinMax;
                uy = refSin * cosMax + refCos * sinMax;
            }

            if (j > REAR_WAVE_START_JOINT) {
                const rearWeight = this.rearWaveWeight[j];
                const totalBias = (waveSin * waveAmplitude + turnCurveBias) * rearWeight;
                const invNorm = 1.0 - 0.5 * totalBias * totalBias;
                const nextUx = (ux - uy * totalBias) * invNorm;
                const nextUy = (uy + ux * totalBias) * invNorm;
                ux = nextUx;
                uy = nextUy;

                const nextWaveSin = waveSin * COS_WAVE_STEP - waveCos * SIN_WAVE_STEP;
                const nextWaveCos = waveCos * COS_WAVE_STEP + waveSin * SIN_WAVE_STEP;
                waveSin = nextWaveSin;
                waveCos = nextWaveCos;
            }

            prevX -= ux * spacing;
            prevY -= uy * spacing;
            this.jointX[currIdx] = prevX;
            this.jointY[currIdx] = prevY;
            refCos = ux;
            refSin = uy;

            if (j === 6) this.mid1Angles[fishIndex] = Math.atan2(uy, ux);
            else if (j === 7) this.mid2Angles[fishIndex] = Math.atan2(uy, ux);
            else if (j === 11) this.tailAngles[fishIndex] = Math.atan2(uy, ux);
        }
    }

    /**
     * Updates burst-and-coast gait, heading turn inertia, speed braking, and spine joints.
     */
    private integrateAndResolveSpine(fishIndex: number, deltaTime: number, config: FishConfig): void {
        const sharpTurnRad = 0.95;
        const turnBrakeStartRad = 0.45;
        const deepTurnMinSpeedRad = 0.65;
        const idleTailEnergy = 0.14;
        const baseBeatRate = 0.025;

        const scale = this.scales[fishIndex];
        const baseJoint = fishIndex * SPINE_JOINT_COUNT;
        const focusScalar = clamp(config.mosaicFocus / 100.0, 0, 1);

        const boost = this.catchupBoost[fishIndex];
        const speedMult = Math.max(MIN_SPEED_MULTIPLIER, config.swimSpeed);
        const maxSpeedScaled = BASE_MAX_SPEED * speedMult * scale * boost;
        const minSpeedScaled = Math.min(maxSpeedScaled, BASE_MIN_SPEED * speedMult * scale * boost);

        let headAngle = this.headAngles[fishIndex];
        const desiredX = this.desiredDirX[fishIndex];
        const desiredY = this.desiredDirY[fishIndex];
        let turnDelta = 0;

        if (desiredX * desiredX + desiredY * desiredY > 1e-5) {
            turnDelta = wrapAngle(Math.atan2(desiredY, desiredX) - headAngle);
        }

        const absTurn = Math.abs(turnDelta);
        const isSharpTurn = absTurn > sharpTurnRad;
        const isCatchingUp = boost > 1.05;

        let burstRem = this.burstRemaining[fishIndex];
        let burstDur = this.burstDuration[fishIndex];
        let burstInt = this.burstIntensity[fishIndex];
        let coastRem = this.coastRemaining[fishIndex];
        let speed = this.speeds[fishIndex];

        if (burstRem <= 0) {
            coastRem -= deltaTime;
            if (isCatchingUp || coastRem <= 0 || speed <= minSpeedScaled * 1.03 || isSharpTurn) {
                burstDur = BURST_DURATION_MIN_FRAMES + Math.random() * (BURST_DURATION_MAX_FRAMES - BURST_DURATION_MIN_FRAMES);
                burstRem = burstDur;
                burstInt = isCatchingUp ? 0.95 : (isSharpTurn ? 0.72 : (0.48 + Math.random() * 0.36));
                coastRem = COAST_DURATION_MIN_FRAMES + Math.random() * (COAST_DURATION_MAX_FRAMES - COAST_DURATION_MIN_FRAMES);
            }
        }

        const isBursting = burstRem > 0;
        const sizeAgility = 1.0 / (0.72 + 0.28 * scale);
        const gaitTurnScale = isSharpTurn ? 1.15 : (isBursting ? 0.88 : 0.62);
        const maxOmega = MAX_ANGULAR_SPEED * sizeAgility * gaitTurnScale * (1.0 + focusScalar * 0.16);
        const turnGain = isSharpTurn ? 0.14 : 0.075;
        const targetOmega = clamp(turnDelta * turnGain * sizeAgility, -maxOmega, maxOmega);
        const damping = isSharpTurn ? TURN_ANGULAR_DAMPING : ANGULAR_DAMPING;

        let omega = this.angularVelocity[fishIndex];
        omega += (targetOmega - omega) * Math.min(1.0, damping * deltaTime);
        omega = clamp(omega, -maxOmega, maxOmega);
        this.angularVelocity[fishIndex] = omega;

        headAngle = wrapAngle(headAngle + omega * deltaTime);

        let targetTailEnergy = idleTailEnergy;
        if (isBursting) {
            const progress = 1.0 - burstRem / Math.max(1, burstDur);
            targetTailEnergy = Math.max(0.18, Math.sin(clamp(progress, 0, 1) * Math.PI) * burstInt);
            burstRem = Math.max(0, burstRem - deltaTime);
        }

        let tailEnergy = this.tailEnergy[fishIndex];
        const energyLerp = targetTailEnergy > tailEnergy ? 0.18 : 0.07;
        tailEnergy += (targetTailEnergy - tailEnergy) * Math.min(1.0, energyLerp * deltaTime);
        this.tailEnergy[fishIndex] = tailEnergy;

        const beatRate = (baseBeatRate + CARP_TAIL_BEAT_RAD_PER_FRAME * tailEnergy) * (0.7 + 0.3 * speedMult);
        this.swimPhase[fishIndex] += beatRate * deltaTime;

        if (isBursting) {
            const strokePulse = 0.45 + 0.55 * Math.pow(Math.sin(this.swimPhase[fishIndex]), 2);
            const targetBurstSpeed = minSpeedScaled + (maxSpeedScaled - minSpeedScaled) * burstInt;
            speed += (targetBurstSpeed - speed) * Math.min(1.0, 0.14 * tailEnergy * strokePulse * deltaTime);
        } else {
            speed *= Math.max(0.5, 1.0 - COAST_DRAG * deltaTime);
        }

        if (absTurn > turnBrakeStartRad && !isCatchingUp) {
            const minBrake = this.isForeground[fishIndex] === 1 ? 0.28 : 0.38;
            const turnBrake = clamp(1.0 - (absTurn - turnBrakeStartRad) * 0.48, minBrake, 1.0);
            const brakedTarget = maxSpeedScaled * turnBrake;
            if (speed > brakedTarget) {
                speed += (brakedTarget - speed) * Math.min(1.0, 0.14 * deltaTime);
            }
        }

        const effectiveMinSpeed = absTurn > deepTurnMinSpeedRad && !isCatchingUp
            ? minSpeedScaled * (this.isForeground[fishIndex] === 1 ? 0.36 : 0.48)
            : minSpeedScaled;
        speed = clamp(speed, effectiveMinSpeed, maxSpeedScaled);

        this.burstRemaining[fishIndex] = burstRem;
        this.burstDuration[fishIndex] = burstDur;
        this.burstIntensity[fishIndex] = burstInt;
        this.coastRemaining[fishIndex] = coastRem;
        this.speeds[fishIndex] = speed;

        const headCos = Math.cos(headAngle);
        const headSin = Math.sin(headAngle);
        const velX = headCos * speed;
        const velY = headSin * speed;

        this.velocityX[fishIndex] = velX;
        this.velocityY[fishIndex] = velY;
        this.headAngles[fishIndex] = headAngle;
        const headX = this.jointX[baseJoint] + velX * deltaTime;
        const headY = this.jointY[baseJoint] + velY * deltaTime;
        this.jointX[baseJoint] = headX;
        this.jointY[baseJoint] = headY;

        this.resolveSpineChain(fishIndex, headX, headY, headCos, headSin, omega, tailEnergy, scale);
    }
}
